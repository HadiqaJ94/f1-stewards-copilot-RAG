"""Tasks D1 to D3: list, download and pin the FIA source documents.

Polite by design: one request at a time, a delay between requests, files fetched once
and kept in data/raw/ (git-ignored). data/manifest.csv is the committed record of
every source URL with its sha256, so anyone can rebuild the corpus.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import quote, unquote

import requests

from f1copilot import config

FIA = "https://www.fia.com"
SEASON_PATH = "/documents/championships/fia-formula-one-world-championship-14/season/season-2026-2072"
JOLPICA_CALENDAR = "https://api.jolpi.ca/ergast/f1/2026.json"
HEADERS = {"User-Agent": "f1copilot/0.1 (research prototype)"}
DELAY_S = 3.0   # fia.com answered 429 after ~100 requests at 1 per second

MANIFEST = config.DATA / "manifest.csv"
DECISIONS_DIR = config.RAW / "decisions"
REGULATIONS_DIR = config.RAW / "regulations"

# Stewards' documents that form the knowledge base (task D1). Everything else
# (summons, notes, timetables) stays in the manifest but is not downloaded.
CORPUS_TYPES = {"decision", "offence", "infringement"}

# Pinned rulebook versions (task D3), checked live on 22 November 2026.
REGULATIONS = [
    {"rulebook": "sporting", "version": "Section B Issue 09, 2026-10-01",
     "url": FIA + "/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf"},
    {"rulebook": "isc", "version": "ISC 2026 clean version, applies from 2026-06-26",
     "url": FIA + "/system/files/documents/2026_international_sporting_code_fr-en_clean_version_25.06.2026.pdf"},
    {"rulebook": "appendix_l", "version": "Appendix L 2026, published 2026-06-23",
     "url": FIA + "/system/files/documents/appendix_l_2026_publie_le_24_juin_2026.pdf"},
    # Added 24 November: 18 decisions cite Appendix H (flag signals), article 2.5.5.
    {"rulebook": "appendix_h", "version": "Appendix H 2026, published 2026-10-19",
     "url": FIA + "/system/files/documents/appendix_h_2026_published_19102026.pdf"},
    {"rulebook": "appendix_b", "version": "Appendix B stewards' penalty guidelines, 2025-05-14",
     "url": FIA + "/system/files/documents/appendix_b_to_the_international_sporting_code-_stewards_penalty_guidelines_14.05.2025.pdf"},
]

# FIA event names that differ from the Jolpica race names.
GP_ALIASES = {
    "barcelona-catalunya grand prix": "barcelona grand prix",
    "sao paulo grand prix": "brazilian grand prix",
    "bahrain grand prix": "bahrain grand prix in malaysia",
}


@dataclass
class ManifestRow:
    gp: str
    round: Optional[int]
    doc_no: Optional[int]
    doc_type: str
    title: str
    published: str
    url: str
    filename: str
    in_corpus: bool
    sha256: str = ""
    bytes: int = 0


_session = requests.Session()
_session.headers.update(HEADERS)


class RateLimited(RuntimeError):
    """fia.com keeps answering 429: stop and resume later instead of hammering it."""


def _get(url: str, timeout: int = 60) -> requests.Response:
    for attempt in range(1, 5):
        try:
            r = _session.get(url, timeout=timeout)
            if r.status_code == 429:
                if attempt == 4:
                    raise RateLimited(f"HTTP 429 on {url}")
                # Respect Retry-After when given; otherwise back off 30 s, 60 s, 120 s.
                wait = int(r.headers.get("Retry-After", "0") or 0) or 30 * 2 ** (attempt - 1)
                print(f"  rate limited by fia.com, waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", name).strip().lower()


def round_lookup() -> Dict[str, int]:
    """Map normalised GP name -> round number, from the Jolpica 2026 calendar (cached)."""
    cache = config.CACHE / "jolpica" / "calendar_2026.json"
    if cache.exists():
        races = json.loads(cache.read_text(encoding="utf-8"))
    else:
        races = _get(JOLPICA_CALENDAR).json()["MRData"]["RaceTable"]["Races"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(races, indent=1), encoding="utf-8")
    return {_norm(r["raceName"]): int(r["round"]) for r in races}


def classify(title: str) -> str:
    """'Doc 45 - Infringement - Car 41 Unsafe Release' -> 'infringement'."""
    parts = [p.strip().lower() for p in title.split(" - ")]
    kind = parts[1] if len(parts) > 1 else ""
    for t in ("decision", "offence", "infringement", "summons"):
        if kind.startswith(t):
            return t
    return "other"


def parse_event_page(page: str, gp: str, rnd: Optional[int]) -> List[ManifestRow]:
    """One row per <li class="document-row">. The FIA site uses two HTML layouts
    (plain and 'panelizer'), so read each block loosely instead of with one strict regex."""
    rows, seen = [], set()
    for block in page.split('<li class="document-row')[1:]:
        href = re.search(r'href="([^"]+\.pdf)"', block)
        if not href or href[1] in seen:
            continue
        seen.add(href[1])
        title_html = re.search(r'<div class="title">(.*?)<div class="(?:panel-separator|published)"', block, re.S)
        title = re.sub(r"<[^>]+>", " ", title_html[1]) if title_html else ""
        title = re.sub(r"\s+", " ", html.unescape(title)).strip()
        date = re.search(r'class="date-display-single">([^<]+)<', block)
        no = re.match(r"Doc\s+(\d+)", title)
        doc_type = classify(title)
        url_path = html.unescape(href[1])
        rows.append(ManifestRow(
            gp=gp, round=rnd, doc_no=int(no[1]) if no else None, doc_type=doc_type,
            title=title, published=date[1].strip() if date else "",
            url=FIA + quote(url_path, safe="/%"),
            filename=unquote(url_path.rsplit("/", 1)[-1]), in_corpus=doc_type in CORPUS_TYPES,
        ))
    return rows


def list_documents() -> List[ManifestRow]:
    """Task D1: read the season page, then every event page."""
    season = html.unescape(_get(FIA + SEASON_PATH).text)
    events = sorted(set(re.findall(r'<option value="(' + re.escape(SEASON_PATH) + r'/event/[^"]+)"', season)))
    rounds = round_lookup()
    rows: List[ManifestRow] = []
    for path in events:
        gp = unquote(path.rsplit("/event/", 1)[1])
        key = _norm(gp)
        rnd = rounds.get(GP_ALIASES.get(key, key))
        time.sleep(DELAY_S)
        found = parse_event_page(_get(FIA + path).text, gp, rnd)
        print(f"round {rnd!s:>4}  {gp:32s} {len(found):3d} docs, {sum(r.in_corpus for r in found):3d} in corpus")
        rows.extend(found)
    return rows


def read_manifest(path: Path = MANIFEST) -> List[ManifestRow]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            out.append(ManifestRow(
                gp=d["gp"], round=int(d["round"]) if d["round"] else None,
                doc_no=int(d["doc_no"]) if d["doc_no"] else None, doc_type=d["doc_type"],
                title=d["title"], published=d["published"], url=d["url"], filename=d["filename"],
                in_corpus=d["in_corpus"] == "True", sha256=d["sha256"], bytes=int(d["bytes"] or 0)))
    return out


def write_manifest(rows: Iterable[ManifestRow], path: Path = MANIFEST) -> None:
    rows = sorted(rows, key=lambda r: (r.round or 99, r.gp, r.doc_no or 0, r.filename))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(ManifestRow)])
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def merge(old: List[ManifestRow], new: List[ManifestRow]) -> List[ManifestRow]:
    """Keep hashes already computed; add documents published since the last scrape."""
    known = {r.url: r for r in old}
    for r in new:
        if r.url in known:
            r.sha256, r.bytes = known[r.url].sha256, known[r.url].bytes
    return new


def _download(url: str, dest: Path) -> tuple[str, int]:
    if not dest.exists():
        time.sleep(DELAY_S)
        data = _get(url, timeout=120).content
        if not data.startswith(b"%PDF"):
            raise ValueError(f"not a PDF: {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    data = dest.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def decision_path(row: ManifestRow) -> Path:
    return DECISIONS_DIR / f"R{(row.round or 0):02d}" / row.filename


def download_decisions(rows: List[ManifestRow]) -> List[str]:
    """Task D2: fetch every corpus document once; resumable; returns failures."""
    failures = []
    todo = [r for r in rows if r.in_corpus]
    for i, r in enumerate(todo, 1):
        try:
            r.sha256, r.bytes = _download(r.url, decision_path(r))
        except RateLimited as e:
            write_manifest(rows)
            failures.append(f"stopped at {i}/{len(todo)}: {e}. Re-run later; finished files are kept.")
            break
        except Exception as e:  # keep going, report at the end
            failures.append(f"{r.url}: {e}")
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} downloaded")
            write_manifest(rows)  # checkpoint so an interruption loses nothing
    return failures


def download_regulations() -> List[dict]:
    """Task D3: the four pinned rulebooks, with hashes recorded in data/regulations_manifest.json."""
    out = []
    for reg in REGULATIONS:
        dest = REGULATIONS_DIR / reg["url"].rsplit("/", 1)[-1]
        sha, size = _download(reg["url"], dest)
        out.append({**reg, "filename": dest.name, "sha256": sha, "bytes": size})
        print(f"  {reg['rulebook']:11s} {size/1e6:5.2f} MB  {reg['version']}")
    (config.DATA / "regulations_manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
