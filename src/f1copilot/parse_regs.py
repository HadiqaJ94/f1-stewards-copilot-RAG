"""Tasks D8 to D10: rulebook PDFs -> one RegulationArticle per article.

Article IDs match link.py so decisions can point at the rules they cite:
  SR-B1.6.2   F1 Regulations Section B (Sporting), one record per numbered article
  ISC-12.2.1  International Sporting Code (English column of the bilingual PDF)
  APL-IV-2d   Appendix L Chapter IV, one record per lettered paragraph
  APH-2.5.5   Appendix H (English column)
  APB-p1      Appendix B penalty guidelines, one record per page
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from pydantic import BaseModel
from pypdf import PdfReader

from f1copilot import config, link

REG_DIR = config.RAW / "regulations"


class RegulationArticle(BaseModel):
    article_id: str
    rulebook: str            # sporting, isc, appendix_l, appendix_h, appendix_b
    version: str
    title: str               # article heading, or the parent section's heading
    parent_article: Optional[str] = None
    text: str
    page_start: int
    source_url: str


def _versions() -> Dict[str, dict]:
    path = config.DATA / "regulations_manifest.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return {r["rulebook"]: r for r in rows}


def _pdf(pattern: str) -> Path:
    found = sorted(REG_DIR.glob(pattern))
    if not found:
        raise FileNotFoundError(f"no rulebook matching {pattern} in {REG_DIR}; run scripts/02_download.py")
    return found[-1]


def english_column(page) -> str:
    """Bilingual FIA PDFs put French on the left and English on the right: keep the right half."""
    width = float(page.mediabox.width)
    parts: List[str] = []

    def visit(text, cm, tm, font, size):
        if tm[4] * cm[0] + cm[4] > width * 0.5:
            parts.append(text)

    page.extract_text(visitor_text=visit)
    return link.clean("".join(parts))


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- Sporting (Section B)

_SR_HEADER = re.compile(
    r"^\s*(SECTION B: SPORTING( REGULATIONS)?|0|B|B\d{1,3}|2026 Formula 1 Regulations - Section B \[Sporting\]|"
    r"©.*Automobile|\d{2} \w+ 2026|Issue \d+|Advisory Committee:.*|Governance:.*|\.\./\.\.)\s*$"
)
_SR_ID = re.compile(r"^\s*(B\d+(?:\.\d+)+)\s+(.*)$")
_SR_TOP = re.compile(r"^\s*ARTICLE (B\d+):\s*(.+?)\s*$")


def parse_sporting(path: Path, version: str, url: str) -> List[RegulationArticle]:
    reader = PdfReader(path)
    records: Dict[str, dict] = {}
    titles: Dict[str, str] = {}
    current: Optional[str] = None
    for page_no, page in enumerate(reader.pages[3:], start=4):   # pages 1-3 are the table of contents
        for line in link.clean(page.extract_text() or "").splitlines():
            if _SR_HEADER.match(line) or not line.strip():
                continue
            top = _SR_TOP.match(line)
            if top:
                titles.setdefault(top[1], top[2].title())
                current = None
                continue
            m = _SR_ID.match(line)
            if m:
                art, rest = m[1], m[2].strip()
                if art in records or art in titles:
                    current = None            # repeated article (appendix reprint): ignore until a new one
                    continue
                if art.count(".") == 1 and len(rest) < 90 and not rest.endswith("."):
                    titles[art] = rest        # section heading such as "B1.4 Official Meetings"
                    current = art
                    records[art] = {"page": page_no, "lines": []}
                else:
                    current = art
                    records[art] = {"page": page_no, "lines": [rest]}
                continue
            if current:
                records[current]["lines"].append(line.strip())
    out = []
    for art, rec in records.items():
        text = _squash(" ".join(rec["lines"]))
        if not text:
            continue
        parent = art.rsplit(".", 1)[0] if art.count(".") >= 2 else art.split(".")[0]
        title = titles.get(art) or titles.get(parent, "")
        out.append(RegulationArticle(article_id=f"SR-{art}", rulebook="sporting", version=version,
                                     title=title, parent_article=f"SR-{parent}", text=text,
                                     page_start=rec["page"], source_url=url))
    return out


# ---------------------------------------------------------------- numbered codes (ISC, Appendix H)

def _split_numbered(text_by_page: List[str], prefix: str, rulebook: str, version: str, url: str,
                    first_level_max: int) -> List[RegulationArticle]:
    """Split flat English text on headings like '12.2.1 ' or 'ARTICLE 12'. Keeps the first
    (longest-context) occurrence of each number, which skips the table of contents."""
    heading = re.compile(r"(?:ARTICLE\s+(\d{1,2})\b|(?<![\d.])(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)(?=\s+[A-Z(\"“]))")
    pieces: Dict[str, dict] = {}
    order: List[str] = []
    for page_no, text in enumerate(text_by_page, start=1):
        marks = list(heading.finditer(text))
        for i, m in enumerate(marks):
            num = m[1] or m[2]
            if m[1] and int(m[1]) > first_level_max:
                continue
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            body = _squash(text[m.end():end])
            if num in pieces:
                if len(body) > len(pieces[num]["text"]) and pieces[num]["toc"]:
                    pieces[num] = {"text": body, "page": page_no, "toc": False}
                continue
            pieces[num] = {"text": body, "page": page_no, "toc": len(body) < 60 and bool(re.search(r"\d+\s*$", body))}
            order.append(num)
    out = []
    for num in order:
        rec = pieces[num]
        if rec["toc"] or len(rec["text"]) < 20:
            continue
        title = re.split(r"(?<=[a-z])\s(?=[A-Z][a-z])|[.:]", rec["text"], maxsplit=1)[0][:80]
        parent = num.rsplit(".", 1)[0] if "." in num else None
        out.append(RegulationArticle(article_id=f"{prefix}-{num}", rulebook=rulebook, version=version,
                                     title=title, parent_article=f"{prefix}-{parent}" if parent else None,
                                     text=rec["text"][:6000], page_start=rec["page"], source_url=url))
    return out


def parse_isc(path: Path, version: str, url: str) -> List[RegulationArticle]:
    """From Article 12 on, the English column numbers paragraphs relative to the article
    ('2.1' inside Article 12 is 12.2.1). The full page text carries the 'ARTICLE 12 ...'
    headings, so track the current top-level article and rebuild absolute numbers."""
    reader = PdfReader(path)
    top_re = re.compile(r"ARTICLE\s+(\d{1,2})\s+[A-Z]")
    head_re = re.compile(r"(?<![\w.])(\d{1,2})\.(\d{1,2})(?:\.(\d{1,2}))?(?![\d.]|\.[a-z])\s+(?=[A-Z])")
    records: Dict[str, dict] = {}
    order: List[str] = []
    top = 1
    for page_no, page in enumerate(reader.pages, start=1):
        full = _squash(link.clean(page.extract_text() or ""))
        tops = [int(n) for n in top_re.findall(full)]
        page_top = tops[-1] if tops else top
        eng = _squash(english_column(page))
        marks = list(head_re.finditer(eng))
        for i, m in enumerate(marks):
            a, b, c = int(m[1]), int(m[2]), m[3]
            preceding = eng[max(0, m.start() - 12):m.start()].lower()
            if "article" in preceding or "art." in preceding:
                continue                      # a cross-reference, not a heading
            if a == page_top or page_top < 12:
                num = f"{a}.{b}" + (f".{c}" if c else "")
            else:
                num = f"{page_top}.{a}.{b}" + (f".{c}" if c else "")
            end = marks[i + 1].start() if i + 1 < len(marks) else len(eng)
            body = eng[m.end():end].strip()
            if num in records:
                records[num]["text"] += " " + body
                continue
            records[num] = {"text": body, "page": page_no}
            order.append(num)
        top = page_top
    out = []
    for num in order:
        text = _squash(records[num]["text"])
        if len(text) < 20 or re.fullmatch(r"[^.]{0,80}\d+", text):
            continue                          # table-of-contents line
        parent = num.rsplit(".", 1)[0]
        title = re.split(r"[.:]", text, maxsplit=1)[0][:80]
        out.append(RegulationArticle(article_id=f"ISC-{num}", rulebook="isc", version=version, title=title,
                                     parent_article=f"ISC-{parent}", text=text[:6000],
                                     page_start=records[num]["page"], source_url=url))
    return out


def parse_appendix_h(path: Path, version: str, url: str) -> List[RegulationArticle]:
    pages = [english_column(p) for p in PdfReader(path).pages]
    return _split_numbered(pages, "APH", "appendix_h", version, url, first_level_max=12)


# ---------------------------------------------------------------- Appendix L Chapter IV

def parse_appendix_l(path: Path, version: str, url: str) -> List[RegulationArticle]:
    reader = PdfReader(path)
    marker = "CHAPTER IV - CODE OF DRIVING CONDUCT ON CIRCUITS"
    # the marker also appears in the table of contents; the chapter itself starts with article 1
    start = [i for i, p in enumerate(reader.pages)
             if marker in (t := _squash(english_column(p))) and "Observance of signals" in t][-1]
    text, page_of = "", []
    for i in range(start, len(reader.pages)):
        t = _squash(english_column(reader.pages[i]))
        if i > start and re.search(r"CHAPTER V\b", t):
            t = t[:re.search(r"CHAPTER V\b", t).start()]
            text += " " + t
            page_of.append((len(text), i + 1))
            break
        text += " " + t
        page_of.append((len(text), i + 1))
    text = re.sub(r"ANNEXE L\s+APPENDIX L\s+(?:ANNEXE L 2026 / APPENDIX L 2026\s+)?Page \d+ de \d+", " ", text)
    text = _squash(text.split(marker, 1)[1])

    def page_at(pos: int) -> int:
        return next((p for end, p in page_of if pos < end), page_of[-1][1])

    out: List[RegulationArticle] = []
    articles = list(re.finditer(r"(?<![\w.])(\d{1,2})\.\s+([A-Z][^.]{2,80}?)(?=\s{1,3}(?:a\)|[A-Z]))", text))
    for i, m in enumerate(articles):
        num, title = m[1], m[2].strip()
        end = articles[i + 1].start() if i + 1 < len(articles) else len(text)
        body = text[m.end():end].strip()
        paras = list(re.finditer(r"(?<![\w(])([a-z])\)\s", body))
        if not paras:
            out.append(RegulationArticle(article_id=f"APL-IV-{num}", rulebook="appendix_l", version=version,
                                         title=title, parent_article=None, text=body,
                                         page_start=page_at(m.start()), source_url=url))
            continue
        intro = body[:paras[0].start()].strip()
        for j, p in enumerate(paras):
            p_end = paras[j + 1].start() if j + 1 < len(paras) else len(body)
            para_text = body[p.end():p_end].strip()
            if intro and j == 0:
                para_text = intro + " " + para_text
            out.append(RegulationArticle(article_id=f"APL-IV-{num}{p[1]}", rulebook="appendix_l",
                                         version=version, title=title, parent_article=f"APL-IV-{num}",
                                         text=para_text, page_start=page_at(m.start()), source_url=url))
    seen, unique = set(), []
    for a in out:
        if a.article_id not in seen:
            seen.add(a.article_id)
            unique.append(a)
    return unique


# ---------------------------------------------------------------- Appendix B

def parse_appendix_b(path: Path, version: str, url: str) -> List[RegulationArticle]:
    out = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        text = _squash(link.clean(page.extract_text() or ""))
        if text:
            out.append(RegulationArticle(article_id=f"APB-p{i}", rulebook="appendix_b", version=version,
                                         title="Stewards' penalty guidelines", text=text,
                                         page_start=i, source_url=url))
    return out


APPENDIX_H = {"rulebook": "appendix_h", "version": "Appendix H 2026, published 2026-10-19",
              "url": "https://www.fia.com/system/files/documents/appendix_h_2026_published_19102026.pdf",
              "pattern": "appendix_h_2026*.pdf"}

PARSERS = [
    ("sporting", "fia_2026_f1_regulations_-_section_b_sporting_*.pdf", parse_sporting),
    ("isc", "2026_international_sporting_code_*.pdf", parse_isc),
    ("appendix_l", "appendix_l_2026_*.pdf", parse_appendix_l),
    ("appendix_h", APPENDIX_H["pattern"], parse_appendix_h),
    ("appendix_b", "appendix_b_*.pdf", parse_appendix_b),
]


def parse_all() -> List[RegulationArticle]:
    versions = _versions()
    versions.setdefault("appendix_h", APPENDIX_H)
    out: List[RegulationArticle] = []
    for rulebook, pattern, fn in PARSERS:
        meta = versions[rulebook]
        arts = fn(_pdf(pattern), meta["version"], meta["url"])
        print(f"  {rulebook:11s} {len(arts):4d} articles")
        out.extend(arts)
    return out


def write_jsonl(items: Iterable[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")
