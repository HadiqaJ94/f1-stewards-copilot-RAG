"""Tasks D4, D5 and D7: stewards' PDF -> StewardsDecision.

Three layouts exist in the 2026 documents:
  structured     labelled fields (No / Driver, Competitor, Time, Session, Fact,
                 Infringement, Decision, Reason): investigations and penalties
  lap_deletions  'Deleted Lap Times' tables (track limits): Session, Fact, a table, Decision
  letter         free text, e.g. permission to start
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader

from f1copilot import link
from f1copilot.schemas import SEVERITY, Penalty, StewardsDecision
from f1copilot.scrape import ManifestRow, decision_path

LABELS = ["No / Driver", "Competitor", "Time", "Session", "Fact", "Infringement", "Offence", "Decision", "Reason"]
_LABEL_RE = re.compile(r"^\s*(" + "|".join(re.escape(l) for l in LABELS) + r")\b\s*(.*)$")

# Boilerplate that ends the Reason field.
_TAIL = re.compile(
    r"(Competitors are reminded|Decisions of the Stewards are taken|The Stewards\s*$|"
    r"Nish Shetty|Enclosed\s)", re.M)


def pdf_text(path: Path) -> str:
    return link.clean("\n".join(page.extract_text() or "" for page in PdfReader(path).pages))


def _main_body(text: str) -> str:
    """Deleted-lap-time documents start with a cover page; keep the part with the labelled fields."""
    idx = text.find("have considered the following")
    return text[idx:] if idx >= 0 else text


def extract_fields(text: str) -> Dict[str, str]:
    """Split the labelled block into fields; a field runs until the next label line."""
    fields: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in _main_body(text).splitlines():
        m = _LABEL_RE.match(line)
        if m and (m[1] not in fields or m[1] == "Time"):
            current = m[1]
            if current == "Time" and "Time" in fields:
                current = "Time_2"   # the first Time is the publication time
            fields[current] = [m[2].strip()]
            continue
        if current:
            fields[current].append(line.strip())
    out = {k: re.sub(r"\s+", " ", " ".join(v)).strip() for k, v in fields.items()}
    if "Offence" in out and "Infringement" not in out:
        out["Infringement"] = out.pop("Offence")
    if "Reason" in out:
        out["Reason"] = _TAIL.split(out["Reason"])[0].strip()
    if "Decision" in out:
        out["Decision"] = re.split(r"\s(?:Reason|Competitors are reminded)\b", out["Decision"])[0].strip()
    return out


def parse_date(text: str) -> Optional[str]:
    m = re.search(r"Date\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", text)
    if not m:
        return None
    try:
        return datetime.strptime(m[1], "%d %B %Y").date().isoformat()
    except ValueError:
        return None


_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "ten": "10"}


def parse_penalties(decision: str) -> Tuple[List[Penalty], Optional[int]]:
    """Task D7: decision sentence -> penalties and penalty points."""
    d = decision.lower()
    for word, num in _NUMBER_WORDS.items():
        d = re.sub(rf"\b{word}\b(?=\s+grid)", num, d)
    found: List[Penalty] = []
    if re.search(r"disqualif", d):
        found.append(Penalty(type="disqualification"))
    if re.search(r"pit\s*lane", d) and re.search(r"start", d):
        found.append(Penalty(type="pit_lane_start"))
    m = re.search(r"(\d+)\s*(?:-\s*)?(?:place\s+)?grid(?:\s+place)?", d) or re.search(r"drop\s+of\s+(\d+)\s+grid", d)
    if m:
        found.append(Penalty(type="grid_drop", grid_places=int(m[1])))
    if re.search(r"stop\s*(?:and|&|/|-)\s*go", d):
        found.append(Penalty(type="stop_go"))
    if re.search(r"drive[\s-]*through", d):
        found.append(Penalty(type="drive_through"))
    m = re.search(r"(\d+)\s*(?:-\s*)?second", d)
    if m and not re.search(r"stop\s*(?:and|&|/|-)\s*go", d):
        found.append(Penalty(type="time_penalty", seconds=int(m[1])))
    m = re.search(r"(?:€|eur(?:o|os)?\s*)\s*([\d.,\s]+\d)", decision, re.I) or re.search(r"fined", d)
    if m:
        amount = None
        if hasattr(m, "group") and m.lastindex:
            digits = re.sub(r"[^\d]", "", m[1])
            amount = int(digits) if digits else None
        found.append(Penalty(type="fine", fine_eur=amount))
    if re.search(r"delet\w*\s+(?:of\s+)?(?:the\s+)?lap\s+time|lap\s+time.*\bdeleted\b|hereby\s+deleted", d):
        found.append(Penalty(type="lap_time_deleted"))
    if "reprimand" in d:
        found.append(Penalty(type="reprimand"))
    if re.search(r"\bwarning\b", d):
        found.append(Penalty(type="warning"))
    if re.search(r"no\s+further\s+action|no\s+penalty\s+(?:is\s+)?(?:applied|imposed)", d):
        found.append(Penalty(type="no_further_action"))
    points = re.search(r"(\d+)\s+penalty\s+points?", d)
    return found, int(points[1]) if points else None


def _primary(penalties: List[Penalty]) -> str:
    types = {p.type for p in penalties}
    return next((t for t in SEVERITY if t in types), "other")


def parse(row: ManifestRow, path: Optional[Path] = None) -> StewardsDecision:
    path = path or decision_path(row)
    text = pdf_text(path)
    f = extract_fields(text)
    no_driver = f.get("No / Driver", "")
    car = re.match(r"(\d+)\s*-\s*(.+)", no_driver)
    doc_no = re.search(r"Document\s+(\d+)", text)
    title = re.sub(r"^Doc\s+\d+\s*-\s*", "", row.title)

    if "deleted lap time" in row.title.lower():
        kind = "lap_deletions"
    elif "Fact" in f and "Decision" in f:
        kind = "structured"
    else:
        kind = "letter"

    if kind == "letter":
        body = re.split(r"Competitors are reminded", text)[0]
        decision = re.sub(r"\s+", " ", body).strip()
        fact = decision
        penalties, points = parse_penalties(decision)
        if "permission" in row.title.lower() or "grant permission" in decision.lower():
            penalties = [Penalty(type="permission")]
        elif "referring this matter to the stewards" in decision.lower():
            # Technical Delegate's report: a referral, the stewards' ruling is a separate document
            penalties = [Penalty(type="referred_to_stewards")]
    else:
        decision = f.get("Decision", "")
        fact = f.get("Fact", "")
        penalties, points = parse_penalties(decision)
    infringement = f.get("Infringement", "")
    cited = link.cited_articles(infringement)
    if not cited and kind != "structured":
        # letters and lap-time tables cite the rule inside the text ("in accordance with Article ...")
        cited = link.cited_articles(decision)

    cleaned = re.sub(r"[ \t]+", " ", text).strip()
    return StewardsDecision(
        # the FIA title gives the number; a few titles lack it, so fall back to the PDF's own
        doc_id=f"2026-R{(row.round or 0):02d}-doc{(row.doc_no or (int(doc_no[1]) if doc_no else 0)):03d}",
        gp=row.gp, round=row.round, doc_type=row.doc_type, kind=kind,
        document_no=int(doc_no[1]) if doc_no else row.doc_no, title=title,
        date=parse_date(text), session=f.get("Session") or None,
        car=int(car[1]) if car else None, driver=car[2].strip() if car else None,
        competitor=f.get("Competitor") or None,
        fact=fact, infringement=infringement, cited_articles=cited,
        decision=decision, penalties=penalties, penalty_type=_primary(penalties),
        penalty_points=points, reason=f.get("Reason", ""), text=cleaned,
        source_url=row.url, sha256=row.sha256,
    )


def is_complete(d: StewardsDecision) -> bool:
    """D5 target: what counts as 'parsed' for the 95% check."""
    if d.kind == "structured":
        # power-unit and media penalties have no session, so session is not required here
        return bool(d.fact and d.decision and d.penalty_type != "other")
    if d.kind == "lap_deletions":
        return bool(d.session and d.penalty_type == "lap_time_deleted")
    return bool(d.decision and d.penalty_type != "other")
