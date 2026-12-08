"""Tasks C1 to C4: two chunking variants over the same corpus.

Variant A (baseline): fixed windows of C=200 words with O=50 words of overlap,
  applied to each rulebook as one long text and to each decision. Number of chunks per
  text: N = ceil(L / (C - O)) for L > C.
Variant B (structure-aware): one chunk per regulation article, prefixed with
  "rulebook > parent > title" so the article number is in both the embedding and BM25;
  articles over MAX_WORDS are split at sentence boundaries with one sentence of overlap.
  One chunk per stewards' document.

Every chunk keeps the regulation article IDs (or decision doc_id) it covers, so a
retrieval result can be scored against the gold articles of a question.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from f1copilot.parse_regs import RegulationArticle
from f1copilot.schemas import StewardsDecision

RULEBOOK_NAMES = {
    "sporting": "F1 Sporting Regulations (Section B)",
    "isc": "International Sporting Code",
    "appendix_l": "ISC Appendix L, Chapter IV (driving conduct)",
    "appendix_h": "ISC Appendix H (signals)",
    "appendix_b": "ISC Appendix B (stewards' penalty guidelines)",
}
MAX_WORDS = 400


class Chunk(BaseModel):
    chunk_id: str
    variant: str                      # "A" or "B"
    source: str                       # "regulations" or "decisions"
    rulebook: Optional[str] = None
    article_ids: List[str] = Field(default_factory=list)   # regulation articles covered
    doc_id: Optional[str] = None      # stewards' document covered
    round: Optional[int] = None
    gp: Optional[str] = None
    doc_type: Optional[str] = None
    penalty_type: Optional[str] = None
    driver: Optional[str] = None
    title: str = ""
    text: str
    n_words: int = 0


def expected_chunks(n_words: int, c: int = 200, o: int = 50) -> int:
    """Exact window count, ceil((L - O) / (C - O)). The usual shorthand writes the
    approximation ceil(L / (C - O)), which can be one higher for short texts."""
    return 1 if n_words <= c else math.ceil((n_words - o) / (c - o))


def window(words: List[str], c: int = 200, o: int = 50) -> List[tuple]:
    """(start, end) word offsets of fixed windows; the last one ends at the text end."""
    if len(words) <= c:
        return [(0, len(words))]
    spans, start = [], 0
    while start < len(words):
        end = min(start + c, len(words))
        spans.append((start, end))
        if end == len(words):
            break
        start += c - o
    return spans


def decision_text(d: StewardsDecision) -> str:
    """What gets embedded for a stewards' document: the labelled fields, not the boilerplate."""
    who = f"Car {d.car} - {d.driver}" if d.car else (d.competitor or "")
    parts = [
        f"{d.gp} (round {d.round}), {d.session or 'session not stated'}. {d.title}.",
        f"Driver: {who}." if who else "",
        f"Fact: {d.fact}" if d.fact else "",
        f"Infringement: {d.infringement}" if d.infringement else "",
        f"Decision: {d.decision}" if d.kind != "letter" else "",
        f"Reason: {d.reason}" if d.reason else "",
    ]
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def _decision_meta(d: StewardsDecision) -> dict:
    return dict(source="decisions", doc_id=d.doc_id, round=d.round, gp=d.gp, doc_type=d.doc_type,
                penalty_type=d.penalty_type, driver=d.driver, title=d.title)


def _article_text(a: RegulationArticle) -> str:
    raw = a.article_id.split("-", 1)[1]
    head = f"{RULEBOOK_NAMES[a.rulebook]} > {raw} {a.title}".strip()
    return f"{head}. {a.text}"


def _sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(\d])", text) if s]


def variant_b(articles: List[RegulationArticle], decisions: List[StewardsDecision]) -> List[Chunk]:
    out: List[Chunk] = []
    for a in articles:
        head = _article_text(a).split(". ", 1)[0] + "."
        sents = _sentences(a.text)
        groups: List[List[str]] = [[]]
        for s in sents:
            if groups[-1] and len(" ".join(groups[-1] + [s]).split()) > MAX_WORDS:
                groups.append([groups[-1][-1]])          # one sentence of overlap
            groups[-1].append(s)
        for i, g in enumerate(groups):
            text = f"{head} {' '.join(g)}".strip()
            out.append(Chunk(chunk_id=f"B:{a.article_id}:{i}", variant="B", source="regulations",
                             rulebook=a.rulebook, article_ids=[a.article_id], title=a.title,
                             text=text, n_words=len(text.split())))
    for d in decisions:
        words = decision_text(d).split()
        spans = window(words, c=MAX_WORDS, o=50) if len(words) > MAX_WORDS + 100 else [(0, len(words))]
        for i, (s, e) in enumerate(spans):
            text = " ".join(words[s:e])
            out.append(Chunk(chunk_id=f"B:{d.doc_id}:{i}", variant="B", text=text,
                             n_words=e - s, **_decision_meta(d)))
    return out


def variant_a(articles: List[RegulationArticle], decisions: List[StewardsDecision],
              c: int = 200, o: int = 50) -> List[Chunk]:
    out: List[Chunk] = []
    by_book: Dict[str, List[RegulationArticle]] = defaultdict(list)
    for a in articles:
        by_book[a.rulebook].append(a)
    for book, arts in by_book.items():
        words: List[str] = []
        owner: List[str] = []                             # article id of every word
        for a in arts:
            w = _article_text(a).split()
            words += w
            owner += [a.article_id] * len(w)
        for i, (s, e) in enumerate(window(words, c, o)):
            ids = list(dict.fromkeys(owner[s:e]))
            out.append(Chunk(chunk_id=f"A:{book}:{i}", variant="A", source="regulations", rulebook=book,
                             article_ids=ids, title=RULEBOOK_NAMES[book], text=" ".join(words[s:e]),
                             n_words=e - s))
    for d in decisions:
        words = decision_text(d).split()
        for i, (s, e) in enumerate(window(words, c, o)):
            out.append(Chunk(chunk_id=f"A:{d.doc_id}:{i}", variant="A", text=" ".join(words[s:e]),
                             n_words=e - s, **_decision_meta(d)))
    return out
