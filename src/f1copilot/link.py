"""Task D6: turn the 'Infringement' text of a decision into canonical article IDs.

Canonical IDs (also used by the regulation parser):
  SR-B1.6.2   F1 Regulations Section B (Sporting); C-prefixed articles are Technical: TR-C3.2.1
  ISC-12.2.1  International Sporting Code
  APL-IV-2d   Appendix L, Chapter IV, article 2, paragraph d
  APH-2.4.5   Appendix H
Sub-paragraph letters below article level (b) i) ...) are kept only for Appendix L,
where the paragraph letter is the rule itself (2b forcing off, 2d causing a collision).
"""

from __future__ import annotations

import re
from typing import List

_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}


def clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    # pypdf sometimes splits words across a line break: "Regula tions", "Regu lations"
    text = re.sub(r"\bRegu\s*la\s*tions\b", "Regulations", text)
    return re.sub(r"[ \t]+", " ", text)


def cited_articles(infringement: str) -> List[str]:
    """All canonical article IDs cited in an infringement sentence, in order, without duplicates."""
    t = clean(infringement)
    out: List[str] = []

    # Appendix L, Chapter IV, Article 2(d) / Art 2 d) / Article 2b) / Article 2c
    for m in re.finditer(r"Appendix\s+L[,\s]+Chapter\s+([IVX]+)[,\s]+Art(?:icle|\.)?\s*(\d+)\s*\(?\s*([a-z])?\)?", t, re.I):
        chap, num, letter = m[1].upper(), m[2], (m[3] or "").lower()
        out.append(f"APL-{chap}-{num}{letter}")

    # Appendix H, Article 2.4.5 b)
    for m in re.finditer(r"Appendix\s+H[,\s]+Art(?:icle|\.)?\s*(\d+(?:\.\d+)*)", t, re.I):
        out.append(f"APH-{m[1]}")

    # Article B1.6.2 b) i) of the FIA F1 Regulations / Article C3.2 ...
    for m in re.finditer(r"Art(?:icle|\.)?s?\s*([BC])\s*(\d+(?:\.\d+)*)([a-z])?", t):
        prefix = "SR" if m[1] == "B" else "TR"
        out.append(f"{prefix}-{m[1]}{m[2]}")

    # Article 12.2.1 c) of the (FIA) International Sporting Code, not inside an Appendix reference
    for m in re.finditer(r"Art(?:icle|\.)?\s*(\d+(?:\.\d+)*)(?:\.?[a-z])?\s*\)?\s+of\s+the\s+(?:FIA\s+)?International\s+Sporting\s+Code", t, re.I):
        before = t[max(0, m.start() - 40):m.start()]
        if not re.search(r"Appendix\s+[A-Z]", before):
            out.append(f"ISC-{m[1]}")

    seen, unique = set(), []
    for a in out:
        if a not in seen:
            seen.add(a)
            unique.append(a)
    return unique


def parents(article_id: str) -> List[str]:
    """SR-B1.6.2 -> [SR-B1.6.2, SR-B1.6, SR-B1]; APL-IV-2d -> [APL-IV-2d, APL-IV-2]."""
    if article_id.startswith("APL-"):
        base = re.sub(r"[a-z]$", "", article_id)
        return [article_id] + ([base] if base != article_id else [])
    prefix, num = article_id.split("-", 1)
    parts = num.split(".")
    return [f"{prefix}-{'.'.join(parts[:i])}" for i in range(len(parts), 0, -1)]
