"""Task G7: retrieval metrics, standard definitions.

A retrieved item is relevant when it covers a gold label. For regulation chunks the labels
are article IDs (a variant A chunk can cover several articles); for decision chunks the
label is the doc_id.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Set


def _relevant(labels: Iterable[str], gold: Set[str]) -> bool:
    return any(l in gold for l in labels)


def precision_at_k(ranked: Sequence[Sequence[str]], gold: Set[str], k: int) -> float:
    """Share of the top k items that are relevant (divides by k)."""
    return sum(_relevant(r, gold) for r in ranked[:k]) / k


def recall_at_k(ranked: Sequence[Sequence[str]], gold: Set[str], k: int) -> float:
    """Share of gold labels covered by the top k items."""
    if not gold:
        return 0.0
    covered = {l for r in ranked[:k] for l in r if l in gold}
    return len(covered) / len(gold)


def mrr(ranked: Sequence[Sequence[str]], gold: Set[str]) -> float:
    """1 / rank of the first relevant item, 0 if none is retrieved."""
    for i, r in enumerate(ranked, start=1):
        if _relevant(r, gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[Sequence[str]], gold: Set[str], k: int) -> float:
    """Binary-gain nDCG: rewards relevant items near the top. An item gains only if it covers
    a gold label not covered higher up, so two chunks of the same article cannot push it above 1."""
    seen: Set[str] = set()
    dcg = 0.0
    for i, r in enumerate(ranked[:k], start=1):
        new = {l for l in r if l in gold} - seen
        if new:
            dcg += 1.0 / math.log2(i + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
