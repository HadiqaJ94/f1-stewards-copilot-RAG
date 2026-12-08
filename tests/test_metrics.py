"""Metric definitions checked on hand-computed examples."""

import pytest

from f1copilot.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

GOLD = {"APL-IV-2d"}
RANKED = [["SR-B1.8.6"], ["APL-IV-2d"], ["APL-IV-2b"], ["APL-IV-2d", "APL-IV-2e"], ["X"]]


def test_precision_at_k():
    assert precision_at_k(RANKED, GOLD, 5) == pytest.approx(2 / 5)
    assert precision_at_k(RANKED, GOLD, 1) == 0


def test_recall_at_k():
    assert recall_at_k(RANKED, GOLD, 1) == 0
    assert recall_at_k(RANKED, GOLD, 2) == 1
    assert recall_at_k(RANKED, {"APL-IV-2d", "SR-B9.9"}, 5) == 0.5


def test_mrr_uses_first_relevant_rank():
    assert mrr(RANKED, GOLD) == 0.5
    assert mrr([["X"]], GOLD) == 0


def test_ndcg_binary():
    import math
    # first relevant at rank 2; the repeat of the same article at rank 4 earns nothing
    assert ndcg_at_k(RANKED, GOLD, 5) == pytest.approx(1 / math.log2(3))
    two = {"APL-IV-2d", "APL-IV-2e"}
    assert ndcg_at_k(RANKED, two, 5) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k([["APL-IV-2d"]], GOLD, 5) == 1.0
