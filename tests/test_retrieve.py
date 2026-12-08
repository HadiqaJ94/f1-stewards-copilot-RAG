"""Retrieval tests: tokenizer, RRF arithmetic and filters. Index-based tests use BM25 only (no API calls)."""

import pytest

from f1copilot import config
from f1copilot.chunk import Chunk
from f1copilot.index import index_paths, tokenize
from f1copilot.retrieve import Hit, bm25_search, rrf_fuse


def test_tokenize_keeps_article_references():
    assert "b1.8.6" in tokenize("Breach of Article B1.8.6 of the FIA F1 Regulations")
    assert "2d" in tokenize("Appendix L Chapter IV 2(d)")
    assert "2d" in tokenize("Article 2 d) of the ISC")
    assert "the" not in tokenize("the track")


def _hit(cid, rank):
    return Hit(Chunk(chunk_id=cid, variant="B", source="regulations", text=cid), 0.0, rank)


def test_rrf_by_hand():
    # chunk x is 1st for BM25 and 4th for dense: 1/61 + 1/64
    dense = [_hit("a", 1), _hit("b", 2), _hit("c", 3), _hit("x", 4)]
    bm25 = [_hit("x", 1), _hit("a", 2)]
    fused = {h.chunk.chunk_id: h.score for h in rrf_fuse(dense, bm25)}
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 64)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert [h.chunk.chunk_id for h in rrf_fuse(dense, bm25)][:2] == ["a", "x"]


needs_index = pytest.mark.skipif(not index_paths("B", "decisions")[0].exists(),
                                 reason="indexes not built; run scripts/06_index.py")


@needs_index
def test_bm25_finds_article_by_number():
    hits = bm25_search("Appendix L Chapter IV 2(d)", source="regulations", k=3)
    assert hits[0].chunk.article_ids == ["APL-IV-2d"]


@needs_index
def test_max_round_filter_prevents_test_set_leakage():
    hits = bm25_search("collision time penalty", source="decisions", k=50, max_round=17)
    assert hits and all(h.chunk.round <= 17 for h in hits)


@needs_index
def test_driver_and_gp_filters():
    hits = bm25_search("collision", source="decisions", k=10, driver="Antonelli", gp="Chinese")
    assert hits and all("Antonelli" in (h.chunk.driver or "") and "Chinese" in h.chunk.gp for h in hits)


@needs_index
def test_precedent_search_never_uses_source_or_test_round_decisions(monkeypatch):
    """Leakage guard: the decision a question came from, and test-round decisions, are not precedents."""
    import f1copilot.retrieve as R
    monkeypatch.setattr(R, "dense_search", lambda *a, **k: [])      # BM25 only: no API call in tests
    seen = []
    real_bm25 = R.bm25_search

    def spy(*a, **k):
        hits = real_bm25(*a, **k)
        seen.extend(hits)
        return hits
    monkeypatch.setattr(R, "bm25_search", spy)
    hits = R.precedent_search("car released from the garage in an unsafe condition", k=5,
                              max_round=17, exclude_doc="2026-R01-doc041")
    assert hits and hits[0].chunk.article_ids == ["SR-B1.6.2"]
    assert seen and all(h.chunk.round <= 17 and h.chunk.doc_id != "2026-R01-doc041" for h in seen)
