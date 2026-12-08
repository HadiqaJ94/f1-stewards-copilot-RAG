"""Chunking checks (C1 to C4) and rulebook parsing checks on the built files (D8 to D11)."""

import json

import pytest

from f1copilot import config
from f1copilot.chunk import expected_chunks, window


def test_window_covers_text_with_overlap():
    words = list(range(500))
    spans = window(words, c=200, o=50)
    assert spans[0] == (0, 200) and spans[1] == (150, 350)
    assert spans[-1][1] == 500
    assert len(spans) == expected_chunks(500)


def test_short_text_is_one_chunk():
    assert window(list(range(120))) == [(0, 120)]
    assert expected_chunks(120) == 1


def _load(name):
    path = config.PROCESSED / name
    if not path.exists():
        pytest.skip(f"{name} not built; run scripts 04 and 05")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_key_articles_parsed_correctly():
    arts = {a["article_id"]: a for a in _load("regulations.jsonl")}
    assert arts["APL-IV-2c"]["text"].startswith("Drivers must use the track at all times")
    assert arts["APL-IV-2d"]["text"].startswith("Causing a collision")
    assert "track at all times" in arts["SR-B1.8.6"]["text"]
    assert arts["ISC-12.4.1"]["text"].startswith("Penalties may be inflicted")
    assert "APH-2.5.5" in arts


@pytest.mark.parametrize("variant", ["A", "B"])
def test_chunk_ids_unique_and_every_document_covered(variant):
    chunks = _load(f"chunks_{variant}.jsonl")
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    decisions = {json.loads(l)["doc_id"] for l in (config.PROCESSED / "decisions.jsonl").read_text(encoding="utf-8").splitlines()}
    assert decisions <= {c["doc_id"] for c in chunks if c["source"] == "decisions"}
    articles = {a["article_id"] for a in _load("regulations.jsonl")}
    covered = {a for c in chunks for a in c["article_ids"]}
    assert articles <= covered
