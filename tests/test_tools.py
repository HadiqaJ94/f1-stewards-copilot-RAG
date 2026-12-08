"""Offline tests for the tool layer: calculator + the dispatch gatekeeper.

These need no FAISS index and no network, so they run anywhere for free.
Run with:  uv run pytest tests/test_tools.py -q
"""
from f1copilot.tools import calculator, dispatch, validate_args, REGISTRY, SCHEMA_BY_NAME


def test_calculator_basic():
    assert calculator("5 + 2*10") == 25
    assert calculator("(62 + 45) / 2") == 53.5


def test_calculator_div_zero_is_an_observation_not_a_crash():
    assert str(calculator("1/0")).startswith("INVALID_EXPRESSION")


def test_calculator_blocks_injection():
    assert str(calculator('__import__("os")')).startswith("INVALID_EXPRESSION")


def test_registry_and_schemas_match():
    # Every advertised tool has a real function behind it, and vice versa.
    assert set(REGISTRY) == set(SCHEMA_BY_NAME)


def test_dispatch_unknown_tool_is_rejected():
    out = dispatch("teleport", {})
    assert out["kind"] == "dispatch_reject" and out["ok"] is False


def test_dispatch_rejects_bad_arguments():
    assert dispatch("calculator", {"wrong": 1})["kind"] == "dispatch_reject"      # unknown arg
    assert dispatch("calculator", {})["kind"] == "dispatch_reject"                # missing required
    assert dispatch("search_regulations", {"query": "x", "k": "five"})["kind"] == "dispatch_reject"  # bad type


def test_dispatch_runs_a_valid_call():
    out = dispatch("calculator", {"expression": "3 * 7"})
    assert out["ok"] is True and out["observation"] == 21


def test_final_answer_is_registered():
    # The terminator tool must be advertised to the model AND runnable.
    assert "final_answer" in SCHEMA_BY_NAME
    assert "final_answer" in REGISTRY


def test_final_answer_echoes_the_answer():
    out = dispatch("final_answer", {"answer": "Rule APL-IV-2b applies.", "citations": ["APL-IV-2b"]})
    assert out["ok"] is True
    assert out["observation"]["answer"] == "Rule APL-IV-2b applies."
    assert out["observation"]["citations"] == ["APL-IV-2b"]
