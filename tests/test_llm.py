"""Offline tests for the cost meter (no API key needed)."""

from types import SimpleNamespace

from f1copilot.llm import CostTracker


def test_chat_cost_uses_the_default_model_price():
    meter = CostTracker()
    meter.add(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000), "chat")
    assert abs(meter.usd() - 0.60) < 1e-9  # Claude Haiku 5.5: 0.10 in + 0.50 out


def test_mistral_small_keeps_the_lab_price():
    meter = CostTracker()
    meter.add(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000), "chat",
              "mistralai/mistral-small-2603")
    assert abs(meter.usd() - 0.75) < 1e-9  # 0.15 in + 0.60 out


def test_embedding_usage_without_completion_tokens():
    meter = CostTracker()
    meter.add(SimpleNamespace(prompt_tokens=None, total_tokens=2_000_000), "embed")
    assert meter.log["embed_in"] == 2_000_000
    assert abs(meter.usd() - 0.20) < 1e-9


def test_none_usage_is_ignored():
    meter = CostTracker()
    meter.add(None, "chat")
    assert meter.usd() == 0
