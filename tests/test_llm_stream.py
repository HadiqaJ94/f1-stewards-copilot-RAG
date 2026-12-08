"""chat_stream yields text pieces in order and meters the usage from the last chunk (no network)."""
from types import SimpleNamespace as NS

from f1copilot import llm


def _chunk(text=None, usage=None):
    choices = [NS(delta=NS(content=text))] if text is not None else []
    return NS(choices=choices, usage=usage)


class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return iter([_chunk("Rule "), _chunk("APL-IV-2d "), _chunk("may apply."),
                     _chunk(usage=NS(prompt_tokens=100, completion_tokens=20))])


def test_chat_stream_yields_pieces_and_meters(monkeypatch):
    fake = _FakeCompletions()
    monkeypatch.setattr(llm, "get_client", lambda: NS(chat=NS(completions=fake)))
    before = llm.cost.usd()
    text = "".join(llm.chat_stream([{"role": "user", "content": "q"}], model="anthropic/claude-haiku-5.5"))
    assert text == "Rule APL-IV-2d may apply."
    assert fake.kwargs["stream"] is True and fake.kwargs["stream_options"] == {"include_usage": True}
    assert "extra_body" not in fake.kwargs                       # Mistral route only for Mistral models
    assert abs(llm.cost.usd() - before - (100 * 0.10 + 20 * 0.50) / 1e6) < 1e-12
