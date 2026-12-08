"""OpenRouter client, metered chat and embedding calls.

Run `uv run python -m f1copilot.llm` for the smoke test (task S5).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from typing import Iterator, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from f1copilot import config, telemetry

load_dotenv(config.ROOT / ".env")

# Status codes where retrying cannot help: bad request, bad key, no credits, forbidden, bad model slug.
FATAL_STATUS = {400, 401, 402, 403, 404, 422}
MAX_ATTEMPTS = 5


def price(kind: str, model: Optional[str], tokens_in: int, tokens_out: int) -> float:
    """USD for one call. Chat models are priced per model (generator and judge differ)."""
    if kind == "embed":
        return tokens_in * config.PRICES["embed_in"] / 1e6
    p_in, p_out = config.MODEL_PRICES.get(model or config.CHAT_MODEL,
                                          (config.PRICES["chat_in"], config.PRICES["chat_out"]))
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


class CostTracker:
    """Token meter: every API call adds its usage; cost converts at the price table."""

    def __init__(self) -> None:
        self.log: Counter = Counter()
        self.reported_usd = 0.0  # OpenRouter's own usage.cost, a cross-check for our meter
        self.total_usd = 0.0     # priced per call, so a judge model is billed at its own price

    def add(self, usage, kind: str, model: Optional[str] = None) -> None:
        if usage is None:
            return
        # Embedding responses carry prompt_tokens (and total_tokens) but no completion_tokens.
        tokens_in = getattr(usage, "prompt_tokens", None) or getattr(usage, "total_tokens", 0) or 0
        self.log[f"{kind}_in"] += tokens_in
        self.log[f"{kind}_out"] += getattr(usage, "completion_tokens", 0) or 0
        self.log[f"{kind}_calls"] += 1
        self.total_usd += price(kind, model, tokens_in, getattr(usage, "completion_tokens", 0) or 0)
        reported = getattr(usage, "cost", None)
        if isinstance(reported, (int, float)):
            self.reported_usd += reported

    def usd(self) -> float:
        return self.total_usd

    def report(self, label: str = "") -> str:
        line = f"meter{' - ' + label if label else ''}: {dict(self.log)} -> ${self.usd():.6f}"
        if self.reported_usd:
            line += f" (OpenRouter reports ${self.reported_usd:.6f})"
        print(line)
        return line


cost = CostTracker()
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    """Create the OpenRouter client on first use, with a clear error if the key is missing."""
    global _client
    if _client is None:
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and put your key in it."
            )
        _client = OpenAI(api_key=key, base_url=config.OPENROUTER_BASE_URL, max_retries=0)
    return _client


def _with_retries(call, what: str):
    """Exponential backoff on transient errors (429, timeouts, 5xx); fail fast on fatal ones."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except Exception as e:  # the openai SDK raises several exception types
            status = getattr(e, "status_code", None)
            if status in FATAL_STATUS or attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{what} failed (status {status}): {e}") from e
            wait = 2 ** attempt
            print(f"{what}: {type(e).__name__} on attempt {attempt}/{MAX_ATTEMPTS}, retrying in {wait}s")
            time.sleep(wait)


def chat(messages, tools=None, response_format=None, temperature: float = 0.0,
         model: str = config.CHAT_MODEL):
    """One metered chat call. Pass `tools` for tool calling or a Pydantic `response_format`."""
    client = get_client()
    kwargs = _chat_kwargs(model, messages, temperature)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    def call():
        if response_format is not None:
            return client.beta.chat.completions.parse(response_format=response_format, **kwargs)
        return client.chat.completions.create(**kwargs)

    with telemetry.timed("chat", "chat", model=model) as t:
        response = _with_retries(call, "chat")
        cost.add(response.usage, "chat", model)
        t.update(_usage_fields(response.usage, "chat", model))
    return response


def _chat_kwargs(model: str, messages, temperature: float) -> dict:
    kwargs = dict(model=model, messages=messages)
    if model.startswith("mistralai/"):
        kwargs["extra_body"] = config.PROVIDER_ROUTE
    if not model.startswith("openai/gpt-5"):
        kwargs["temperature"] = temperature
    return kwargs


def chat_stream(messages, temperature: float = 0.0, model: str = config.CHAT_MODEL) -> Iterator[str]:
    """Stream a plain-text answer piece by piece, for the interface.

    The full answer still takes as long, but the first words appear within about a second.
    Usage arrives in the last chunk (include_usage), so the call is metered like `chat`, and the
    run log also records the time to the first token. The caller must run the human-in-the-loop
    check (hitl.check_analysis) on the complete text before treating it as final.
    """
    client = get_client()
    kwargs = _chat_kwargs(model, messages, temperature)
    kwargs.update(stream=True, stream_options={"include_usage": True})
    with telemetry.timed("chat", "chat_stream", model=model) as t:
        start, first, usage = time.perf_counter(), None, None
        stream = _with_retries(lambda: client.chat.completions.create(**kwargs), "chat_stream")
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for choice in chunk.choices or []:
                piece = getattr(choice.delta, "content", None)
                if piece:
                    if first is None:
                        first = time.perf_counter() - start
                    yield piece
        cost.add(usage, "chat", model)
        t.update({**_usage_fields(usage, "chat", model),
                  "first_token_s": round(first, 3) if first is not None else None})


def embed(texts: List[str], model: str = config.EMBED_MODEL) -> List[List[float]]:
    """A batch of texts -> a list of vectors, metered."""
    client = get_client()
    with telemetry.timed("embed", "embed", model=model, n_texts=len(texts)) as t:
        response = _with_retries(lambda: client.embeddings.create(model=model, input=texts), "embed")
        cost.add(response.usage, "embed")
        t.update(_usage_fields(response.usage, "embed"))
    return [d.embedding for d in response.data]


def _usage_fields(usage, kind: str, model: Optional[str] = None) -> dict:
    """Tokens and cost of one call, for the run log."""
    tokens_in = getattr(usage, "prompt_tokens", None) or getattr(usage, "total_tokens", 0) or 0
    tokens_out = getattr(usage, "completion_tokens", 0) or 0
    usd = price(kind, model, tokens_in, tokens_out)
    return {"tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": round(usd, 8)}


def smoke_test() -> None:
    """Task S5: one chat call and one embedding, with tokens, latency and cost printed."""
    t0 = time.perf_counter()
    r = chat([{"role": "user", "content": "In one sentence: what do the FIA stewards do in Formula 1?"}])
    t1 = time.perf_counter()
    vectors = embed(["Causing a collision", "Leaving the track and gaining an advantage"])
    t2 = time.perf_counter()

    print("model:", r.model)
    print("reply:", r.choices[0].message.content.strip())
    print(f"chat latency: {t1 - t0:.2f}s | embed latency: {t2 - t1:.2f}s")
    print(f"embeddings: {len(vectors)} vectors of {len(vectors[0])} dims (expected {config.EMBED_DIM})")
    cost.report("smoke test")
    assert len(vectors[0]) == config.EMBED_DIM, "unexpected embedding size"


if __name__ == "__main__":
    smoke_test()
