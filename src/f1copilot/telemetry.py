"""Task I1: one JSON line per model or tool call, in runs/YYYYMMDD.jsonl.

Fields: ts, run_id, question_id, kind (chat, embed, tool), name, model, tokens_in,
tokens_out, cost_usd, latency_ms, ok, error. Aggregated later by eval/summarize.py.
"""

from __future__ import annotations

import contextvars
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from f1copilot import config

_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="adhoc")
_question_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("question_id", default=None)


def new_run(question_id: Optional[str] = None) -> str:
    """Start a new run (one question or one agent task); later events carry its id."""
    run_id = uuid.uuid4().hex[:12]
    _run_id.set(run_id)
    _question_id.set(question_id)
    return run_id


def log_event(kind: str, name: str, **fields: Any) -> Dict[str, Any]:
    event = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "run_id": _run_id.get(),
        "question_id": _question_id.get(),
        "kind": kind,
        "name": name,
        **fields,
    }
    config.RUNS.mkdir(parents=True, exist_ok=True)
    path = config.RUNS / f"{datetime.now():%Y%m%d}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    return event


@contextmanager
def timed(kind: str, name: str, **fields: Any):
    """Time a block and log it. The block can add fields (tokens, cost) to the yielded dict."""
    extra: Dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        yield extra
    except Exception as e:
        log_event(kind, name, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                  ok=False, error=f"{type(e).__name__}: {e}"[:300], **fields, **extra)
        raise
    log_event(kind, name, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
              ok=extra.pop("ok", True), error=extra.pop("error", None), **fields, **extra)
