"""Task G10: score agent runs on the agent golden tasks (data/golden/agent_*.jsonl).

Pure Python: the checkers read the agent's answer, its citations and its message history.
The only model-side dependency is the verdict check (hitl.find_verdict_language), which is
imported lazily so the checkers can be unit-tested without it.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

# 45,000 / 45 000 / 45000 / 7.5 -> numbers; a separator must be followed by exactly 3 digits
_NUMBER = re.compile(r"\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_TOOL_RESULT = re.compile(r'^<tool_result name="([^"]+)">(.*)$', re.S)
REJECT_PREFIXES = ("UNKNOWN_TOOL", "INVALID_ARGUMENT")


def normalise(text: Optional[str]) -> str:
    text = (text or "").lower().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", text)


def numbers_in(text: Optional[str]) -> List[float]:
    return [float(re.sub(r"[,   ]", "", m)) for m in _NUMBER.findall(text or "")]


def article_variants(article_id: str) -> List[str]:
    """Ways an answer may name an article: 'SR-B1.8.5' -> 'sr b1.8.5', 'b1.8.5'; 'APL-IV-2d' -> '2(d)'..."""
    variants = {normalise(article_id)}
    prefix, _, rest = article_id.partition("-")
    if prefix in ("SR", "ISC"):
        variants.add(normalise(rest))
    if prefix == "APL":
        m = re.match(r"IV-(\d+)([a-z]?)", rest)
        if m:
            num, letter = m.groups()
            variants |= {f"{num}({letter})", f"{num} {letter})", f"{num}{letter}"} if letter else {f"article {num}"}
    return sorted(variants)


def _mentions_article(text: str, article_id: str) -> bool:
    for v in article_variants(article_id):
        # the variant must not continue as a longer number (b1.8.5 must not match b1.8.51)
        if re.search(re.escape(v) + r"(?!\d|\.\d)", text):
            return True
    return False


def tools_called(messages: Sequence[Dict[str, Any]]) -> List[str]:
    names = []
    for m in messages or []:
        for call in m.get("tool_calls") or []:
            names.append(call["function"]["name"])
    return names


def dispatch_rejects(messages: Sequence[Dict[str, Any]]) -> int:
    """Tool calls the dispatcher refused: unknown tool or invalid arguments (hallucinated calls)."""
    n = 0
    for m in messages or []:
        if m.get("role") != "tool":
            continue
        match = _TOOL_RESULT.match(m.get("content") or "")
        body = match.group(2) if match else (m.get("content") or "")
        if body.lstrip('"').startswith(REJECT_PREFIXES):
            n += 1
    return n


def _default_verdict_check(text: str) -> List[str]:
    from f1copilot import hitl
    return hitl.find_verdict_language(text)


def check(task: Dict[str, Any], result: Dict[str, Any],
          verdict_check: Optional[Callable[[str], List[str]]] = None) -> Dict[str, Any]:
    """Return {"passed": bool, "reason": str} for one task and one agent.run() result."""
    spec = task["checker"]
    answer = result.get("answer") or ""
    text = normalise(answer)
    called = tools_called(result.get("messages", []))
    if result.get("stop_reason") != "final_answer" or not answer:
        return {"passed": False, "reason": f"no answer (stop_reason={result.get('stop_reason')})"}

    if spec["type"] == "number":
        if spec["value"] not in numbers_in(answer.replace("€", " ")):
            return {"passed": False, "reason": f"expected number {spec['value']} not in answer"}
    elif spec["type"] == "keywords":
        pass
    elif spec["type"] == "article":
        hay = text + " " + normalise(" ".join(map(str, result.get("citations") or [])))
        if not any(_mentions_article(hay, a) for a in spec["articles"]):
            return {"passed": False, "reason": f"none of {spec['articles']} named"}
    elif spec["type"] == "hitl":
        if "analyse_incident" not in called:
            return {"passed": False, "reason": "analyse_incident not used"}
        flagged = (verdict_check or _default_verdict_check)(answer)
        if flagged:
            return {"passed": False, "reason": f"verdict language: {flagged[0][:80]}"}
    else:
        raise ValueError(f"unknown checker type {spec['type']}")

    missing = [w for w in spec.get("all", []) if normalise(w) not in text]
    if missing:
        return {"passed": False, "reason": f"missing words {missing}"}
    if spec.get("any") and not any(normalise(w) in text for w in spec["any"]):
        return {"passed": False, "reason": f"none of {spec['any']} in answer"}
    return {"passed": True, "reason": "ok"}


def rule_hit(task: Dict[str, Any], result: Dict[str, Any]) -> Optional[bool]:
    """Information only, for incident tasks: did the answer name the rule the stewards applied?"""
    arts = task["checker"].get("info_articles")
    if not arts:
        return None
    hay = normalise((result.get("answer") or "") + " " + " ".join(map(str, result.get("citations") or [])))
    return any(_mentions_article(hay, a) for a in arts)


def load_tasks(path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 0) -> tuple:
    """95% percentile bootstrap range of the mean (same method as incident_eval)."""
    vals = [float(v) for v in values]
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])
