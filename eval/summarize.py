"""Task I3: summarise the JSONL run logs (runs/*.jsonl, written by telemetry.py) into results/summary.md.

No API call. Reports, per call type: count, success rate, tokens, cost and p50/p95 latency;
cost per model and per run; and the human-in-the-loop counters (verdict-language flags,
analyses retried, analyses withheld).

    uv run python eval/summarize.py                        # every log in runs/
    uv run python eval/summarize.py --since 2026-11-26T15  # only events after a time (UTC, ISO prefix)
"""

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from f1copilot import config


def pct(values, q):
    vals = sorted(values)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else 0.0


def load(pattern, since=None):
    events = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    if not since or e.get("ts", "") >= since:
                        events.append(e)
    return events


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def summarise(events):
    lines = [f"# Run log summary\n\n{len(events)} events"
             + (f", {events[0]['ts'][:16]} to {events[-1]['ts'][:16]} UTC" if events else "") + ".\n"]

    calls = defaultdict(list)
    for e in events:
        if e.get("kind") in ("chat", "embed", "tool", "retrieval"):
            calls[(e["kind"], e["name"], e.get("model") or "-")].append(e)
    rows = []
    for (kind, name, model), es in sorted(calls.items()):
        lat = [e["latency_ms"] / 1000 for e in es if e.get("latency_ms") is not None]
        rows.append([kind, name, model, len(es), f"{sum(bool(e.get('ok')) for e in es) / len(es):.1%}",
                     sum(e.get("tokens_in") or 0 for e in es), sum(e.get("tokens_out") or 0 for e in es),
                     f"{sum(e.get('cost_usd') or 0 for e in es):.4f}",
                     f"{pct(lat, .5):.2f}", f"{pct(lat, .95):.2f}"])
    lines += ["## Calls", table(["kind", "name", "model", "n", "ok", "tokens in", "tokens out", "USD",
                                 "p50 s", "p95 s"], rows), ""]

    by_model = defaultdict(float)
    for e in events:
        if e.get("cost_usd"):
            by_model[e.get("model") or "-"] += e["cost_usd"]
    lines += ["## Cost by model", table(["model", "USD"], [[m, f"{u:.4f}"] for m, u in
                                                            sorted(by_model.items(), key=lambda x: -x[1])]),
              f"\nTotal: USD {sum(by_model.values()):.4f}\n"]

    per_run = defaultdict(float)
    for e in events:
        if e.get("run_id") and e["run_id"] != "adhoc":
            per_run[e["run_id"]] += e.get("cost_usd") or 0
    if per_run:
        costs = list(per_run.values())
        lines += ["## Cost per run (one question or task)",
                  f"{len(costs)} runs; mean USD {statistics.mean(costs):.4f}, p50 {pct(costs, .5):.4f}, "
                  f"p95 {pct(costs, .95):.4f}, max {max(costs):.4f}.\n"]

    flags = [e for e in events if e.get("kind") == "guardrail" and e.get("name") == "verdict_language"]
    analyses = [e for e in events if e.get("kind") == "tool" and e.get("name") == "analyse_incident"]
    retried = sum(bool(e.get("retried")) for e in analyses)
    withheld = sum(bool(e.get("withheld")) for e in analyses)
    lines += ["## Human in the loop",
              f"- Verdict-language flags (answers sent back once): {len(flags)}",
              f"- Incident analyses: {len(analyses)}; retried after a flag: {retried}; withheld: {withheld}"]
    for e in flags[:10]:
        lines.append(f"  - {e['ts'][:16]} {e.get('question_id') or ''}: \"{str((e.get('flagged') or [''])[0])[:120]}\"")
    lines.append("")

    errors = defaultdict(list)
    for e in events:
        if e.get("ok") is False and e.get("kind") != "guardrail":
            errors[(e["kind"], e["name"])].append(str(e.get("error"))[:100])
    lines += ["## Errors", table(["kind", "name", "n", "first error"],
                                 [[k, n, len(v), v[0]] for (k, n), v in sorted(errors.items())])
              if errors else "None.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(config.RUNS / "*.jsonl"), help="glob of run logs")
    ap.add_argument("--since", default=None, help="only events at or after this UTC time (ISO prefix)")
    args = ap.parse_args()
    text = summarise(load(args.runs, args.since))
    dest = config.RESULTS / "summary.md"
    dest.write_text(text, encoding="utf-8")
    print(text)
