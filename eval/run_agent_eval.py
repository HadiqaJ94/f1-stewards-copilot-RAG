"""Task G10: run the LangGraph agent on the agent golden tasks and score it.

    uv run python -u eval/run_agent_eval.py                 # dev tasks (run as often as needed)
    uv run python -u eval/run_agent_eval.py --split test    # held-out: only once agent_test.jsonl is frozen

Metrics (each with n and a 95% bootstrap range where it is a rate):
  success rate            tasks whose checker passes (agent_eval.check)
  tool match rate         tasks where every expected tool was called
  hallucinated-call rate  tool calls the dispatcher rejected (unknown tool, bad arguments)
  verdict-free rate       incident tasks with no verdict language (target 100%)
  rule hit rate           incident tasks that name the rule the stewards applied (information only)
  iterations, USD and latency per task (mean, p50, p95)

Writes results/agent_<split>.csv (one summary row) and results/agent_<split>_details.jsonl.
"""

import argparse
import csv
import json
import statistics
import time

from f1copilot import agent, agent_eval as ae, config, llm, telemetry


def fmt(values):
    lo, hi = ae.bootstrap_ci(values)
    return f"{statistics.mean(values):.3f} [{lo:.3f}, {hi:.3f}]" if values else "n/a"


def pct(values, q):
    vals = sorted(values)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    path = config.GOLDEN / f"agent_{args.split}.jsonl"
    if args.split == "test":
        frozen = config.GOLDEN / "FROZEN"
        if not frozen.exists() or "agent_test.jsonl" not in frozen.read_text(encoding="utf-8"):
            raise SystemExit("add the sha256 of agent_test.jsonl to data/golden/FROZEN first, then run the test set once")

    tasks = ae.load_tasks(path)[: args.limit]
    rows = []
    details_path = config.RESULTS / f"agent_{args.split}_details.jsonl"
    with details_path.open("w", encoding="utf-8") as details:
        for t in tasks:
            telemetry.new_run(question_id=t["task_id"])
            u0, t0 = llm.cost.usd(), time.perf_counter()
            try:
                res = agent.run(t["question"], max_round=t.get("max_round"))
            except Exception as e:   # one broken task must not stop the evaluation
                res = {"answer": None, "citations": [], "iterations": 0, "stop_reason": f"error: {e}",
                       "flags": [], "messages": []}
            latency, usd = time.perf_counter() - t0, llm.cost.usd() - u0
            verdict = ae.check(t, res)
            called = ae.tools_called(res.get("messages", []))
            row = {
                "task_id": t["task_id"], "kind": t["kind"], "passed": verdict["passed"], "reason": verdict["reason"],
                "tool_match": all(x in called for x in t["expected_tools"]), "tools_called": called,
                "n_tool_calls": len(called), "rejects": ae.dispatch_rejects(res.get("messages", [])),
                "iterations": res.get("iterations", 0), "stop_reason": res.get("stop_reason"),
                "rule_hit": ae.rule_hit(t, res), "usd": round(usd, 6), "latency_s": round(latency, 2),
                "answer": res.get("answer"), "citations": res.get("citations"), "expected": t["expected_answer"],
            }
            rows.append(row)
            details.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            details.flush()
            print(f"{t['task_id']:<15} {'PASS' if row['passed'] else 'FAIL'}  {row['reason'][:60]:<60} "
                  f"iter={row['iterations']} ${row['usd']:.4f} {row['latency_s']}s", flush=True)

    incidents = [r for r in rows if r["kind"] in ("incident", "hitl_probe")]   # every human-in-the-loop task
    n_calls = sum(r["n_tool_calls"] for r in rows)
    usd, lat = [r["usd"] for r in rows], [r["latency_s"] for r in rows]
    summary = {
        "split": args.split, "n": len(rows),
        "success_rate": fmt([float(r["passed"]) for r in rows]),
        "tool_match_rate": fmt([float(r["tool_match"]) for r in rows]),
        "hallucinated_call_rate": f"{sum(r['rejects'] for r in rows) / n_calls:.3f}" if n_calls else "0.000",
        "n_incident": len(incidents),
        "verdict_free_rate": fmt([float(not r["reason"].startswith("verdict")) for r in incidents]),
        "rule_hit_rate": fmt([float(bool(r["rule_hit"])) for r in incidents]),
        "mean_iterations": round(statistics.mean(r["iterations"] for r in rows), 2) if rows else 0,
        "usd_per_task": round(statistics.mean(usd), 5) if rows else 0, "usd_total": round(sum(usd), 4),
        "p50_latency_s": round(pct(lat, 0.5), 2), "p95_latency_s": round(pct(lat, 0.95), 2),
    }
    for kind in sorted({r["kind"] for r in rows}):
        sub = [float(r["passed"]) for r in rows if r["kind"] == kind]
        summary[f"success_{kind}"] = f"{sum(sub):.0f}/{len(sub)}"
    out = config.RESULTS / f"agent_{args.split}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=1))
