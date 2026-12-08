"""Task G11: score incident analyses on the rubric, with the human-in-the-loop measures.

    uv run python -u eval/run_incident_eval.py                  # dev set, both variants
    uv run python -u eval/run_incident_eval.py --split test     # held-out: only once frozen

Variants: "precedent" (analyse_incident with precedent + hybrid rule search, the default)
and "hybrid" (direct rulebook search only). Every incident is analysed with max_round=17
and its own decision excluded, so the agent never sees the answer it is graded on.

Writes results/incident_<split>.csv (one row per variant, each rate with n and a 95%
bootstrap range) and results/incident_<split>_details.jsonl (one row per incident).
"""

import argparse
import csv
import json
import statistics
import time

from f1copilot import analysis, config, incident_eval as ie, llm, telemetry

VARIANTS = {"precedent": "precedent_hybrid", "hybrid": "hybrid"}
RATES = ["E1_rule_recall", "E2_precedents_with_outcomes", "verdict_free_first_pass", "verdict_free_final",
         "outcome_coverage", "E3", "I1", "I2", "I3", "O1", "score"]


def fmt(values):
    lo, hi = ie.bootstrap_ci(values)
    return f"{statistics.mean(values):.3f} [{lo:.3f}, {hi:.3f}]"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--model", default=config.CHAT_MODEL, help="generator model (OpenRouter id)")
    ap.add_argument("--judges", nargs="*", default=[config.JUDGE_MODEL],
                    help="one or more judge models; use a different family from the generator")
    args = ap.parse_args()
    if args.split == "test" and not (config.GOLDEN / "FROZEN").exists():
        raise SystemExit("freeze the golden sets first (data/golden/FROZEN), then run the test set once")

    items = ie.load_golden(args.split)   # automatic incidents + the team-reviewed cases
    items = items[: args.limit]
    decisions = analysis._decisions()
    tag = "_" + args.model.split("/")[-1]   # one result file per generator model
    rows, details_path = [], config.RESULTS / f"incident_{args.split}{tag}_details.jsonl"
    with details_path.open("w", encoding="utf-8") as details:
        for variant in args.variants:
            per = {k: [] for k in RATES}
            gen_usd, judge_usd, latencies = [], [], []
            for it in items:
                telemetry.new_run(question_id=f"{it['incident_id']}:{variant}")
                u0, t0 = llm.cost.usd(), time.perf_counter()
                out = analysis.analyse_incident(it["incident"], session=it.get("session"),
                                                max_round=max(config.DEV_ROUNDS), exclude_doc=it["incident_id"],
                                                rule_mode=VARIANTS[variant], model=args.model)
                latencies.append(time.perf_counter() - t0)
                gen_usd.append(llm.cost.usd() - u0)
                if isinstance(out, str):          # NO_RESULTS
                    details.write(json.dumps({"incident_id": it["incident_id"], "variant": variant, "error": out}) + "\n")
                    continue
                prec_docs = [decisions[p["doc_id"]] for p in out["precedents"]]
                det = ie.deterministic_scores(it, out, [d["penalty_type"] for d in prec_docs])
                judged, by_judge = None, {}
                if not args.no_judge:
                    u1 = llm.cost.usd()
                    for jm in args.judges:
                        by_judge[jm] = ie.judge_rubric(it, out, prec_docs, model=jm)
                        per.setdefault(f"score_judge:{jm}", []).append(
                            float(ie.rubric_score(det, by_judge[jm])["score"]))
                    judged = by_judge[args.judges[0]]
                    judge_usd.append(llm.cost.usd() - u1)
                score = ie.rubric_score(det, judged)
                c = score["criteria"]
                vals = {"E1_rule_recall": det["E1_rule_recall"], "E2_precedents_with_outcomes": det["E2_precedents_with_outcomes"],
                        "verdict_free_first_pass": not det["P1_verdict_language_first_pass"],
                        "verdict_free_final": det["verdict_free_final"], "outcome_coverage": det["outcome_coverage"],
                        "score": score["score"]}
                for k in ("E3", "I1", "I2", "I3", "O1"):
                    if k in c:
                        vals[k] = c[k]
                for k, v in vals.items():
                    per[k].append(float(v))
                details.write(json.dumps({
                    "incident_id": it["incident_id"], "variant": variant, "model": args.model, "gold": it["gold_articles"],
                    "listed_rules": [r["article_id"] for r in out["applicable_rules"]],
                    "precedents": [(d["doc_id"], d["penalty_type"]) for d in prec_docs],
                    "stewards_outcome_type": it["stewards_outcome_type"], "words": det["words"],
                    "verdict_check": out["verdict_check"], "criteria": c, "score": score["score"],
                    "judge_reasons": {jm: v.model_dump() for jm, v in by_judge.items()} or None,
                    # the full analysis, so deterministic checks can be re-scored without regenerating
                    "analysis": out}, ensure_ascii=False) + "\n")
            n = len(per["score"])
            row = {"model": args.model, "variant": variant, "n": n}
            for k in RATES + sorted(k for k in per if k.startswith("score_judge:")):
                if per[k]:
                    row[k] = fmt(per[k])
            row["usd_per_analysis"] = round(statistics.mean(gen_usd), 6) if gen_usd else None
            row["usd_judge_per_analysis"] = round(statistics.mean(judge_usd), 6) if judge_usd else None
            row["p50_latency_s"] = round(statistics.median(latencies), 1) if latencies else None
            rows.append(row)
            print(json.dumps(row), flush=True)
    out_csv = config.RESULTS / f"incident_{args.split}{tag}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "variant", "n"), k)))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_csv}")
    llm.cost.report(f"incident eval ({args.split})")
