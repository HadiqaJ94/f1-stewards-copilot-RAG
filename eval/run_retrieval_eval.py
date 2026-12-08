"""Task G8: score retrieval setups on the rule-retrieval golden set.

    uv run python -u eval/run_retrieval_eval.py            # dev set (tuning, run as often as needed)
    uv run python -u eval/run_retrieval_eval.py --split test   # held-out: only once the set is frozen

Writes results/retrieval_<split>.csv (one row per setup) and
results/retrieval_<split>_details.jsonl (one row per question and setup).
"""

import argparse
import csv
import json
import statistics
import time

from f1copilot import config, golden, llm, retrieve, telemetry
from f1copilot.metrics import mean, mrr, ndcg_at_k, precision_at_k, recall_at_k

SETUPS = [("A", "dense"), ("A", "hybrid"), ("B", "dense"), ("B", "hybrid"), ("B", "hybrid_rerank"),
          ("B", "precedent"), ("B", "precedent_hybrid")]
K = 5

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None, help="score only the first N questions")
    ap.add_argument("--only", nargs="*", default=None, help="setups to run, e.g. 'B precedent'")
    args = ap.parse_args()
    if args.split == "test" and not (config.GOLDEN / "FROZEN").exists():
        raise SystemExit("freeze the golden set first (data/golden/FROZEN), then run the test set once")

    questions = golden.load(args.split)[: args.limit]
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    details_path = config.RESULTS / f"retrieval_{args.split}_details.jsonl"
    rows = []
    with details_path.open("w", encoding="utf-8") as details:
        for variant, mode in SETUPS:
            if args.only and f"{variant} {mode}" not in args.only:
                continue
            retrieve._embed_query_cached.cache_clear()       # each setup pays for its own query embeddings
            usd_before = llm.cost.usd()
            per_q = {"recall": [], "precision": [], "mrr": [], "ndcg": [], "latency": []}
            for q in questions:
                telemetry.new_run(question_id=q.qid)
                t0 = time.perf_counter()
                # Leakage guard for precedent modes: never use the question's own decision, and never
                # use held-out (test-round) decisions as precedents, for dev or test questions.
                hits = retrieve.search(q.question, source="regulations", k=K, variant=variant, mode=mode,
                                       precedent_max_round=max(config.DEV_ROUNDS),
                                       precedent_exclude_doc=q.source_doc)
                latency = time.perf_counter() - t0
                ranked = [h.chunk.article_ids for h in hits]
                gold = set(q.gold_articles)
                scores = {"recall": recall_at_k(ranked, gold, K), "precision": precision_at_k(ranked, gold, K),
                          "mrr": mrr(ranked, gold), "ndcg": ndcg_at_k(ranked, gold, K), "latency": latency}
                for key, v in scores.items():
                    per_q[key].append(v)
                details.write(json.dumps({"qid": q.qid, "variant": variant, "mode": mode, "gold": q.gold_articles,
                                          "retrieved": ranked, **{k: round(v, 4) for k, v in scores.items()}}) + "\n")
            n = len(questions)
            row = {"setup": f"{variant} {mode}", "n": n,
                   "recall@5": round(mean(per_q["recall"]), 3), "precision@5": round(mean(per_q["precision"]), 3),
                   "mrr": round(mean(per_q["mrr"]), 3), "ndcg@5": round(mean(per_q["ndcg"]), 3),
                   "usd_per_question": round((llm.cost.usd() - usd_before) / n, 6),
                   "p50_latency_s": round(statistics.median(per_q["latency"]), 2),
                   "p95_latency_s": round(sorted(per_q["latency"])[int(0.95 * (n - 1))], 2)}
            rows.append(row)
            print(row, flush=True)
    out = config.RESULTS / f"retrieval_{args.split}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    llm.cost.report(f"retrieval eval ({args.split})")
