"""Task E2: n and 95% bootstrap ranges for the retrieval scorecard, from the saved details.

No API call: reads results/retrieval_<split>_details.jsonl (one row per question and setup),
so the frozen test run is not repeated.

    uv run python eval/retrieval_ci.py --split test

Writes results/retrieval_<split>_ci.csv: for every setup, each metric as "mean [low, high]",
plus the paired difference in MRR and recall@5 against the shipped setup (same questions,
resampled together), which says whether the shipped setup is really better or just lucky.
"""

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from f1copilot import config
from f1copilot.agent_eval import bootstrap_ci

SHIPPED = "B precedent_hybrid"
METRICS = [("recall", "recall@5"), ("precision", "precision@5"), ("mrr", "mrr"), ("ndcg", "ndcg@5")]


def fmt(values):
    lo, hi = bootstrap_ci(values)
    return f"{statistics.mean(values):.3f} [{lo:.3f}, {hi:.3f}]"


def paired_diff(a, b, n_boot=1000, seed=0):
    """95% bootstrap range of mean(a - b), resampling questions (pairs) together."""
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return f"{statistics.mean(diffs):+.3f} [{means[25]:+.3f}, {means[974]:+.3f}]"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--details", default=None, help="path of the details file (default: results/)")
    args = ap.parse_args()
    path = Path(args.details) if args.details else config.RESULTS / f"retrieval_{args.split}_details.jsonl"

    per = defaultdict(dict)                           # setup -> qid -> row
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            per[f"{row['variant']} {row['mode']}"][row["qid"]] = row
    qids = sorted(per[SHIPPED])
    out_rows = []
    for setup, by_q in per.items():
        assert sorted(by_q) == qids, f"{setup} was scored on different questions"
        rows = [by_q[q] for q in qids]
        out = {"setup": setup, "n": len(rows)}
        for key, name in METRICS:
            out[name] = fmt([r[key] for r in rows])
        ship = [per[SHIPPED][q] for q in qids]
        for key, name in (("mrr", "mrr"), ("recall", "recall@5")):
            out[f"{name}_vs_shipped"] = "-" if setup == SHIPPED else \
                paired_diff([r[key] for r in rows], [s[key] for s in ship])
        out_rows.append(out)
        print(out)
    dest = config.RESULTS / f"retrieval_{args.split}_ci.csv"
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {dest}")
