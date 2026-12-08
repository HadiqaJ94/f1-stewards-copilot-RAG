"""D12: corpus statistics for the README."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

with (PROCESSED / "decisions.jsonl").open(encoding="utf-8") as f:
    decisions = [json.loads(line) for line in f if line.strip()]
with (PROCESSED / "regulations.jsonl").open(encoding="utf-8") as f:
    regulations = [json.loads(line) for line in f if line.strip()]

rounds = Counter(d["round"] for d in decisions)
outcomes = Counter(d["penalty_type"] for d in decisions)
rulebooks = Counter(r["rulebook"] for r in regulations)

out_csv = RESULTS / "corpus_stats.csv"
with out_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["category", "name", "count"])
    for r in sorted(rounds):
        w.writerow(["documents_per_round", r, rounds[r]])
    for k, v in outcomes.most_common():
        w.writerow(["outcome_type", k or "unknown", v])
    for k, v in rulebooks.most_common():
        w.writerow(["rulebook", k or "unknown", v])

md = RESULTS / "corpus_stats.md"
lines = ["# Corpus statistics", "", "## Documents per round", "", "| Round | Documents |", "|---|---:|"]
lines += [f"| {r} | {rounds[r]} |" for r in sorted(rounds)]
lines += ["", "## Outcome types", "", "| Outcome | Documents |", "|---|---:|"]
lines += [f"| {k or 'unknown'} | {v} |" for k, v in outcomes.most_common()]
lines += ["", "## Regulation rulebooks", "", "| Rulebook | Articles/chunks |", "|---|---:|"]
lines += [f"| {k or 'unknown'} | {v} |" for k, v in rulebooks.most_common()]
lines += ["", f"Totals: {len(decisions)} decisions and {len(regulations)} regulation records."]
md.write_text("\n".join(lines) + "\n", encoding="utf-8")

print(json.dumps({"decisions": len(decisions), "regulations": len(regulations), "rounds": dict(sorted(rounds.items())),
                  "outcomes": dict(outcomes), "rulebooks": dict(rulebooks)}, indent=2))
