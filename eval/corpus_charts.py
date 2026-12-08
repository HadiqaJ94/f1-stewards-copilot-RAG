"""Create a three-panel D12 corpus overview chart for the README."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

import json
from collections import Counter

with (DATA / "decisions.jsonl").open(encoding="utf-8") as f:
    decisions = [json.loads(line) for line in f if line.strip()]
with (DATA / "regulations.jsonl").open(encoding="utf-8") as f:
    regulations = [json.loads(line) for line in f if line.strip()]

round_counts = Counter(str(d["round"]) for d in decisions)
outcomes = Counter(d["penalty_type"] for d in decisions)
rulebooks = Counter(r["rulebook"] for r in regulations)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

rounds = sorted(round_counts, key=int)
axes[0].bar(rounds, [round_counts[r] for r in rounds], color="#257de0")
axes[0].set_title("Stewards' documents per round")
axes[0].set_xlabel("Round")
axes[0].set_ylabel("Documents")

items = outcomes.most_common(8)
axes[1].barh([k or "unknown" for k, _ in reversed(items)], [v for _, v in reversed(items)], color="#257de0")
axes[1].set_title("Top outcome types")
axes[1].set_xlabel("Documents")

items = rulebooks.most_common()
axes[2].bar([k or "unknown" for k, _ in items], [v for _, v in items], color="#257de0")
axes[2].set_title("Rulebooks")
axes[2].set_xlabel("Rulebook")
axes[2].set_ylabel("Articles/chunks")
axes[2].tick_params(axis="x", rotation=30)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)

fig.suptitle("Corpus overview: 513 stewards' decisions and 589 regulation records", x=0.01, ha="left")
fig.tight_layout()
path = OUT / "corpus_overview.png"
fig.savefig(path, dpi=200)
print(path)
