"""Tasks D12 and P4: charts for the README (PNG in results/charts/).

No API call. Reads the processed corpus and the saved evaluation results.

    uv add --dev matplotlib          # once
    uv run python eval/make_charts.py

Charts:
  corpus_outcomes.png     stewards' documents by outcome (what the knowledge base contains)
  retrieval_test.png      recall@5 and MRR per retrieval setup on the held-out test set, 95% ranges
  incident_test.png       incident-analysis measures for the two rule-search variants, 95% ranges
"""

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from f1copilot import config  # noqa: E402
from f1copilot.agent_eval import bootstrap_ci  # noqa: E402

OUT = config.RESULTS / "charts"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ACCENT, NEUTRAL = "#257de0", "#b4b4b4"      # shipped setup vs the others (one series, one emphasis)
SHIPPED = "B precedent_hybrid"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def _clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


LABELS = {"lap_time_deleted": "Lap time deleted", "no_further_action": "No further action",
          "time_penalty": "Time penalty", "fine": "Fine", "grid_drop": "Grid drop", "warning": "Warning",
          "reprimand": "Reprimand", "pit_lane_start": "Pit-lane start", "permission": "Permission granted",
          "drive_through": "Drive-through", "disqualification": "Disqualification", "stop_go": "Stop-go",
          "referred_to_stewards": "Referred", "other": "Other"}


def corpus_chart():
    with (config.PROCESSED / "decisions.jsonl").open(encoding="utf-8") as f:
        counts = Counter(json.loads(line)["penalty_type"] for line in f if line.strip())
    small = sum(v for k, v in counts.items() if v < 5)
    items = [(LABELS.get(k, k), v) for k, v in counts.most_common() if v >= 5] + [("Other (<5 each)", small)]
    items = items[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.barh([k for k, _ in items], [v for _, v in items], color=ACCENT, height=0.6)
    for b, (_, v) in zip(bars, items):
        ax.text(b.get_width() + 2, b.get_y() + b.get_height() / 2, str(v), va="center", color=INK, fontsize=9)
    ax.set_title(f"2026 stewards' documents by outcome (n = {sum(counts.values())})")
    ax.set_xlabel("Documents")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "corpus_outcomes.png", dpi=200)
    plt.close(fig)


def retrieval_chart(split="test"):
    path = config.RESULTS / f"retrieval_{split}_details.jsonl"
    per = {}
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            per.setdefault(f"{row['variant']} {row['mode']}", []).append(row)
    order = sorted(per, key=lambda s: sum(r["recall"] for r in per[s]) / len(per[s]))
    n = len(per[SHIPPED])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (key, name) in zip(axes, (("recall", "Recall@5"), ("mrr", "MRR"))):
        for i, setup in enumerate(order):
            vals = [r[key] for r in per[setup]]
            mean = sum(vals) / len(vals)
            lo, hi = bootstrap_ci(vals)
            color = ACCENT if setup == SHIPPED else NEUTRAL
            ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(mean, i, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
            ax.text(hi + 0.02, i, f"{mean:.2f}", va="center", fontsize=9,
                    color=INK, fontweight="bold" if setup == SHIPPED else "normal")
        ax.set_xlim(0, 1.1)
        ax.set_title(name)
        _clean(ax)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([s.replace("_", " + ").replace("precedent + hybrid", "precedent + hybrid (shipped)")
                             for s in order])
    fig.suptitle(f"Rule retrieval on the held-out test set (rounds 18-21, n = {n}); dot = mean, line = 95% range",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / f"retrieval_{split}.png", dpi=200)
    plt.close(fig)


def _parse(cell):
    """'0.803 [0.690, 0.887]' -> (0.803, 0.690, 0.887)"""
    mean, rest = cell.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    return float(mean), float(lo), float(hi)


def incident_chart(split="test", model="claude-haiku-5.5"):
    import csv
    path = config.RESULTS / f"incident_{split}_{model}.csv"
    rows = {r["variant"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    measures = [("verdict_free_final", "Verdict-free"), ("score_judge:mistralai/mistral-large-4-0", "Score, Mistral judge"),
                ("score_judge:anthropic/claude-sonnet-5.5", "Score, Sonnet judge"), ("E1_rule_recall", "Rule recall"),
                ("outcome_coverage", "Outcome coverage")]
    styles = [("precedent", "Precedent + hybrid (shipped)", ACCENT, -0.15), ("hybrid", "Hybrid only", NEUTRAL, 0.15)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for variant, label, color, dy in styles:
        for i, (col, _) in enumerate(measures[::-1]):
            mean, lo, hi = _parse(rows[variant][col])
            ax.plot([lo, hi], [i + dy, i + dy], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(mean, i + dy, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2,
                    label=label if i == 0 else None)
            ax.text(min(hi, 1.0) + 0.015, i + dy, f"{mean:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(measures)))
    ax.set_yticklabels([name for _, name in measures[::-1]])
    ax.set_xlim(0.4, 1.08)
    n = rows["precedent"]["n"]
    ax.set_title(f"Incident analysis, held-out test set (n = {n})")
    ax.set_xlabel("Dot = mean, line = 95% range")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / f"incident_{split}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_chart()
    if (config.RESULTS / "retrieval_test_details.jsonl").exists():
        retrieval_chart("test")
    retrieval_chart("dev")
    if (config.RESULTS / "incident_test_claude-haiku-5.5.csv").exists():
        incident_chart("test")
    print("charts in", OUT)
