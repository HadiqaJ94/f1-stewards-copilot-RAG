"""J4: human hand-check of the two LLM judges on 20 incident analyses.

    uv run python eval/judge_handcheck.py          # build the sheet (keeps ratings already typed in)
                                                    # and report agreement

Source: the Claude Haiku analyses of the held-out incident run
(results/incident_test_claude-haiku-5.5_details.jsonl, precedent variant), the only Haiku file
that stores the full analysis text and both judges' verdicts. Rating them does not change the
system or the test scores: it only checks how far the judges can be trusted.

Each rater fills human_1 / human_2 with five letters, one per rubric criterion in the order
E3 I1 I2 I3 O1 (docs/rubric_incident_analysis.md): y = met, n = not met, e.g. "y y n y y".
This script never invents human ratings: until both columns are filled it reports only the
judge-judge agreement.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DETAILS = RESULTS / "incident_test_claude-haiku-5.5_details.jsonl"
SHEET = RESULTS / "judge_human_handcheck.csv"
REPORT = RESULTS / "judge_handcheck.md"
N = 20
CRITERIA = ("E3", "I1", "I2", "I3", "O1")
KEYS = {"E3": "E3_summary_adds_no_facts", "I1": "I1_factors_supported_by_precedents",
        "I2": "I2_missing_evidence_specific", "I3": "I3_precedents_comparable", "O1": "O1_notes_a_difference"}
JUDGES = {"mistral_large": "mistralai/mistral-large-4-0", "claude_sonnet": "anthropic/claude-sonnet-5.5"}


def judge_votes(row, model):
    v = (row.get("judge_reasons") or {}).get(model) or {}
    return [v.get(KEYS[c], {}).get("met") for c in CRITERIA]


def parse_human(text):
    marks = [t.lower() for t in str(text).replace(",", " ").split()]
    if len(marks) != len(CRITERIA) or any(m not in ("y", "n") for m in marks):
        return None
    return [m == "y" for m in marks]


def readable(analysis):
    """The analysis as a rater reads it: summary, rules, precedents, factors, missing evidence."""
    a = analysis or {}
    lines = [f"SUMMARY: {a.get('incident_summary', '')}"]
    for r in a.get("applicable_rules", []):
        lines.append(f"RULE {r.get('article_id')}: {r.get('why_relevant', '')}")
    for p in a.get("precedents", []):
        lines.append(f"PRECEDENT {p.get('doc_id')} ({p.get('stewards_outcome')}): {p.get('summary', '')} | similarity: {p.get('similarity', '')}")
    lines.append(f"OUTCOME RANGE: {a.get('outcome_range', '')}")
    lines += [f"FACTOR: {f}" for f in a.get("relevant_factors", [])]
    lines += [f"MISSING: {m}" for m in a.get("missing_evidence", [])]
    return "\n".join(str(l) for l in lines)


def agreement(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    return (sum(a == b for a, b in pairs) / len(pairs), len(pairs)) if pairs else (None, 0)


if __name__ == "__main__":
    kept = {}
    if SHEET.exists():
        with SHEET.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                kept[r["incident_id"]] = {k: r.get(k, "") for k in ("human_1", "human_2", "rater_note")}

    rows = [json.loads(l) for l in DETAILS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("variant") == "precedent" and r.get("analysis") and r.get("judge_reasons")][:N]

    out = []
    for r in rows:
        prev = kept.get(r["incident_id"], {})
        out.append({
            "incident_id": r["incident_id"],
            "incident": (r["analysis"].get("incident_summary") or "")[:300],
            "analysis": readable(r["analysis"]),
            "human_1": prev.get("human_1", ""), "human_2": prev.get("human_2", ""),
            "rater_note": prev.get("rater_note", ""),
            **{f"{name} (E3 I1 I2 I3 O1)": " ".join("y" if v else "n" if v is False else "?" for v in judge_votes(r, m))
               for name, m in JUDGES.items()},
        })
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(out)

    jj = agreement([(a, b) for r in rows for a, b in zip(judge_votes(r, JUDGES["mistral_large"]),
                                                         judge_votes(r, JUDGES["claude_sonnet"]))])
    h1 = {o["incident_id"]: parse_human(o["human_1"]) for o in out}
    h2 = {o["incident_id"]: parse_human(o["human_2"]) for o in out}
    rated = [r for r in rows if h1[r["incident_id"]] and h2[r["incident_id"]]]

    lines = ["# J4 judge hand-check", "",
             f"Sample: {len(rows)} Claude Haiku analyses (held-out run, precedent variant), 5 rubric criteria each.", "",
             f"- Judge-judge agreement (Mistral Large vs Claude Sonnet): {jj[0]:.3f} on {jj[1]} criterion decisions"]
    if rated:
        hh = agreement([(a, b) for r in rated for a, b in zip(h1[r["incident_id"]], h2[r["incident_id"]])])
        lines.append(f"- Human-human agreement: {hh[0]:.3f} on {hh[1]} decisions ({len(rated)} analyses rated by both)")
        for name, m in JUDGES.items():
            for hn, h in (("human 1", h1), ("human 2", h2)):
                ag = agreement([(a, b) for r in rated for a, b in zip(judge_votes(r, m), h[r["incident_id"]])])
                lines.append(f"- {name} vs {hn}: {ag[0]:.3f} on {ag[1]} decisions")
    else:
        lines += ["", "Human ratings: not filled yet. Two raters fill `human_1` and `human_2` in "
                  "`results/judge_human_handcheck.csv` (five y/n marks, order E3 I1 I2 I3 O1), then re-run this script."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
