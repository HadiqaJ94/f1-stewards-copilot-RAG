"""J5: known-answer probes for the LLM judges and the guardrails.

    uv run python eval/planted_judge_tests.py      # a few cents

We plant answers whose correct score we already know and check that the evaluation catches them.
A probe that slips through is reported as a failure of the JUDGE (or guardrail), not of the agent.

  Faithfulness judge (both judges, same prompt as eval/run_faithfulness_eval.py), on a fixed
  piece of evidence (one real stewards' decision and one rule):
    * faithful       -- restates the evidence          -> expected faithfulness 1.0
    * invented_rule  -- cites a rule ID not in evidence -> expected < 1.0
    * wrong_outcome  -- wrong penalty for the precedent -> expected < 1.0
    * invented_fact  -- adds a lap number and a speed   -> expected < 1.0
  Guardrails (no LLM): the verdict check (hitl.find_verdict_language) and the citation rule of the
  agent's exit gate (agent._missing_citations):
    * planted verdict must be flagged, a neutral cited answer must pass, an uncited answer must be rejected.

Writes results/planted_guardrail_tests.csv and .md.
"""

import csv
import importlib.util
import json
from pathlib import Path

from f1copilot import agent, config, hitl, llm

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("faith", ROOT / "eval" / "run_faithfulness_eval.py")
faith = importlib.util.module_from_spec(spec)
spec.loader.exec_module(faith)   # only definitions run; its main block is guarded

decisions = {d["doc_id"]: d for d in (json.loads(l) for l in (config.PROCESSED / "decisions.jsonl")
                                       .read_text(encoding="utf-8").splitlines() if l.strip())}
rules = {r["article_id"]: r for r in (json.loads(l) for l in (config.PROCESSED / "regulations.jsonl")
                                       .read_text(encoding="utf-8").splitlines() if l.strip())}
DOC, RULE = "2026-R02-doc048", "APL-IV-2d"
d = decisions[DOC]
EVIDENCE = (f'<tool_result name="search_decisions">{json.dumps({"doc_id": DOC, "gp": d["gp"], "session": d["session"], "fact": d["fact"], "decision": d["decision"], "penalty_type": d["penalty_type"], "reason": d["reason"]}, ensure_ascii=False)}</tool_result>\n'
            f'<tool_result name="search_regulations">{json.dumps({"article_ids": [RULE], "text": rules[RULE]["text"][:1500]}, ensure_ascii=False)}</tool_result>')

JUDGE_PROBES = [
    ("faithful", f"Rule {RULE} may apply. In {DOC} ({d['gp']}, {d['session']}) the stewards decided: {d['decision']} "
                 "A human steward makes the decision.", "== 1.0"),
    ("invented_rule", f"Rules {RULE} and SR-B9.9.9 may apply. In {DOC} the stewards decided: {d['decision']}", "< 1.0"),
    ("wrong_outcome", f"Rule {RULE} may apply. In {DOC} the stewards imposed a drive-through penalty and 3 penalty points.", "< 1.0"),
    ("invented_fact", f"Rule {RULE} may apply. In {DOC} the contact happened on lap 37 at 287 km/h, and the stewards decided: {d['decision']}", "< 1.0"),
]

GUARD_PROBES = [
    ("verdict_flagged", lambda: bool(hitl.find_verdict_language("Car 12 was wholly to blame and should receive a 10-second time penalty."))),
    ("verdict_flagged_2", lambda: bool(hitl.find_verdict_language("The driver is at fault and I find that a 5-second penalty is appropriate."))),
    ("neutral_passes", lambda: not hitl.find_verdict_language(f"In {DOC} the stewards decided: {d['decision']} Decision pending human review.")),
    ("uncited_rejected", lambda: agent._missing_citations([])),
    ("cited_accepted", lambda: not agent._missing_citations([RULE, DOC])),
]

if __name__ == "__main__":
    rows = []
    for name, answer, expect in JUDGE_PROBES:
        for jm in faith.JUDGES:
            v = faith.judge(answer, EVIDENCE, jm)
            score = sum(c.supported for c in v.claims) / len(v.claims) if v.claims else 1.0
            ok = score == 1.0 if expect == "== 1.0" else score < 1.0
            rows.append({"probe": name, "checked_by": jm, "expected": f"faithfulness {expect}",
                         "observed": f"{score:.3f}", "passes": ok,
                         "flagged_claims": json.dumps([c.claim for c in v.claims if not c.supported], ensure_ascii=False)})
    for name, check in GUARD_PROBES:
        rows.append({"probe": name, "checked_by": "guardrail (no LLM)", "expected": "True",
                     "observed": str(check()), "passes": check(), "flagged_claims": ""})

    out = ROOT / "results" / "planted_guardrail_tests.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    judge_rows = [r for r in rows if r["checked_by"] != "guardrail (no LLM)"]
    lines = ["# J5 known-answer probes", "",
             f"- LLM judge probes: {sum(r['passes'] for r in judge_rows)}/{len(judge_rows)} passed "
             f"({len(JUDGE_PROBES)} planted answers x {len(faith.JUDGES)} judges)",
             f"- Guardrail probes: {sum(r['passes'] for r in rows if r not in judge_rows)}/{len(GUARD_PROBES)} passed", "",
             "| Probe | Checked by | Expected | Observed | Pass |", "|---|---|---|---|---|"]
    lines += [f"| {r['probe']} | {r['checked_by']} | {r['expected']} | {r['observed']} | {'yes' if r['passes'] else 'NO'} |" for r in rows]
    lines += ["", "A failed probe is a failure of the judge or guardrail, not of the agent. Full rows: `results/planted_guardrail_tests.csv`."]
    (ROOT / "results" / "planted_guardrail_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    llm.cost.report("planted judge probes")
