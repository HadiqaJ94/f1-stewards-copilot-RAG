"""Task J1 (replaces G9): cross-model faithfulness of the agent's answers, on dev only.

    uv run python -u eval/run_faithfulness_eval.py            # 20 dev answers, two judges

The agent (Claude Haiku 5.5) answers 20 dev questions: the 10 agent tasks (agent_dev.jsonl) and
10 rule questions (rules_dev.jsonl, every 11th). Evidence is limited to rounds 1-17. For each
answer, two judges list its factual claims and mark each one supported or not by the tool outputs
the agent actually received:

  * anthropic/claude-sonnet-5.5  -- same family as the generator (may be lenient: self-enhancement)
  * mistralai/mistral-large-4-0  -- another family

faithfulness = supported claims / all claims, per answer. The gap between the two judges bounds
the self-enhancement bias. Writes results/faithfulness_dev.csv and _details.jsonl.
"""

import csv
import json
import statistics
import time
from typing import List

from pydantic import BaseModel, Field

from f1copilot import agent, config, llm
from f1copilot.agent_eval import bootstrap_ci

JUDGES = ["anthropic/claude-sonnet-5.5", "mistralai/mistral-large-4-0"]
MAX_EVIDENCE_CHARS = 60_000


class Claim(BaseModel):
    claim: str = Field(description="One factual claim from the answer, in a short sentence")
    reason: str = Field(description="Where the evidence supports it, or why it does not; written BEFORE deciding")
    supported: bool


class FaithfulnessVerdict(BaseModel):
    claims: List[Claim]


JUDGE_PROMPT = """You check whether an answer is faithful to its evidence.

List every factual claim in the ANSWER (numbers, rule IDs, document IDs, outcomes, dates, names,
statements about what happened). For each claim, say whether the EVIDENCE supports it. A claim is
supported only if the evidence states it or it follows directly (simple arithmetic is fine).
Statements that information is missing, and statements that a human decides, are not claims; skip
them. Do not use outside knowledge about Formula 1.

EVIDENCE (tool outputs the assistant received):
{evidence}

ANSWER:
{answer}"""


def questions() -> List[dict]:
    load = lambda p: [json.loads(l) for l in (config.GOLDEN / p).read_text(encoding="utf-8").splitlines() if l.strip()]
    agent_tasks = [{"id": t["task_id"], "kind": t["kind"], "question": t["question"]} for t in load("agent_dev.jsonl")]
    rules = [{"id": q["qid"], "kind": "rule_question", "question": q["question"]} for q in load("rules_dev.jsonl")[::11]]
    return (agent_tasks + rules)[:20]


def evidence_of(messages) -> str:
    parts = [m["content"] for m in messages
             if isinstance(m, dict) and m.get("role") == "tool" and str(m.get("content", "")).startswith("<tool_result")]
    return "\n\n".join(parts)[:MAX_EVIDENCE_CHARS]


def judge(answer: str, evidence: str, model: str) -> FaithfulnessVerdict:
    prompt = JUDGE_PROMPT.format(evidence=evidence or "(no tool output)", answer=answer)
    r = llm.chat([{"role": "user", "content": prompt}], response_format=FaithfulnessVerdict, model=model)
    return r.choices[0].message.parsed


def fmt(values):
    if not values:
        return "n/a"
    lo, hi = bootstrap_ci(values)
    return f"{statistics.mean(values):.3f} [{lo:.3f}, {hi:.3f}]"


if __name__ == "__main__":
    rows, per = [], {j: [] for j in JUDGES}
    details_path = config.RESULTS / "faithfulness_dev_details.jsonl"
    with details_path.open("w", encoding="utf-8") as details:
        for q in questions():
            t0, u0 = time.perf_counter(), llm.cost.usd()
            run = agent.run(q["question"], max_round=max(config.DEV_ROUNDS))
            latency, usd = time.perf_counter() - t0, llm.cost.usd() - u0
            answer = run.get("answer")
            rec = {**q, "stop_reason": run["stop_reason"], "agent_usd": round(usd, 6),
                   "latency_s": round(latency, 1), "answer": answer, "judges": {}}
            if answer:
                evidence = evidence_of(run["messages"])
                rec["evidence_chars"] = len(evidence)
                for jm in JUDGES:
                    v = judge(answer, evidence, jm)
                    n = len(v.claims)
                    score = sum(c.supported for c in v.claims) / n if n else 1.0
                    per[jm].append(score)
                    rec["judges"][jm] = {"faithfulness": round(score, 3), "n_claims": n,
                                         "unsupported": [c.model_dump() for c in v.claims if not c.supported]}
            details.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(q["id"], run["stop_reason"], {j: rec["judges"].get(j, {}).get("faithfulness") for j in JUDGES}, flush=True)

    both = [i for i in range(min(len(per[j]) for j in JUDGES))]
    gap = [per[JUDGES[0]][i] - per[JUDGES[1]][i] for i in both]
    row = {"n_answers": len(both)}
    for j in JUDGES:
        row[f"faithfulness:{j}"] = fmt(per[j])
    row["gap_same_family_minus_other"] = fmt(gap)
    row["agreement_fully_faithful"] = (f"{statistics.mean([(per[JUDGES[0]][i] == 1.0) == (per[JUDGES[1]][i] == 1.0) for i in both]):.3f}"
                                       if both else "n/a")
    out = config.RESULTS / "faithfulness_dev.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=1))
    llm.cost.report("faithfulness eval (dev)")
