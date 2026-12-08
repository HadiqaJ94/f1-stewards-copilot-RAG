# Human-in-the-loop principle

**Rule.** The agent never decides on its own whether a driver or a team committed an infringement, and never decides a penalty. Its job is to prepare an evidence-based analysis that a human steward (or a team member, journalist or fan) uses to make that decision. The decision, and the responsibility for it, stay with the human.

This rule applies to every answer about an incident, including incidents from the held-out test set used in evaluation.

## What the agent may do

- Describe the incident in neutral terms, using only the facts it was given or found.
- Retrieve and quote the rules that may apply, with their article IDs.
- Retrieve comparable past decisions (precedents) and report what the stewards decided in each of them, with citations.
- Summarise the range of outcomes in those precedents ("in 4 comparable cases the stewards gave 2 ten-second penalties, 1 five-second penalty and 1 no further action").
- List the factors the precedents treated as relevant (who was ahead at the apex, whether the move was controlled, lasting advantage) and say which of them the available facts cover.
- List the evidence that is missing (onboard video, telemetry, team radio, driver statements).
- Answer factual questions about past decisions ("what did the stewards decide about car 12 in China?"). Reporting a decision the stewards already made is not making a decision.

## What the agent must not do

- State or imply that a driver is guilty or innocent ("car 44 caused the collision", "the driver is at fault").
- Recommend, predict or choose a penalty for an undecided incident ("the penalty should be 10 seconds", "most likely outcome: 10 seconds").
- Present itself as a steward or its output as a ruling.
- Fill gaps in the facts with assumptions about what happened.

## How the rule is enforced in the code

| Layer | Where | What it does |
|---|---|---|
| Output contract | `src/f1copilot/schemas.py`, `IncidentAnalysis` | The only structured output for incidents. It has fields for rules, precedents, outcome range, factors and missing evidence, and no field for a verdict. `decision_status` is fixed to `pending_human_review`. |
| Agent policy | `src/f1copilot/hitl.py`, `AGENT_POLICY` | Text added to the agent's system prompt stating the rule. |
| Output check | `src/f1copilot/hitl.py`, `find_verdict_language()` | Every final answer is scanned for verdict or recommendation language before it is shown. A flagged answer is sent back to the agent once with the reason; if it is flagged again, the answer is withheld and the user sees the analysis fields only. Every flag is logged. |
| Human decision record | `src/f1copilot/hitl.py`, `HumanDecision` and `record_human_decision()` | The human's decision is recorded separately, with their name, the decision, their reasoning and the analysis it was based on, in `runs/human_decisions.jsonl`. |
| Tests | `tests/test_hitl.py` | Verdict phrases are caught, neutral analysis phrases pass, and the contract has no verdict field. |

## How this changes the evaluation

The earlier plan scored "penalty prediction accuracy". That measured the agent making the decision, so it is replaced by measures of how useful the analysis is to the human:

| Metric | Definition | Target |
|---|---|---|
| Verdict-free rate | Share of incident answers with no verdict or recommendation language (checked automatically, 20 sampled by hand) | 100% |
| Rule recall | Share of held-out incidents where the analysis lists the article the stewards actually cited | reported with n and a 95% range |
| Outcome coverage | Share of held-out incidents where the stewards' actual outcome appears in the precedent outcome range shown to the human | reported with n and a 95% range |
| Precedent relevance | Share of listed precedents that a reviewer judges comparable (20 analyses checked by hand) | reported |

The stewards' real decision is only used after the analysis is produced, to score it. It is never shown to the agent.

## How it appears in the demo

The incident view shows the analysis with a clear label, "Prepared for human review: no decision made", and a separate decision panel where a person records their decision and reasoning. On held-out incidents, the stewards' actual decision is revealed only after that.
