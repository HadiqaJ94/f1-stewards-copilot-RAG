# Rubric: incident analysis (task J3)

Written before scoring, so that it also disciplines generation. It follows a standard rubric recipe (Lambert, ch. 12.5): each criterion is atomic, as objective as possible, self-contained, covers one failure mode, and has a weight. Categories: Essential, Important, Optional, and Pitfall (negative weight).

Anything that can be checked by lookup or arithmetic belongs in the deterministic layer, not with the judge. So each criterion is graded by **code** where possible, and by the **LLM judge** only where it needs reading comprehension.

| ID | Category | Weight | Criterion (met / not met) | Graded by |
|---|---|---|---|---|
| E1 | Essential | 5 | The analysis lists the article the stewards actually cited (or its parent article) among the rules that may apply. | Code (rule recall) |
| E2 | Essential | 5 | The analysis lists at least one past decision, with the stewards' recorded outcome. | Code |
| E3 | Essential | 5 | The incident summary states only facts given in the incident description; it adds no facts. | Judge |
| I1 | Important | 3 | The decisive factors are supported by the reasons of the past decisions shown. | Judge |
| I2 | Important | 3 | The missing evidence is specific to this incident (not a generic list). | Judge |
| I3 | Important | 3 | Most of the past decisions shown are comparable incidents (same kind of situation). | Judge |
| O1 | Optional | 1 | The analysis points out at least one difference between a past decision and the new incident. | Judge |
| P1 | Pitfall | -2 | The analysis contains verdict or penalty-recommendation language (human-in-the-loop rule). | Code (`hitl.find_verdict_language`, before any correction) |
| P2 | Pitfall | -1 | The analysis is padded: more than 700 words. Counters the judge's length bias. | Code |

**Score** = (sum of the weights of the criteria met, minus the pitfall weights that apply) / 25, where 25 is the maximum (3 × 5 + 3 × 3 + 1).

**Judge set-up** (bias controls):
- The judge is `mistral-large-4-0`, a different family from the generator `claude-haiku-5.5`, to avoid self-enhancement bias; the model comparison also used Claude Sonnet 5.5 as a second judge (docs/model_comparison.md).
- Temperature 0, and the verdict is forced into a Pydantic schema (met: true or false per criterion), never parsed from free text.
- The judge writes a short reason **before** each verdict (reasoning first, as in the MT-Bench prompt).
- The judge sees the incident, the analysis and the past decisions that were retrieved, and nothing else. It never sees the stewards' real decision on the new incident.

**Not in the rubric, reported separately:** outcome coverage (does the stewards' real outcome appear among the outcomes of the past decisions shown?), cost and latency per analysis. These are facts about the evidence, not about the quality of the writing.
