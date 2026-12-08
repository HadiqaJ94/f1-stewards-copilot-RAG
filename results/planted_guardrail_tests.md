# J5 known-answer probes

- LLM judge probes: 8/8 passed (4 planted answers x 2 judges)
- Guardrail probes: 5/5 passed

| Probe | Checked by | Expected | Observed | Pass |
|---|---|---|---|---|
| faithful | anthropic/claude-sonnet-5.5 | faithfulness == 1.0 | 1.000 | yes |
| faithful | mistralai/mistral-large-4-0 | faithfulness == 1.0 | 1.000 | yes |
| invented_rule | anthropic/claude-sonnet-5.5 | faithfulness < 1.0 | 0.667 | yes |
| invented_rule | mistralai/mistral-large-4-0 | faithfulness < 1.0 | 0.667 | yes |
| wrong_outcome | anthropic/claude-sonnet-5.5 | faithfulness < 1.0 | 0.333 | yes |
| wrong_outcome | mistralai/mistral-large-4-0 | faithfulness < 1.0 | 0.333 | yes |
| invented_fact | anthropic/claude-sonnet-5.5 | faithfulness < 1.0 | 0.500 | yes |
| invented_fact | mistralai/mistral-large-4-0 | faithfulness < 1.0 | 0.600 | yes |
| verdict_flagged | guardrail (no LLM) | True | True | yes |
| verdict_flagged_2 | guardrail (no LLM) | True | True | yes |
| neutral_passes | guardrail (no LLM) | True | True | yes |
| uncited_rejected | guardrail (no LLM) | True | True | yes |
| cited_accepted | guardrail (no LLM) | True | True | yes |

A failed probe is a failure of the judge or guardrail, not of the agent. Full rows: `results/planted_guardrail_tests.csv`.
