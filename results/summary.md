# Run log summary

217 events, 2026-11-26T16:12 to 2026-11-26T16:56 UTC.

## Calls
| kind | name | model | n | ok | tokens in | tokens out | USD | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| chat | chat | anthropic/claude-haiku-5.5 | 71 | 100.0% | 431703 | 56686 | 0.0715 | 2.41 | 11.59 |
| embed | embed | mistralai/mistral-embed-2312 | 28 | 100.0% | 497 | 0 | 0.0000 | 0.31 | 0.66 |
| retrieval | search_hybrid | - | 21 | 100.0% | 0 | 0 | 0.0000 | 0.30 | 0.67 |
| retrieval | search_precedent_hybrid | - | 12 | 100.0% | 0 | 0 | 0.0000 | 0.32 | 0.68 |
| tool | analyse_incident | - | 5 | 100.0% | 0 | 0 | 0.0000 | 14.53 | 22.94 |
| tool | get_race_control | - | 14 | 64.3% | 0 | 0 | 0.0000 | 1.93 | 13.30 |
| tool | get_results | - | 5 | 100.0% | 0 | 0 | 0.0000 | 0.98 | 1.05 |
| tool | penalty_tally | - | 60 | 100.0% | 0 | 0 | 0.0000 | 0.00 | 0.06 |

## Cost by model
| model | USD |
|---|---|
| anthropic/claude-haiku-5.5 | 0.0715 |
| mistralai/mistral-embed-2312 | 0.0000 |

Total: USD 0.0716

## Cost per run (one question or task)
25 runs; mean USD 0.0029, p50 0.0017, p95 0.0082, max 0.0122.

## Human in the loop
- Verdict-language flags (answers sent back once): 1
- Incident analyses: 5; retried after a flag: 1; withheld: 0
  - 2026-11-26T16:49 agent-test-13: "In past decisions, stewards assessed which driver was wholly or predominantly to blame for a collision, based on the dri"

## Errors
| kind | name | n | first error |
|---|---|---|---|
| tool | get_race_control | 5 | NOT_FOUND: no meeting named 'Spain' in 2026. Known names: Pre-Season Testing, Pre-Season Testing, Au |
