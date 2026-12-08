# Generator model comparison (26 November 2026)

Which model should write the incident analyses? We compared three same-tier models on the
**30 dev incidents** (rounds 1-17), with both retrieval variants, and scored every analysis with
**two judges from different families** so that no model is graded only by its own family
(self-enhancement bias). The test rounds (18-21) were not touched.

Command (one run per model):

```bash
uv run python eval/run_incident_eval.py --model <model> --judges mistralai/mistral-large-4-0 anthropic/claude-sonnet-5.5
```

Results: `results/incident_dev_<model>.csv` (summary) and `_details.jsonl` (one row per incident).

## Results (precedent / hybrid variant)

| Model | Judge: Mistral Large | Judge: Claude Sonnet | Verdict-free (final) | Rule recall | USD / analysis | p50 latency |
|---|---|---|---|---|---|---|
| Mistral Small 4 (`mistral-small-2603`) | 0.75 / 0.78 | 0.66 / 0.63 | 1.00 / 1.00 | 0.70 / 0.67 | 0.0011 | 6.8 s |
| **Claude Haiku 5.5** | **0.83 / 0.83** | **0.79 / 0.79** | 0.90 / 0.90 | 0.70 / 0.73 | 0.0017 | 11.8 s |
| GPT-5 mini | 0.81 / 0.75 | 0.75 / 0.75 | 1.00 / 1.00 | 0.70 / 0.73 | 0.0086 | 44 s |

Scores are the rubric mean (`docs/rubric_incident_analysis.md`); 95 % bootstrap intervals are in the CSVs.

## Decision: Claude Haiku 5.5

- **Best quality under both judges**, including Mistral's own judge, so the ranking is not one family
  favouring itself. Under the Sonnet judge Haiku's interval (0.74-0.84) does not overlap Mistral
  Small's (0.59-0.74); the other gaps are within the noise.
- **Cheap enough**: about USD 0.0017 per analysis, about 5 cents for the whole test set.
- **Latency** (about 12 s per full analysis) is handled in the interface by **streaming** the answer,
  so text appears within about a second (`llm.chat_stream`), and by preparing the demo incidents in advance.
- GPT-5 mini is no better than Haiku, costs about 5 times more and is too slow for a live demo.
- Embeddings stay on Mistral Embed and the default judge stays Mistral Large, now a different
  family from the generator.

## Caveats

- 30 incidents is small: intervals are wide, so this is a trend, not a proof.
- Run-to-run noise is real: re-running GPT-5 mini on the same incidents moved its scores by up to
  0.23 and its verdict-free rate from 0.77 to 1.00. The verdict-free rate is therefore not used to
  rank models; the human-in-the-loop check catches verdict language whatever the model.
- Rule recall is the same for all three models (0.67-0.73): retrieval, not the generator, is the
  limit on finding the right rule.
- Earlier single-judge Mistral run, kept for reference: `results/incident_dev_mistral_1judge.csv`.
- Cost of the comparison: about USD 5.40 (generators and both judges).
