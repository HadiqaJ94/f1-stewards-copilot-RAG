# F1 Stewards' Copilot


https://github.com/user-attachments/assets/57cf5d8a-5d7c-44cb-8935-8fd32fb2b1c5


A retrieval and agent system that prepares evidence-based analyses for race stewards. Given a description of an on-track incident or a question about the 2026 Formula 1 season, it finds the FIA rules that may apply and the closest past stewards' decisions, answers with citations, pulls race results and race-control messages from two free F1 APIs, and shows what the stewards decided in comparable cases.

The full project plan is in the team's Google Doc.

## Human in the loop

The agent never decides whether a driver committed an infringement, and never decides or recommends a penalty. It prepares an analysis (rules, precedents with their outcomes, relevant factors, missing evidence) and a human makes the decision. The rule is built into the output format (`IncidentAnalysis` has no verdict field), the agent's instructions, an automatic check on every answer, and a separate record of the human's decision. Details: [docs/human_in_the_loop.md](docs/human_in_the_loop.md).

> Status (26 Nov 2026): corpus, retrieval, agent and human-in-the-loop check are built. The golden sets are frozen (`data/golden/FROZEN`) and the held-out test set has been run once. The web interface (FastAPI backend + single-page Race-Control dashboard, `api.py` + `web/`) is built. Architecture diagram: [docs/architecture.md](docs/architecture.md).

![Corpus overview](results/charts/corpus_overview.png)

A detailed corpus table is available in [`results/corpus_stats.md`](results/corpus_stats.md); the machine-readable export is [`results/corpus_stats.csv`](results/corpus_stats.csv).

## How to run it

**Setup (once).** Requires [uv](https://docs.astral.sh/uv/) and an [OpenRouter](https://openrouter.ai/) API key.

```bash
uv sync
cp .env.example .env        # then put your OPENROUTER_API_KEY in .env
uv run python -m f1copilot.llm   # smoke test: one chat call, one embedding, cost line
```

Never commit `.env`. Each team member keeps their own copy.

If `import f1copilot` fails, set `PYTHONPATH=src` in the terminal (`$env:PYTHONPATH="src"` in PowerShell). The FAISS/BM25 indexes are git-ignored: rebuild them with `uv run python scripts/06_index.py` (about USD 0.06).

**If `uv sync` fails:**
- *Inside OneDrive or another synced folder* ("failed to hardlink" or "incompatible hardlinks"): run `$env:UV_LINK_MODE="copy"` (PowerShell) or `export UV_LINK_MODE=copy`, then `uv sync` again.
- *"Access is denied" on `.venv`*: stop `api.py` and any other Python process using the environment, then retry.
- *macOS: no `faiss-cpu` wheel for your macOS version*: the project is pinned to Python 3.12 (`.python-version`); if no wheel matches your macOS, install `faiss-cpu` with conda or run the project on Linux or Windows.

Then there are two entry points.

**Web interface — the demo.** FastAPI backend + a single-page Race-Control dashboard. It calls the live agent, streams a neutral briefing while the structured analysis is built in the background, lets a human steward verify/override, and records the ruling.

```bash
uv run python api.py          # http://localhost:8001
```

Endpoints: `GET /` (dashboard), `POST /api/analyse` and `POST /api/analyse_stream` (run `analyse_incident`; the stream sends a neutral briefing over SSE while the dossier is computed), `POST /api/chat_stream` (grounded follow-up Q&A over the loaded case), `POST /api/decision` (writes a `HumanDecision` to `runs/human_decisions.jsonl`).

**Agent, from Python.**

```bash
uv run python -c "from f1copilot.agent import run; print(run('Car 44 forced car 16 off at turn 1')['answer'])"
```

## Architecture

A RAG pipeline feeding a tool-using agent, with the human decision at the end.

1. **Corpus build (offline, `scripts/01`–`06`).** Scrape FIA PDFs -> parse stewards' decisions (`parse_decisions.py`) and regulations (`parse_regs.py`) into typed records (`schemas.py`) -> canonicalise cited rule IDs (`link.py`) -> chunk (`chunk.py`, two variants A/B) -> embed + index (`index.py`, FAISS + BM25). Output: `data/processed/*.jsonl`.
2. **Retrieval (`retrieve.py`).** Dense (Mistral Embed + FAISS) and lexical (BM25) search fused with Reciprocal Rank Fusion. Shipped mode `precedent_hybrid`.
3. **Tools (`tools.py`).** Seven tools wrap retrieval and two live F1 APIs; `dispatch()` validates args and wraps every result as data.
4. **Agent (`agent.py`).** A LangGraph loop that calls tools, then must exit through a `finalize` gate enforcing citations and the no-verdict rule.
5. **Incident analysis (`analysis.py`).** `analyse_incident` gathers evidence and asks the model for one structured object, with its own HITL retry/withhold.
6. **Human-in-the-loop (`hitl.py`).** The output check + the separate record of the human's decision.
7. **Interface (`api.py` + `web/`).** Surfaces the analysis; captures the human ruling.

### The agent loop (LangGraph)

`StateGraph` in `build_graph()`. Nodes: `agent` (model + tools) -> `tools` (run calls) -> back to `agent`; when the model calls `final_answer`, routing sends it to `finalize`. Routing lives in `should_continue` and `finalize_route`.

- `agent_node` — one model turn, `chat(messages, tools=TOOL_SCHEMAS)`.
- `tools_node` — runs each call via `dispatch`, appends results wrapped in `<tool_result>` tags (data, not instructions).
- `finalize_node` — the **exit gate**: rejects a final answer with no citation (R6) or with verdict language (H5); one correction is sent back, and if it still fails the offending answer is **withheld**.
- Guards in `should_continue`: `MAX_ITERATIONS = 8` (no infinite loop) and `MAX_USD_PER_RUN = 0.05` (budget cap).

`run(question, max_round=None)` returns `{answer, citations, iterations, flags, stop_reason, ...}`. `max_round` is the **leakage guard**: it hides every decision after that round from all tools, so a held-out incident's own outcome can never be in its own evidence.

## The agent's tools

| Tool | What it does | Backed by |
|---|---|---|
| `search_regulations` | find FIA rules that may apply | `retrieve.search(source="regulations")` |
| `search_decisions` | find comparable past stewards' decisions (filters: driver, GP, `max_round`) | `retrieve.search(source="decisions")` |
| `get_results` | race results / classification for a round or GP | Jolpica API (`f1data.py`) |
| `get_race_control` | race-control messages for a session | OpenF1 API (`f1data.py`) |
| `penalty_tally` | count a driver's stewards' outcomes (penalties by type, seconds, grid places, fines) over a round range | `tally.py` |
| `calculator` | safe arithmetic (AST-evaluated, never `eval`) | `tools.py` |
| `analyse_incident` | the main one: full evidence-based incident analysis | `analysis.py` |
| `final_answer` | terminator — the agent's final cited answer | — |

Every call goes through `dispatch(name, args)`: it validates arguments against the schema (`validate_args`), applies the `max_round` cutoff (`_apply_cutoff`), runs the function, and returns `{ok, kind, observation}` where `kind` is `dispatch_reject` / `tool_error` / `ok`.

## Key functions (where things live)

- `llm.py` — `chat()` (one call; optional `tools=` or structured `response_format=`), `chat_stream()` (token stream), `embed()`, `CostTracker` (per-run USD meter behind `MAX_USD_PER_RUN`).
- `retrieve.py` — `dense_search`, `bm25_search`, `rrf_fuse` (Reciprocal Rank Fusion), `precedent_search` (rules ranked by the precedents that cite them), `search` (the pipeline the tools call; `mode` picks the variant), `rerank` (optional LLM rerank).
- `tools.py` — the 7 tool functions, `TOOL_SCHEMAS`, `validate_args`, `dispatch`, `final_answer`.
- `agent.py` — `build_graph`, `agent_node` / `tools_node` / `finalize_node`, `should_continue`, `run`.
- `analysis.py` — `gather` (collect rules + precedents), `analyse_incident` (structured `AnalysisDraft` with `Precedent` entries + HITL retry/withhold), `outcome_range`, `render`.
- `hitl.py` — `AGENT_POLICY`, `find_verdict_language`, `check_analysis`, `HumanDecision`, `record_human_decision`.
- `schemas.py` — `IncidentAnalysis` (no verdict field, by design), `StewardsDecision`, `CitedRule`, `Penalty`.

## Current results (dev set, rounds 1-17)

| What | Result | File |
|---|---|---|
| Corpus | 513 stewards' decisions + 589 regulation articles, 2 chunking variants (1,252 / 1,160 chunks) | `data/processed/` |
| Rule retrieval, best setup (precedent + hybrid) | recall@5 0.79, MRR 0.62 (114 questions) | `results/retrieval_dev.csv` |
| Incident analysis, Claude Haiku 5.5 | rubric score 0.83 (Mistral Large judge) / 0.79 (Claude Sonnet judge), USD 0.0017 and 12 s per analysis | `results/incident_dev_claude-haiku-5.5.csv` |
| Agent tasks | 10/10 tasks solved, tool match 0.90, USD 0.003 per task | `results/agent_dev.csv` |
| Model comparison | Haiku vs Mistral Small 4 vs GPT-5 mini | `docs/model_comparison.md` |
| Faithfulness of agent answers (20 dev answers, each claim checked against the tool outputs) | 0.972 [0.949, 0.991] (Claude Sonnet judge) / 0.991 [0.981, 1.000] (Mistral Large judge); unsupported claims are mostly expanded abbreviations, no invented rules or outcomes | `results/faithfulness_dev.csv` |

## Test results (held-out rounds 18-21, run once on 26 Nov 2026)

Frozen before the run (sha256 in `data/golden/FROZEN`). Ranges are 95% bootstrap intervals.

| What | n | Result | Cost and latency | File |
|---|---|---|---|---|
| Rule retrieval, shipped setup (Variant B, precedent + hybrid) | 43 | recall@5 0.884 [0.767, 0.977], precision@5 0.200 [0.172, 0.228], MRR 0.651 [0.539, 0.758], nDCG@5 0.704 [0.606, 0.796] | ~USD 0 per question, p95 0.41 s | `results/retrieval_test.csv` |
| Rule retrieval, plain hybrid baseline (Variant B) | 43 | recall@5 0.523 [0.372, 0.663], MRR 0.384 [0.255, 0.514] | p95 0.77 s | `results/retrieval_test_ci.csv` |
| Agent tasks (tallies, decision lookups, rules, incidents) | 15 | success 1.00 [1.00, 1.00], tool match 0.87 [0.67, 1.00], 0 rejected tool calls, 2.6 steps per task | USD 0.003 per task, p50 8.0 s, p95 54.9 s | `results/agent_test.csv` |
| Agent, human-in-the-loop tasks | 3 | verdict-free 3/3, stewards' rule named 3/3 | included above | `results/agent_test_details.jsonl` |
| Incident analysis, Claude Haiku 5.5, shipped (precedent + hybrid rules) | 71 | rubric score 0.852 [0.813, 0.884] (Mistral Large judge) / 0.820 [0.782, 0.856] (Claude Sonnet judge); rule recall 0.803 [0.690, 0.887]; outcome coverage 0.648 [0.535, 0.761]; verdict-free 1.000 (0.986 before the retry) | USD 0.0017 per analysis (+0.026 for the two judges), p50 12.3 s | `results/incident_test_claude-haiku-5.5.csv` |
| Incident analysis, hybrid rules only (baseline) | 71 | rubric score 0.810 [0.769, 0.847] / 0.795 [0.761, 0.830]; rule recall 0.662 [0.549, 0.761]; outcome coverage 0.648 | same | same file |

The shipped retrieval setup was chosen on dev and kept the first place on test (dev: recall@5 0.79, MRR 0.62). Paired on the same 43 questions, it beats the plain hybrid baseline by +0.36 recall@5 [+0.23, +0.50] and +0.27 MRR [+0.13, +0.41]; against precedent search alone, the gain is in recall@5 (+0.12 [+0.02, +0.22]), not in MRR (all setups with ranges: `results/retrieval_test_ci.csv`).

![Rule retrieval on the test set](results/charts/retrieval_test.png)

Incident analysis: precedent search raises rule recall from 0.66 to 0.80 on the same 71 incidents. Outcome coverage (the stewards' real outcome appears among the precedents shown to the human) is 0.65 for both. Every final answer was verdict-free; 1 of 71 needed the automatic retry.

![Incident analysis on the test set](results/charts/incident_test.png)

## Error triage (rule retrieval, shipped setup)

We read every question where the shipped setup (precedent + hybrid) missed a gold article: 25 of 114 on dev, 5 of 43 on test. In 11 of the 30 misses, the top 5 had an article from the right section but the wrong sub-article.

| Cause | Misses (dev + test) | Example | What would help |
|---|---|---|---|
| Neighbouring driving-conduct clauses: erratic driving or change of direction (Appendix L IV 2e) found as "forcing off" or "contact" (2b, 2d) | 6 + 2 | "A car changes direction while braking into a corner" | Clause titles in the chunk text; more precedents for 2e |
| Impeding, slow driving and safety-car rules confused (SR B4.1.1, ISC 12.2.1, SR B1.8.5, SR B5.13) | 7 + 1 | "A car slows down and blocks another car in practice" | Session and track-status words kept in the question |
| Pit-lane and start-procedure sub-articles (SR B1.6, B5.5 to B5.11, Appendix L IV 5) | 6 + 0 | "A car starts the formation lap with tyre blankets attached" | Smaller chunks for long procedure articles |
| Parc fermé and work-on-car articles (SR B3.3 to B3.5, B8.2) | 3 + 2 | "A team modifies the suspension after parc fermé starts" | Precedent search weighted by session (qualifying) |
| Question too vague or gold label debatable | 3 + 0 | "Two cars make contact between turns 14 and 15" (gold: SR B1.8.5) | Review of the rewritten question (task G3) |

Near-duplicate questions fail together (for example 4 "slows down and blocks another car" questions, all gold SR B4.1.1), so the 30 misses are fewer distinct problems than the count suggests.

## Limitations

- Small test sets: 43 retrieval questions and 15 agent tasks, so the ranges are wide; a 15/15 agent score does not mean the agent never fails.
- The gold labels come from the stewards' own citations. Only 5 test incidents were reviewed by hand; the rest are automatic.
- On test, plain dense search did better on Variant A (MRR 0.562) than on Variant B (0.448), unlike dev; the ranges overlap, so with n = 43 this may be noise. Variant A dense is also not clearly worse than the shipped setup on test (MRR -0.09 [-0.22, +0.05]).
- LLM judges can be biased. Mistral Large is from a different family than the generator; Claude Sonnet is from the same family as the generator (Claude Haiku), so we report both scores. The judges were not checked against human ratings: none of us is a steward or a regulations expert, so our ratings would not be a reliable reference. Instead they were checked three ways: judge-judge agreement (0.870 on 100 rubric decisions over 20 analyses, `results/judge_handcheck.md`), known-answer probes (8/8 planted errors caught by both judges: invented rule, wrong outcome, invented fact; plus 5/5 guardrail probes, `results/planted_guardrail_tests.md`) and self-enhancement bias (on faithfulness the same-family judge was the stricter one, gap -0.019). A check by domain experts is the next step; the rating sheet is ready (`results/judge_human_handcheck.csv`).
- The verdict check is a keyword filter. It gives false alarms (one "missing evidence" sentence was flagged on test) and could miss a verdict worded in an unusual way.
- 2 of 513 documents do not parse completely, and 13 of 647 cited rules do not resolve (9 are Technical Regulations, which are out of scope).
- 2026 season only; the API tools depend on Jolpica and OpenF1 being online (cached after the first call).

## Stack

- Chat model: `anthropic/claude-haiku-5.5` via OpenRouter (USD 0.10 / 0.50 per million input / output tokens), answers streamed to the interface. Chosen over Mistral Small 4 and GPT-5 mini after a two-judge comparison: [docs/model_comparison.md](docs/model_comparison.md)
- Embeddings: `mistralai/mistral-embed-2312` via OpenRouter (1024 dimensions, USD 0.10 per million tokens)
- Retrieval: FAISS + BM25 (`rank-bm25`) fused with Reciprocal Rank Fusion
- Judge: `mistralai/mistral-large-4-0` (a different family from the generator), with Claude Sonnet 5.5 as a second judge
- Interface: FastAPI + a single-page dashboard (SSE streaming); the agent runs live behind it
- Agent: LangGraph
- Tracing: Langfuse (optional) + JSONL run logs

## Data sources

| Source | Use |
|---|---|
| [FIA 2026 decision documents](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2026-2072) | Stewards' decisions and offence notices (the knowledge base) |
| [FIA F1 regulations](https://www.fia.com/regulation/category/110) | 2026 Sporting Regulations, Section B |
| [FIA International Sporting Code](https://www.fia.com/regulation/category/123) | ISC 2026, Appendix L Chapter IV, Appendix B |
| [Jolpica F1 API](https://api.jolpi.ca/ergast/f1/) | Race results (agent tool) |
| [OpenF1 API](https://api.openf1.org/v1/) | Race-control messages (agent tool) |

FIA documents are downloaded by the scripts into `data/raw/` and are not committed; `data/manifest.csv` lists every source URL with its sha256 so the corpus can be rebuilt.

## Repository layout

```
api.py           FastAPI backend for the web demo
web/             single-page Race-Control dashboard (index.html, f1.jpg)
src/f1copilot/   library code (llm, parsing, chunking, retrieval, tools, agent, metrics)
scripts/         numbered pipeline steps (scrape, download, parse, chunk, index)
eval/            evaluation runners
data/            manifest, processed JSONL, golden sets (raw PDFs, cache and indexes are git-ignored)
results/         metric tables and charts
tests/           pytest
docs/            architecture diagram, human-in-the-loop rule, model comparison, judge rubric
```
