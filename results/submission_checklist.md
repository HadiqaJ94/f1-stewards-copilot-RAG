# Submission checklist — 26 November 2026

- [x] Deleted obsolete `HANDOFF.md`.
- [x] `.gitignore` excludes `.env`, `runs/`, `data/raw/`, `data/cache/`, and `data/index/`.
- [x] Tests: 119 passed, 4 skipped (`.venv/bin/python -m pytest -q`).
- [x] J5 known-answer probes: 8/8 LLM-judge probes (4 planted answers x 2 judges) and 5/5 guardrail probes passed (`results/planted_guardrail_tests.md`).
- [x] D12 corpus statistics and overview chart generated.
- [x] J4 decided 26 Nov: no human ratings (no domain expert on the team); the judges are checked by agreement, known-answer probes and bias instead, stated as a limitation in the README. Sheet kept for a future expert check.
- [ ] G10 live dev rerun unavailable: no `OPENROUTER_API_KEY` or rebuilt `data/index/` in this environment. Existing `results/agent_dev.csv` remains the current dev report (10/10, 2.6 mean steps, 0 hallucinated calls, USD 0.00256/task).
- [ ] Fresh clone / clean-machine `uv sync` could not be completed here: `uv sync` is blocked by the local FAISS 1.16.0 macOS wheel availability (arm64 build available for macOS 15, but this machine resolves macOS 14). The project tests passed in a manually provisioned virtual environment.
