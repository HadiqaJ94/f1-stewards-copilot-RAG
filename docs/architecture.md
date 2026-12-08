# Architecture

The diagram renders on GitHub (Mermaid). Three layers: an offline pipeline that builds the
knowledge base, an online agent that prepares an analysis, and a human who decides.

```mermaid
flowchart TB
    subgraph OFFLINE["Offline pipeline (scripts/01-09, run once)"]
        FIA["FIA website<br/>513 stewards' decisions (PDF)<br/>Sporting Regs, ISC, App. L, App. B"]
        SCRAPE["scrape.py + download<br/>manifest.csv with sha256"]
        PARSE["parse_decisions.py / parse_regs.py<br/>decisions.jsonl, regulations.jsonl (589 articles)"]
        LINK["link.py<br/>cited article IDs, e.g. APL-IV-2d"]
        CHUNK["chunk.py<br/>A: fixed size (1,252) / B: by article and decision (1,160)"]
        INDEX["index.py<br/>FAISS (Mistral Embed, 1024 d) + BM25"]
        GOLD["golden.py + 08/09 scripts<br/>dev = rounds 1-17, test = rounds 18-21<br/>human review, then FROZEN"]
        FIA --> SCRAPE --> PARSE --> LINK --> CHUNK --> INDEX
        PARSE --> GOLD
    end

    subgraph ONLINE["Online: the agent (LangGraph)"]
        USER["Steward's question or incident<br/>typed in the web app (web/index.html)<br/>sent to api.py (FastAPI)"]
        AG["agent_node<br/>Claude Haiku 5.5 picks tools"]
        TOOLS["tools_node via dispatch<br/>validates args, never crashes,<br/>wraps output in &lt;tool_result&gt;"]
        FIN["finalize_node (exit gate)<br/>citations required (R6)<br/>no verdict language (H5, hitl.py)<br/>reject once, then withhold"]
        GUARD["Guards: max 8 rounds,<br/>USD 0.05 per run, retries with backoff,<br/>evaluation cutoff on rounds"]
        USER --> AG
        AG -- "tool calls" --> TOOLS --> AG
        AG -- "final_answer" --> FIN
        FIN -- "rejected once" --> AG
        GUARD -.-> AG
    end

    subgraph TOOLSET["Tools"]
        T1["search_regulations<br/>precedent + hybrid (RRF)"]
        T2["search_decisions<br/>filters: driver, GP, round"]
        T3["analyse_incident<br/>rules, precedents, outcome range,<br/>missing evidence (no verdict field)"]
        T4["get_results (Jolpica API)<br/>get_race_control (OpenF1 API)"]
        T5["penalty_tally, calculator"]
    end

    TOOLS --- T1 & T2 & T3 & T4 & T5
    INDEX --> T1 & T2 & T3

    subgraph HUMAN["Human in the loop"]
        OUT["Web app shows the analysis<br/>decision_status = pending_human_review"]
        DEC["Decision panel: the human decides<br/>POST /api/decision -> record_human_decision<br/>-> runs/human_decisions.jsonl"]
        OUT --> DEC
    end
    FIN -- "clean answer" --> OUT

    subgraph OBS["Instrumentation and evaluation"]
        TEL["telemetry.py + llm.py<br/>tokens, cost, latency, tool calls per run (JSONL)"]
        EVAL["eval/: precision@k, recall@k, MRR, nDCG (retrieval)<br/>rubric + two judges, Mistral Large and Claude Sonnet (incidents)<br/>faithfulness, known-answer probes"]
    end
    AG -.-> TEL
    TOOLS -.-> TEL
    GOLD --> EVAL
```

## Key choices

| Choice | Why |
|---|---|
| Two chunking variants (A, B) | Compared on the same golden set; B (one chunk per article or decision) keeps citations whole. |
| Hybrid search, FAISS + BM25 fused with RRF | Dense search finds paraphrases, BM25 finds exact article numbers and names. |
| Precedent ranking | Rules cited by the most similar past decisions: best dev result (recall@5 0.79, MRR 0.62). |
| Claude Haiku 5.5 as generator | Best judged quality under two judges at USD 0.0017 per analysis (docs/model_comparison.md). |
| Judges from another family | Mistral Large and Claude Sonnet, to avoid self-enhancement bias. |
| No verdict field, exit gate, human record | The agent prepares evidence; a human makes every decision (docs/human_in_the_loop.md). |
| Dev/test split by round, test used once | The final numbers come from rounds the system was never tuned on. |
