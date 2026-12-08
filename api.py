"""F1 Stewards' Copilot — FastAPI backend for the Race-Control dashboard.

Run with:  uv run python api.py     ->  http://localhost:8001
/api/analyse_stream streams a short live briefing (chat_stream) while analyse_incident
builds the structured dossier in a background thread.
"""

import json
import pathlib
import sys
import threading
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from f1copilot import hitl
from f1copilot.analysis import analyse_incident
from f1copilot.hitl import HumanDecision
from f1copilot.llm import chat_stream

ROOT = pathlib.Path(__file__).resolve().parent
app = FastAPI(title="F1 Stewards' Copilot")


def _load(rel):
    p = ROOT / rel
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


INCIDENTS = _load("data/golden/incidents_dev.jsonl")
DECISIONS = {d["doc_id"]: d for d in _load("data/processed/decisions.jsonl")}
REG_TITLES = {r["article_id"]: (r.get("title") or "") for r in _load("data/processed/regulations.jsonl")}

BRIEF_SYSTEM = hitl.AGENT_POLICY + (
    "\n\nWrite a 2 to 3 sentence neutral briefing for a steward: restate the incident factually "
    "and name the single key question to resolve before deciding. No verdict, no fault, no penalty.")


CHAT_SYSTEM = hitl.AGENT_POLICY + (
    "\n\nYou are a steward's assistant answering follow-up questions about ONE incident "
    "currently under review. Ground every answer in the incident facts, the applicable FIA "
    "rules, and the retrieved precedents in the CASE FILE below. Be concise (2-4 sentences). "
    "Explain the reasoning and cite article IDs or precedents by name where relevant. Never "
    "assert a verdict, fault, or penalty - that is the human steward's decision to make.")


def _dossier_text(incident, d):
    if not isinstance(d, dict):
        return "INCIDENT: " + (incident or "")
    out = ["INCIDENT: " + (d.get("incident_summary") or incident or ""), "", "APPLICABLE FIA RULES:"]
    for r in d.get("applicable_rules", []):
        out.append(f"- {r.get('article_id')} {r.get('title','')}: {r.get('why_relevant','')}")
    out += ["", "RETRIEVED PRECEDENTS:"]
    for pr in d.get("precedents", []):
        gp = ("2026 " + pr["gp"]) if pr.get("gp") else pr.get("doc_id", "")
        car = f" (Car {pr['car']})" if pr.get("car") else ""
        out.append(f"- {gp}{car}: {pr.get('summary','')} -> {pr.get('stewards_outcome','')}")
    fac = d.get("relevant_factors") or []
    if fac:
        out += ["", "RELEVANT FACTORS: " + "; ".join(fac)]
    miss = d.get("missing_evidence") or []
    if miss:
        out += ["MISSING EVIDENCE: " + "; ".join(miss)]
    return "\n".join(out)


def _enrich(result):
    if isinstance(result, dict):
        for p in result.get("precedents", []):
            d = DECISIONS.get(p["doc_id"], {})
            p.update(gp=d.get("gp"), session=d.get("session"), car=d.get("car"), round=d.get("round"))
        for r in result.get("applicable_rules", []):
            r["title"] = REG_TITLES.get(r["article_id"], "")
    return result


class AnalyseReq(BaseModel):
    incident: str
    max_round: Optional[int] = None


class DecisionReq(BaseModel):
    incident_id: str = "custom-incident"
    decided_by: str = "Steward"
    infringement_found: Optional[bool] = None
    decision: str
    rationale: str = ""
    used_rules: List[str] = []


class ChatReq(BaseModel):
    question: str
    incident: str = ""
    dossier: Optional[dict] = None
    history: List[dict] = []


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/f1.jpg")
def bg():
    """Optional night-race background. Drop a web/f1.jpg to use it; CSS falls back to a gradient."""
    p = ROOT / "web" / "f1.jpg"
    return FileResponse(p) if p.exists() else Response(status_code=404)


@app.get("/api/incidents")
def incidents():
    wanted = {"2026-R03-doc026", "2026-R09-doc077", "2026-R14-doc069"}
    return [r for r in INCIDENTS if r["incident_id"] in wanted] or INCIDENTS[:3]


@app.post("/api/analyse")
def analyse(req: AnalyseReq):
    return {"result": _enrich(analyse_incident(req.incident, max_round=req.max_round))}


@app.post("/api/analyse_stream")
def analyse_stream(req: AnalyseReq):
    """Stream a live briefing while the full analysis is built in a thread."""
    holder = {}

    def worker():
        try:
            holder["result"] = _enrich(analyse_incident(req.incident, max_round=req.max_round))
        except Exception as e:
            holder["result"] = f"NO_RESULTS: {e}"

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    def gen():
        try:
            for chunk in chat_stream([{"role": "system", "content": BRIEF_SYSTEM},
                                      {"role": "user", "content": req.incident}]):
                if chunk:
                    yield "event: token\ndata: " + json.dumps(chunk) + "\n\n"
        except Exception:
            pass
        th.join()
        yield "event: result\ndata: " + json.dumps(holder.get("result")) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/chat_stream")
def chat_followup(req: ChatReq):
    """Stream a grounded prose answer to a follow-up question. Does NOT change the dossier."""
    ctx = _dossier_text(req.incident, req.dossier)
    msgs = [{"role": "system", "content": CHAT_SYSTEM + "\n\nCASE FILE:\n" + ctx}]
    for h in (req.history or [])[-6:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": req.question})

    def gen():
        try:
            for chunk in chat_stream(msgs):
                if chunk:
                    yield "event: token\ndata: " + json.dumps(chunk) + "\n\n"
        except Exception as e:
            yield "event: token\ndata: " + json.dumps(f"[error: {e}]") + "\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/decision")
def decision(req: DecisionReq):
    hitl.record_human_decision(HumanDecision(**req.model_dump()))
    return {"ok": True}


PORT = 8001   # change if 8001 is taken too

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app", host="127.0.0.1", port=PORT, reload=True,
        reload_dirs=[str(ROOT / "src"), str(ROOT / "web")],  # watch our code only, NOT .venv
        reload_includes=["*.py", "*.html", "*.css", "*.js"],
    )
