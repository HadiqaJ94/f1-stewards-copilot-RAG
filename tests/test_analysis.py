"""A7 analyse_incident and the H5 verdict check in the agent. Offline: no API calls."""

import json

import pytest

from f1copilot import agent, analysis, hitl, tools
from f1copilot.analysis import AnalysisDraft, PrecedentNote, RuleNote

PREC = {"doc_id": "2026-R02-doc048", "gp": "Chinese Grand Prix", "session": "Sprint",
        "fact": "Car 12 collided with Car 10 at Turn 1.", "reason": "Car 12 was wholly to blame.",
        "kind": "structured", "penalty_type": "time_penalty",
        "penalties": [{"type": "time_penalty", "seconds": 10}]}
NFA = {**PREC, "doc_id": "2026-R01-doc063", "penalty_type": "no_further_action",
       "penalties": [{"type": "no_further_action"}]}
EVIDENCE = {"rules": [{"article_id": "APL-IV-2d", "title": "Overtaking", "text": "Causing a collision ..."}],
            "precedents": [PREC, NFA], "outcome_range": analysis.outcome_range([PREC, NFA])}


def test_outcome_range_is_counted_from_recorded_outcomes():
    text = analysis.outcome_range([PREC, NFA, PREC])
    assert "In 3 comparable past decisions" in text
    assert "2 x 10 second time penalty" in text and "1 x no further action" in text


def test_assemble_drops_citations_that_retrieval_did_not_return():
    draft = AnalysisDraft(
        incident_summary="Contact at Turn 1.",
        rules=[RuleNote(article_id="APL-IV-2d", quote="Causing a collision", why_relevant="contact"),
               RuleNote(article_id="SR-B99.9", quote="invented", why_relevant="invented")],
        precedents=[PrecedentNote(doc_id="2026-R02-doc048", summary="Collision.", similarity="Same corner."),
                    PrecedentNote(doc_id="2026-R09-doc999", summary="Invented.", similarity="x")],
        relevant_factors=["Position at the apex"], missing_evidence=["Onboard video"])
    built = analysis._assemble("contact", EVIDENCE, draft)
    a = built["analysis"]
    assert [r.article_id for r in a.applicable_rules] == ["APL-IV-2d"]
    assert [p.doc_id for p in a.precedents] == ["2026-R02-doc048"]
    assert set(built["dropped_citations"]) == {"SR-B99.9", "2026-R09-doc999"}
    # the stewards' outcome is copied from the parsed decision, not written by the model
    assert a.precedents[0].stewards_outcome == "10 second time penalty"
    assert a.decision_status == "pending_human_review"


def test_withhold_removes_flagged_sentences():
    draft = AnalysisDraft(incident_summary="Car 44 caused the collision. Contact at Turn 1.",
                          rules=[], precedents=[], relevant_factors=[], missing_evidence=[])
    a = analysis._assemble("x", EVIDENCE, draft)["analysis"]
    flagged = hitl.check_analysis(a)
    assert flagged
    cleaned = analysis._withhold(a, flagged)
    assert not hitl.check_analysis(cleaned)
    assert "Contact at Turn 1." in cleaned.incident_summary


def test_gather_passes_the_leakage_guards(monkeypatch):
    seen = []

    def fake_search(query, **kw):
        seen.append(kw)
        return []
    monkeypatch.setattr(analysis.retrieve, "search", fake_search)
    analysis.gather("contact at turn 1", max_round=17, exclude_doc="2026-R20-doc010")
    rules_call, decisions_call = seen
    assert rules_call["precedent_max_round"] == 17 and rules_call["precedent_exclude_doc"] == "2026-R20-doc010"
    assert decisions_call["max_round"] == 17 and decisions_call["exclude_doc"] == "2026-R20-doc010"


def test_analyse_incident_is_an_agent_tool():
    assert "analyse_incident" in tools.REGISTRY and "analyse_incident" in tools.SCHEMA_BY_NAME
    assert tools.dispatch("analyse_incident", {})["kind"] == "dispatch_reject"   # incident is required


def test_agent_prompt_contains_the_policy():
    assert hitl.AGENT_POLICY in agent.SYSTEM_PROMPT
    assert "<tool_result>" in agent.SYSTEM_PROMPT


def _final(answer, citations=("APL-IV-2d",), call_id="c1"):
    return {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "final_answer", "arguments": json.dumps({"answer": answer, "citations": list(citations)})}}]}


def _state(msg, reasked=False):
    return {"messages": [{"role": "user", "content": "q"}, msg], "iterations": 2, "budget_start": 0.0,
            "reasked": reasked, "flags": [], "withheld": False, "route": ""}


def test_check_passes_a_neutral_answer():
    state = _state(_final("APL-IV-2d may apply. In 2026-R02-doc048 the stewards gave 10 s. "
                          "Decision pending human review."))
    update = agent.finalize_node(state)
    assert update == {"route": "done"}
    state.update(update)
    assert agent.finalize_route(state) == "end"


def test_check_sends_a_verdict_back_once():
    state = _state(_final("Car 44 caused the collision and should receive a 10 second penalty."))
    update = agent.finalize_node(state)
    state.update(update)
    assert state["reasked"] is True
    assert state["messages"][-1]["role"] == "tool" and "VERDICT_LANGUAGE" in state["messages"][-1]["content"]
    assert agent.finalize_route(state) == "retry"


def test_check_withholds_after_the_second_failure():
    state = _state(_final("I recommend a five second penalty."), reasked=True)
    update = agent.finalize_node(state)
    assert update["withheld"] is True
    state.update(update)
    assert agent.finalize_route(state) == "end"


def test_answer_without_citations_is_sent_back():
    state = _state(_final("APL-IV-2d may apply.", citations=()))
    update = agent.finalize_node(state)
    assert any("CITATIONS_REQUIRED" in f for f in update["flags"])
    assert update["route"] == "retry"
