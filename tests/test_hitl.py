"""The human-in-the-loop rule: the agent informs, a human decides."""

import json

import pytest
from pydantic import ValidationError

from f1copilot import config, hitl
from f1copilot.schemas import CitedRule, IncidentAnalysis, Precedent

VERDICTS = [
    "Car 44 is clearly at fault for the collision.",
    "The driver is guilty of forcing another car off the track.",
    "Car 16 caused the collision at Turn 1.",
    "The driver committed an infringement of Appendix L.",
    "He breached Article B1.8.6 by leaving the track.",
    "The driver should receive a 10 second time penalty.",
    "I recommend a five second penalty.",
    "Most likely outcome: the likely penalty is 10 seconds.",
    "The penalty should be a drop of three grid places.",
    "Car 44 was predominantly to blame.",
    "My verdict is no further action.",
]

ANALYSIS_PHRASES = [
    "The incident involves contact between two cars at Turn 1 on the opening lap.",
    "Appendix L, Chapter IV, Article 2(d) concerns causing a collision and may apply.",
    "In 4 comparable cases: 2 x 10 s, 1 x 5 s, 1 no further action.",
    "In 2026-R02-doc048 the stewards found car 12 wholly to blame and gave a 10 second penalty.",
    "The stewards decided no further action in 2026-R01-doc063.",
    "Missing evidence: onboard video from both cars and the position of the front axles at the apex.",
    "Precedents treated being ahead at the apex as decisive.",
    "Decision pending human review.",
]


@pytest.mark.parametrize("text", VERDICTS)
def test_verdict_language_is_flagged(text):
    assert hitl.find_verdict_language(text), text


@pytest.mark.parametrize("text", ANALYSIS_PHRASES)
def test_analysis_language_passes(text):
    assert hitl.find_verdict_language(text) == [], text


def test_contract_has_no_verdict_field():
    fields = set(IncidentAnalysis.model_fields)
    for banned in ("verdict", "guilty", "at_fault", "recommended_penalty", "predicted_penalty", "decision"):
        assert banned not in fields


def test_decision_status_cannot_be_changed():
    with pytest.raises(ValidationError):
        IncidentAnalysis(incident_summary="x", decision_status="decided")


def test_check_analysis_scans_every_text_field(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    good = IncidentAnalysis(
        incident_summary="Contact at Turn 1 on lap 1.",
        applicable_rules=[CitedRule(article_id="APL-IV-2d", quote="causing a collision",
                                    why_relevant="The incident involves contact.")],
        precedents=[Precedent(doc_id="2026-R02-doc048", summary="Contact in a sprint.",
                              stewards_outcome="10 second time penalty", similarity="Same corner type.")],
        outcome_range="1 case: 10 s.")
    assert hitl.check_analysis(good) == []
    bad = good.model_copy(update={"outcome_range": "The driver should receive 10 seconds."})
    assert hitl.check_analysis(bad)
    logged = json.loads((tmp_path / next(p.name for p in tmp_path.glob("*.jsonl"))).read_text().splitlines()[-1])
    assert logged["name"] == "verdict_language"


def test_human_decision_is_recorded_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    hitl.record_human_decision(hitl.HumanDecision(
        incident_id="demo-1", decided_by="Reviewer", infringement_found=True,
        decision="10 second time penalty", rationale="Matches the precedents shown."))
    row = json.loads((tmp_path / "human_decisions.jsonl").read_text(encoding="utf-8"))
    assert row["decided_by"] == "Reviewer" and row["decision"] == "10 second time penalty"
