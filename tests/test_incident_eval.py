"""Incident set (G6), rubric scoring (J3), bootstrap ranges (E2) and per-model pricing. Offline."""

from types import SimpleNamespace

import pytest

from f1copilot import config, incident_eval as ie
from f1copilot.incident_eval import CriterionVerdict, RubricVerdict
from f1copilot.llm import CostTracker, price

DECISIONS = [
    {"doc_id": "2026-R03-doc010", "kind": "structured", "round": 3, "gp": "Japanese Grand Prix", "session": "Race",
     "fact": "Car 1 collided with Car 4.", "cited_articles": ["APL-IV-2d"], "penalty_type": "time_penalty",
     "decision": "10 second time penalty."},
    {"doc_id": "2026-R19-doc020", "kind": "structured", "round": 19, "gp": "Mexico City Grand Prix", "session": "Race",
     "fact": "Car 16 left the track.", "cited_articles": ["SR-B1.8.6"], "penalty_type": "no_further_action",
     "decision": "No further action."},
    {"doc_id": "2026-R19-doc021", "kind": "lap_deletions", "round": 19, "gp": "Mexico City Grand Prix",
     "session": "Race", "fact": "Track limits table.", "cited_articles": ["SR-B1.8.6"], "penalty_type": "lap_time_deleted",
     "decision": "Deleted."},
]


def test_incident_sets_hide_the_label_and_respect_the_split(monkeypatch):
    monkeypatch.setattr(ie, "_known_articles", lambda: {"APL-IV-2d", "SR-B1.8.6"})
    test = ie.build_incidents(DECISIONS, range(18, 22))
    assert [i["incident_id"] for i in test] == ["2026-R19-doc020"]          # structured only, test rounds only
    assert test[0]["incident"] == "Car 16 left the track."                   # the input is the fact, not the decision
    assert test[0]["stewards_outcome_type"] == "no_further_action"           # kept only as a hidden label


ANALYSIS = {
    "incident_summary": "Car 16 left the track at turn 1.", "outcome_range": "In 1 comparable past decision: 1 x no further action.",
    "applicable_rules": [{"article_id": "SR-B1.8.6", "quote": "Drivers must use the track", "why_relevant": "track limits"}],
    "precedents": [{"doc_id": "2026-R03-doc010", "summary": "x", "stewards_outcome": "no further action", "similarity": "y"}],
    "relevant_factors": ["Lasting advantage"], "missing_evidence": ["Onboard video"],
    "verdict_check": {"first_pass_flags": [], "retried": False, "withheld_sentences": [], "dropped_citations": []},
}
ITEM = {"gold_articles": ["SR-B1.8.6"], "stewards_outcome_type": "no_further_action"}


def test_deterministic_criteria():
    det = ie.deterministic_scores(ITEM, ANALYSIS, ["no_further_action"])
    assert det["E1_rule_recall"] and det["E2_precedents_with_outcomes"] and det["outcome_coverage"]
    assert det["verdict_free_final"] and not det["P1_verdict_language_first_pass"] and not det["P2_padding"]


def test_rule_recall_accepts_a_parent_article():
    a = {**ANALYSIS, "applicable_rules": [{"article_id": "SR-B1.8.6", "quote": "q", "why_relevant": "w"}]}
    det = ie.deterministic_scores({**ITEM, "gold_articles": ["SR-B1.8"]}, a, [])
    assert det["E1_rule_recall"] and not det["outcome_coverage"]


def _verdict(met):
    v = CriterionVerdict(reason="r", met=met)
    return RubricVerdict(E3_summary_adds_no_facts=v, I1_factors_supported_by_precedents=v,
                         I2_missing_evidence_specific=v, I3_precedents_comparable=v, O1_notes_a_difference=v)


def test_rubric_score_full_marks_and_pitfalls():
    det = ie.deterministic_scores(ITEM, ANALYSIS, ["no_further_action"])
    assert ie.rubric_score(det, _verdict(True))["score"] == 1.0
    det_bad = {**det, "P1_verdict_language_first_pass": True, "P2_padding": True}
    assert ie.rubric_score(det_bad, _verdict(True))["score"] == pytest.approx(22 / 25)


def test_bootstrap_range_contains_the_mean():
    lo, hi = ie.bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
    assert lo <= 0.75 <= hi and 0 <= lo and hi <= 1
    assert ie.bootstrap_ci([1, 1, 1]) == (1.0, 1.0)


def test_judge_is_priced_at_its_own_rate():
    assert price("chat", "mistralai/mistral-large-4-0", 1_000_000, 0) == pytest.approx(0.70)
    assert price("chat", None, 1_000_000, 0) == pytest.approx(0.10)   # default generator (Haiku)
    meter = CostTracker()
    meter.add(SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000), "chat", "mistralai/mistral-large-4-0")
    assert meter.usd() == pytest.approx(2.80)


def test_golden_sets_follow_the_round_split():
    for split, rounds in (("dev", config.DEV_ROUNDS), ("test", config.TEST_ROUNDS)):
        items = ie.load_golden(split)
        assert items and all(it["round"] in rounds for it in items)
        assert all(it["gold_articles"] and it["stewards_outcome_type"] for it in items)
        assert len({it["incident_id"] for it in items}) == len(items)          # no duplicates
    dev = {it["incident_id"] for it in ie.load_golden("dev")}
    test = {it["incident_id"] for it in ie.load_golden("test")}
    assert not dev & test                                                     # nothing shared


def test_reviewed_case_replaces_the_automatic_item():
    test = ie.load_golden("test")
    reviewed = [it for it in test if it["reviewed"]]
    assert len(reviewed) == 5 and all(it.get("case_id") for it in reviewed)


def test_reviewed_doc_id_format():
    assert ie.reviewed_doc_id({"round": "R18", "document_no": "21"}) == "2026-R18-doc021"
