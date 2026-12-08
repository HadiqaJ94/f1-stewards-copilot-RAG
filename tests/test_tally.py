"""Offline tests for the per-driver penalty tally (task A6) on a tiny fake corpus."""

import pytest

from f1copilot import config, tally

FAKE = (
    {"doc_id": "2026-R01-doc010", "round": 1, "gp": "Australian Grand Prix", "kind": "structured",
     "car": 3, "driver": "Max Verstappen", "session": "Race", "title": "Infringement - Car 3 - Collision",
     "penalty_type": "time_penalty", "penalty_points": None, "text": "",
     "penalties": [{"type": "time_penalty", "seconds": 10}]},
    {"doc_id": "2026-R02-doc020", "round": 2, "gp": "Chinese Grand Prix", "kind": "structured",
     "car": 3, "driver": "Max Verstappen", "session": "Race", "title": "Decision - Car 3 - Alleged contact",
     "penalty_type": "no_further_action", "penalty_points": None, "text": "",
     "penalties": [{"type": "no_further_action"}]},
    {"doc_id": "2026-R03-doc030", "round": 3, "gp": "Japanese Grand Prix", "kind": "structured",
     "car": 3, "driver": "Max Verstappen", "session": "Race", "title": "Infringement - Car 3 - PU elements",
     "penalty_type": "grid_drop", "penalty_points": 2, "text": "",
     "penalties": [{"type": "grid_drop", "grid_places": 10}]},
    {"doc_id": "2026-R03-doc031", "round": 3, "gp": "Japanese Grand Prix", "kind": "structured",
     "car": 44, "driver": "Lewis Hamilton", "session": "Race", "title": "Infringement - Car 44 - Unsafe release",
     "penalty_type": "fine", "penalty_points": None, "text": "",
     "penalties": [{"type": "fine", "fine_eur": 5000}]},
    {"doc_id": "2026-R01-doc005", "round": 1, "gp": "Australian Grand Prix", "kind": "lap_deletions",
     "car": None, "driver": None, "session": "Free Practice 1", "title": "Infringement - FP1 Deleted Lap Times",
     "penalty_type": "lap_time_deleted", "penalty_points": None, "penalties": [{"type": "lap_time_deleted"}],
     "text": "No. Turn Car Driver\n1 4 3 Max Verstappen Oracle Red Bull Racing 12:38:29 2:30.978\n"
             "2 9 44 Lewis Hamilton Scuderia Ferrari 12:40:00 1:30.000\n"
             "3 4 3 Max Verstappen Oracle Red Bull Racing 12:45:13 2:18.477\n"},
)


@pytest.fixture(autouse=True)
def fake_corpus(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    tally.load_decisions.cache_clear()
    tally.driver_index.cache_clear()
    monkeypatch.setattr(tally, "load_decisions", lambda: FAKE)
    tally.driver_index.cache_clear()
    yield
    tally.driver_index.cache_clear()


def test_counts_penalties_not_investigations():
    r = tally.penalty_tally("Verstappen")
    assert r["car"] == 3
    assert r["documents_about_driver"] == 3
    assert r["penalised_documents"] == 2
    assert r["penalties_by_type"] == {"time_penalty": 1, "grid_drop": 1}
    assert r["time_penalty_seconds_total"] == 10
    assert r["grid_places_total"] == 10


def test_lap_deletions_are_counted_per_car():
    assert tally.penalty_tally(3)["lap_times_deleted"] == 2
    assert tally.penalty_tally("Lewis Hamilton")["lap_times_deleted"] == 1


def test_round_range():
    r = tally.penalty_tally("verstappen", until_round=2)
    assert r["penalties_by_type"] == {"time_penalty": 1}
    assert r["rounds"] == [1, 2]


def test_points_are_noted_not_summed():
    r = tally.penalty_tally("Max Verstappen")
    assert "2026-R03-doc030" in r["penalty_points_note"]


def test_unknown_driver_and_bad_range():
    assert tally.penalty_tally("Senna").startswith("UNKNOWN_DRIVER")
    assert tally.penalty_tally(99).startswith("UNKNOWN_DRIVER")
    assert tally.penalty_tally(3, from_round=5, until_round=2).startswith("INVALID_ARGUMENT")


def test_season_table_sorted():
    table = tally.season_table()
    assert table[0]["driver"] == "Max Verstappen"
