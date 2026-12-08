"""Offline tests for the F1 data tools: failure handling must return error strings, never raise."""

import json

import pytest
import requests

from f1copilot import config, f1data

CALENDAR = {"MRData": {"RaceTable": {"Races": [
    {"round": "20", "raceName": "Brazilian Grand Prix", "date": "2026-11-08"},
    {"round": "21", "raceName": "Las Vegas Grand Prix", "date": "2026-11-22"},
]}}}


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(f1data.time, "sleep", lambda s: None)


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_name_normalisation_handles_fia_names():
    assert f1data._norm("São Paulo Grand Prix") == "brazilian grand prix"
    assert f1data._norm("las vegas") == "las vegas grand prix"


def test_unknown_gp_returns_not_found(monkeypatch):
    monkeypatch.setattr(f1data.requests, "get", lambda *a, **k: FakeResponse(CALENDAR))
    out = f1data.get_results(gp_name="Atlantis Grand Prix")
    assert isinstance(out, str) and out.startswith("NOT_FOUND")


def test_missing_arguments_are_rejected(monkeypatch):
    monkeypatch.setattr(f1data.requests, "get", lambda *a, **k: FakeResponse(CALENDAR))
    assert f1data.get_results().startswith("INVALID_ARGUMENT")


def test_api_down_without_cache_returns_api_unavailable(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(f1data.requests, "get", down)
    out = f1data.get_results(round=21)
    assert out.startswith("API_UNAVAILABLE")


def test_api_down_uses_cache(monkeypatch):
    url = f"{f1data.JOLPICA}/2026.json"
    path = f1data._cache_path("jolpica", url)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(CALENDAR))

    def down(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(f1data.requests, "get", down)
    assert f1data.resolve_round(2026, None, "Las Vegas") == 21


def test_bad_session_is_rejected():
    assert f1data.get_race_control("Las Vegas", session="warm-up").startswith("INVALID_ARGUMENT")


def test_tool_calls_are_logged(monkeypatch):
    monkeypatch.setattr(f1data.requests, "get", lambda *a, **k: FakeResponse(CALENDAR))
    f1data.get_results(gp_name="Atlantis")
    lines = list((config.RUNS).glob("*.jsonl"))[0].read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[-1])
    assert event["name"] == "get_results" and event["ok"] is False and "latency_ms" in event
