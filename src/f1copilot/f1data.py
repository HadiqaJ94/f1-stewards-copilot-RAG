"""Tasks A4 and A5: live F1 data tools for the agent (Jolpica results, OpenF1 race control).

Each tool returns either a compact JSON-able dict or an error string starting with an
upper-case code (API_UNAVAILABLE, NOT_FOUND, INVALID_ARGUMENT). Errors are returned,
never raised, so the agent sees them as observations (no error cascade).
Responses are cached on disk: a cached answer is used when the API is down, and the
demo questions can be pre-run so the live demo does not depend on the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Union

import requests

from f1copilot import config, telemetry

JOLPICA = "https://api.jolpi.ca/ergast/f1"
OPENF1 = "https://api.openf1.org/v1"
TIMEOUT_S = 10
ATTEMPTS = 3
HEADERS = {"User-Agent": "f1copilot/0.1 (research prototype)"}

# Names used by the FIA, Jolpica and OpenF1 differ for a few events.
ALIASES = {
    "sao paulo grand prix": "brazilian grand prix",
    "brazil grand prix": "brazilian grand prix",
    "barcelona-catalunya grand prix": "barcelona grand prix",
    "bahrain grand prix": "bahrain grand prix in malaysia",
}

Result = Union[Dict[str, Any], str]


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"\s+", " ", name).strip()
    if name and "grand prix" not in name and not name.isdigit():
        name += " grand prix"
    return ALIASES.get(name, name)


def _cache_path(source: str, url: str):
    return config.CACHE / source / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".json")


def fetch_json(source: str, url: str, use_cache: bool = True, offline: bool = False) -> Any:
    """GET with timeout and retries; falls back to the disk cache when the API fails."""
    path = _cache_path(source, url)
    if offline:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        raise ConnectionError(f"offline and no cache for {url}")
    last: Optional[Exception] = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT_S, headers=HEADERS)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
            return data
        except (requests.RequestException, ValueError) as e:
            last = e
            if attempt < ATTEMPTS:
                time.sleep(2 ** (attempt - 1))
    if use_cache and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raise ConnectionError(f"{source} unreachable after {ATTEMPTS} attempts: {last}")


def calendar(season: int = 2026) -> List[Dict[str, Any]]:
    data = fetch_json("jolpica", f"{JOLPICA}/{season}.json")
    return data["MRData"]["RaceTable"]["Races"]


def resolve_round(season: int, round: Optional[int], gp_name: Optional[str]) -> Union[int, str]:
    """Round number from either argument; an error string if neither identifies a race."""
    races = calendar(season)
    if round is not None:
        if any(int(r["round"]) == round for r in races):
            return round
        return f"NOT_FOUND: season {season} has rounds 1 to {len(races)}."
    if gp_name:
        wanted = _norm(gp_name)
        for r in races:
            if _norm(r["raceName"]) == wanted:
                return int(r["round"])
        names = ", ".join(r["raceName"] for r in races)
        return f"NOT_FOUND: no Grand Prix named '{gp_name}' in {season}. Known names: {names}."
    return "INVALID_ARGUMENT: give either round or gp_name."


def get_results(season: int = 2026, round: Optional[int] = None, gp_name: Optional[str] = None,
                top: int = 20) -> Result:
    """Race classification: position, driver, number, team, grid, status, points."""
    with telemetry.timed("tool", "get_results", args={"season": season, "round": round, "gp_name": gp_name}) as t:
        try:
            rnd = resolve_round(season, round, gp_name)
            if isinstance(rnd, str):
                t.update(ok=False, error=rnd)
                return rnd
            races = fetch_json("jolpica", f"{JOLPICA}/{season}/{rnd}/results.json")["MRData"]["RaceTable"]["Races"]
        except ConnectionError as e:
            t.update(ok=False, error=str(e))
            return f"API_UNAVAILABLE: race results could not be fetched ({e}). Say so instead of guessing."
        if not races:
            msg = f"NOT_FOUND: no results yet for {season} round {rnd} (race not run or not published)."
            t.update(ok=False, error=msg)
            return msg
        race = races[0]
        rows = [{
            "position": int(x["position"]),
            "driver": f'{x["Driver"]["givenName"]} {x["Driver"]["familyName"]}',
            "number": int(x["number"]),
            "team": x["Constructor"]["name"],
            "grid": int(x["grid"]),
            "status": x["status"],
            "points": float(x["points"]),
        } for x in race["Results"][:top]]
        return {"season": season, "round": rnd, "race": race["raceName"], "date": race["date"], "results": rows}


def _openf1_meeting(season: int, gp_name: str) -> Union[Dict[str, Any], str]:
    meetings = fetch_json("openf1", f"{OPENF1}/meetings?year={season}")
    wanted = _norm(gp_name)
    for m in meetings:
        if _norm(m.get("meeting_name", "")) == wanted:
            return m
    names = ", ".join(m.get("meeting_name", "") for m in meetings)
    return f"NOT_FOUND: no meeting named '{gp_name}' in {season}. Known names: {names}."


SESSIONS = {"race": "Race", "qualifying": "Qualifying", "sprint": "Sprint",
            "sprint qualifying": "Sprint Qualifying", "practice 1": "Practice 1",
            "practice 2": "Practice 2", "practice 3": "Practice 3"}
CATEGORIES = {"Flag", "SafetyCar", "Other", "SessionStatus"}


def get_race_control(gp_name: str, session: str = "race", season: int = 2026,
                     category: Optional[str] = None, driver_number: Optional[int] = None,
                     limit: int = 30) -> Result:
    """Race-control messages (flags, safety car, investigations, penalties) for one session."""
    args = {"gp_name": gp_name, "session": session, "season": season, "category": category,
            "driver_number": driver_number}
    with telemetry.timed("tool", "get_race_control", args=args) as t:
        session_name = SESSIONS.get(session.strip().lower())
        if session_name is None:
            msg = f"INVALID_ARGUMENT: session must be one of {sorted(SESSIONS)}."
            t.update(ok=False, error=msg)
            return msg
        if category is not None and category not in CATEGORIES:
            msg = f"INVALID_ARGUMENT: category must be one of {sorted(CATEGORIES)}."
            t.update(ok=False, error=msg)
            return msg
        try:
            meeting = _openf1_meeting(season, gp_name)
            if isinstance(meeting, str):
                t.update(ok=False, error=meeting)
                return meeting
            sessions = fetch_json("openf1", f"{OPENF1}/sessions?meeting_key={meeting['meeting_key']}")
            match = [s for s in sessions if s.get("session_name") == session_name]
            if not match:
                msg = f"NOT_FOUND: no {session_name} session at {meeting['meeting_name']}."
                t.update(ok=False, error=msg)
                return msg
            url = f"{OPENF1}/race_control?session_key={match[0]['session_key']}"
            if category:
                url += f"&category={category}"
            if driver_number is not None:
                url += f"&driver_number={driver_number}"
            messages = fetch_json("openf1", url)
        except ConnectionError as e:
            t.update(ok=False, error=str(e))
            return f"API_UNAVAILABLE: race-control messages could not be fetched ({e}). Say so instead of guessing."
        trimmed = [{k: m.get(k) for k in ("date", "lap_number", "category", "flag", "driver_number", "message")}
                   for m in messages]
        return {"meeting": meeting["meeting_name"], "session": session_name, "total_messages": len(trimmed),
                "messages": trimmed[:limit], "truncated": len(trimmed) > limit}
