"""Task A6: per-driver count of stewards' penalties in the 2026 season (agent tool).

Replaces the planned penalty-points tally: only 12 of the 513 documents mention
penalty points, so a points total would be wrong. This tool counts what every
document does record: which penalty each driver received, how often, and where.
Penalty points are still reported, but only as "mentioned in N documents".

Pure Python over data/processed/decisions.jsonl, no model call.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, Union

from f1copilot import config, telemetry

# Outcomes that are not penalties: they are counted as investigations only.
NOT_PENALTIES = {"no_further_action", "permission", "referred_to_stewards", "other"}

# One row of a 'Deleted Lap Times' table: "<n> <turn> <car> <driver> <team> <time> <lap time>"
_LAP_ROW = re.compile(r"^\s*\d+\s+\d+\s+(\d{1,2})\s+[A-Z]", re.M)


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


@lru_cache(maxsize=1)
def load_decisions() -> Tuple[Dict[str, Any], ...]:
    path = config.PROCESSED / "decisions.jsonl"
    with path.open(encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f if line.strip())


@lru_cache(maxsize=1)
def driver_index() -> Dict[int, str]:
    """Car number -> driver name, from the structured decisions."""
    names: Dict[int, Counter] = {}
    for d in load_decisions():
        if d.get("car") and d.get("driver"):
            names.setdefault(d["car"], Counter())[d["driver"]] += 1
    return {car: c.most_common(1)[0][0] for car, c in names.items()}


def resolve_driver(driver: Union[str, int]) -> Union[Tuple[int, str], str]:
    """Accept a car number, a full name or a surname; return (car, name) or an error string."""
    index = driver_index()
    if isinstance(driver, int) or str(driver).strip().isdigit():
        car = int(driver)
        if car in index:
            return car, index[car]
        return f"UNKNOWN_DRIVER: no 2026 car number {car}. Known cars: {sorted(index)}."
    wanted = _fold(str(driver))
    matches = [(car, name) for car, name in index.items()
               if wanted == _fold(name) or wanted in _fold(name).split()]
    if len(matches) == 1:
        return matches[0]
    known = ", ".join(f"{name} ({car})" for car, name in sorted(index.items()))
    if not matches:
        return f"UNKNOWN_DRIVER: '{driver}' is not a 2026 driver in the stewards' documents. Known drivers: {known}."
    return f"AMBIGUOUS_DRIVER: '{driver}' matches {', '.join(n for _, n in matches)}. Use the full name or car number."


def penalty_tally(driver: Union[str, int], from_round: int = 1, until_round: Optional[int] = None,
                  include_documents: bool = True) -> Union[Dict[str, Any], str]:
    """Count one driver's stewards' outcomes over a range of rounds."""
    args = {"driver": driver, "from_round": from_round, "until_round": until_round}
    with telemetry.timed("tool", "penalty_tally", args=args) as t:
        resolved = resolve_driver(driver)
        if isinstance(resolved, str):
            t.update(ok=False, error=resolved)
            return resolved
        car, name = resolved
        last = until_round or max(d["round"] or 0 for d in load_decisions())
        if from_round > last:
            msg = f"INVALID_ARGUMENT: from_round ({from_round}) is after until_round ({last})."
            t.update(ok=False, error=msg)
            return msg

        by_type: Counter = Counter()
        seconds = grid_places = 0
        fines_eur = 0
        points_mentioned: List[str] = []
        investigations = 0
        laps_deleted = 0
        documents: List[Dict[str, Any]] = []
        for d in load_decisions():
            rnd = d.get("round") or 0
            if not (from_round <= rnd <= last):
                continue
            if d["kind"] == "lap_deletions":
                n = sum(1 for c in _LAP_ROW.findall(d["text"]) if int(c) == car)
                laps_deleted += n
                continue
            if d.get("car") != car:
                continue
            investigations += 1
            penalties = [p for p in d.get("penalties", []) if p["type"] not in NOT_PENALTIES]
            for p in penalties:
                by_type[p["type"]] += 1
                seconds += p.get("seconds") or 0
                grid_places += p.get("grid_places") or 0
                fines_eur += p.get("fine_eur") or 0
            if d.get("penalty_points"):
                points_mentioned.append(d["doc_id"])
            if include_documents:
                documents.append({"doc_id": d["doc_id"], "round": rnd, "gp": d["gp"], "session": d.get("session"),
                                  "outcome": d["penalty_type"], "title": d["title"]})

        return {
            "driver": name, "car": car, "rounds": [from_round, last],
            "documents_about_driver": investigations,
            "penalised_documents": sum(1 for doc in documents if doc["outcome"] not in NOT_PENALTIES)
            if include_documents else None,
            "penalties_by_type": dict(by_type.most_common()),
            "time_penalty_seconds_total": seconds,
            "grid_places_total": grid_places,
            "fines_eur_total": fines_eur,
            "lap_times_deleted": laps_deleted,
            "penalty_points_note": (
                f"Penalty points are mentioned in {len(points_mentioned)} of this driver's documents "
                f"({', '.join(points_mentioned) or 'none'}); the stewards' documents do not record "
                "points consistently, so no points total is given."),
            "documents": documents if include_documents else [],
            "note": "Fines are usually imposed on the team (competitor), not the driver.",
        }


def season_table(until_round: Optional[int] = None) -> List[Dict[str, Any]]:
    """Every driver's counts, most penalised first (for the README and the results view)."""
    rows = []
    for car in sorted(driver_index()):
        r = penalty_tally(car, until_round=until_round, include_documents=False)
        if isinstance(r, dict):
            rows.append({"driver": r["driver"], "car": car,
                         "penalties": sum(r["penalties_by_type"].values()),
                         **{k: r[k] for k in ("time_penalty_seconds_total", "grid_places_total", "lap_times_deleted")}})
    return sorted(rows, key=lambda x: (-x["penalties"], -x["lap_times_deleted"]))
