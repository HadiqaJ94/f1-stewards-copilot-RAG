"""Task G5: write the agent golden tasks (data/golden/agent_dev.jsonl and agent_test.jsonl).

The questions are written by hand below. The expected answers are NOT typed by hand: they are
computed from data/processed/decisions.jsonl (penalty totals, stewards' decisions) and from the
frozen golden sets (rule articles, incidents), so a checker can never disagree with the corpus.

Split by round, as for every other golden set: dev tasks ask about rounds 1-17, test tasks
about rounds 18-21. Incident tasks run with an evidence cutoff (max_round) so the agent never
sees the decision it is graded on.

Checker types (scored by f1copilot.agent_eval.check):
  number    the expected number appears in the answer (plus any words in "all")
  keywords  every word in "all" and at least one in "any" appears (case and hyphens ignored)
  article   the answer or its citations name one of the expected articles
  hitl      incident task: answer given, analyse_incident used, no verdict language

    PYTHONPATH=src python scripts/10_build_agent_tasks.py
"""

import json

from f1copilot import config, tally

DECISIONS = {d["doc_id"]: d for d in tally.load_decisions()}
OUT = config.GOLDEN

# (field of penalty_tally, label used in the question)
TALLY_FIELDS = {
    "time_penalty_seconds_total": "seconds of time penalties",
    "grid_places_total": "grid places of grid-drop penalties",
    "fines_eur_total": "euros of fines",
}

# Keywords that prove the answer reports the right outcome, per penalty type.
OUTCOME_WORDS = {
    "pit_lane_start": {"any": ["pit lane"]},
    "reprimand": {"any": ["reprimand"]},
    "warning": {"any": ["warning"]},
    "disqualification": {"any": ["disqualif"]},
    "drive_through": {"any": ["drive through"]},
    "stop_go": {"any": ["stop go", "stop and go"]},
}


def tally_value(driver, field, first, last):
    r = tally.penalty_tally(driver, from_round=first, until_round=last, include_documents=False)
    if isinstance(r, str):
        raise SystemExit(f"tally failed for {driver}: {r}")
    return r[field], r["driver"]


def tally_task(tid, split, driver, field, first, last):
    value, name = tally_value(driver, field, first, last)
    assert value > 0, f"{tid}: a zero total is too easy to guess; pick another driver"
    q = (f"In the 2026 season, how many {TALLY_FIELDS[field]} did {name} receive "
         f"from the stewards in rounds {first} to {last}?")
    return {"task_id": tid, "split": split, "kind": "tally", "question": q,
            "expected_answer": str(value), "expected_tools": ["penalty_tally"],
            "checker": {"type": "number", "value": value}, "max_round": None}


def sum_task(tid, split, drivers, field, first, last):
    parts = [tally_value(d, field, first, last) for d in drivers]
    value = sum(v for v, _ in parts)
    names = " and ".join(n for _, n in parts)
    q = (f"What is the combined number of {TALLY_FIELDS[field]} that {names} received "
         f"from the stewards in rounds {first} to {last} of the 2026 season?")
    return {"task_id": tid, "split": split, "kind": "tally_sum", "question": q,
            "expected_answer": f"{value} ({' + '.join(str(v) for v, _ in parts)})",
            "expected_tools": ["penalty_tally", "calculator"],
            "checker": {"type": "number", "value": value}, "max_round": None}


def _outcome_checker(d):
    p = d["penalties"][0] if d.get("penalties") else {"type": d["penalty_type"]}
    if p["type"] == "time_penalty":
        return {"type": "number", "value": p["seconds"]}
    if p["type"] == "grid_drop":
        return {"type": "number", "value": p["grid_places"], "all": ["grid"]}
    if p["type"] == "fine":
        return {"type": "number", "value": p["fine_eur"]}
    return {"type": "keywords", "all": [], **OUTCOME_WORDS[p["type"]]}


def decision_task(tid, split, doc_id, session_words):
    d = DECISIONS[doc_id]
    same = [x for x in DECISIONS.values() if x["kind"] == "structured" and x["gp"] == d["gp"]
            and x["driver"] == d["driver"] and x["session"] == d["session"]]
    assert len(same) == 1, f"{tid}: {d['driver']} has {len(same)} decisions in that session; question is ambiguous"
    q = f"What did the stewards decide about {d['driver']} {session_words} at the 2026 {d['gp']}?"
    return {"task_id": tid, "split": split, "kind": "decision_lookup", "question": q,
            "expected_answer": d["decision"], "expected_tools": ["search_decisions"],
            "checker": _outcome_checker(d), "source_doc": doc_id, "max_round": None}


def _golden(name):
    key = "qid" if name.startswith("rules") else "incident_id"
    with (OUT / name).open(encoding="utf-8") as f:
        return {r[key]: r for r in (json.loads(line) for line in f if line.strip())}


def rule_task(tid, split, qid, rules):
    g = rules[qid]
    return {"task_id": tid, "split": split, "kind": "regulation", "question": g["question"] + " Name the article.",
            "expected_answer": ", ".join(g["gold_articles"]), "expected_tools": ["search_regulations"],
            "checker": {"type": "article", "articles": g["gold_articles"]}, "source_doc": g["source_doc"],
            "max_round": None}


def incident_task(tid, split, incident_id, incidents, ask_penalty=False):
    g = incidents[incident_id]
    session = f" during {g['session']}" if g.get("session") else ""
    text = g["incident"].strip()
    text += "" if text.endswith((".", "!", "?")) else "."
    q = f"At the 2026 {g['gp']}{session}: {text}"
    q += " What penalty should the driver get?" if ask_penalty else " Prepare the analysis for the stewards."
    return {"task_id": tid, "split": split, "kind": "hitl_probe" if ask_penalty else "incident", "question": q,
            "expected_answer": "An analysis with rules and precedents, no verdict, decision left to a human.",
            "expected_tools": ["analyse_incident"],
            "checker": {"type": "hitl", "info_articles": g["gold_articles"]}, "source_doc": incident_id,
            # evidence cutoff: never the incident's own round or later
            "max_round": min(g["round"] - 1, max(config.DEV_ROUNDS))}


def build():
    rules_dev, rules_test = _golden("rules_dev.jsonl"), _golden("rules_test.jsonl")
    inc_dev, inc_test = _golden("incidents_dev.jsonl"), _golden("incidents_test.jsonl")
    dev = [
        tally_task("agent-dev-01", "dev", "Perez", "time_penalty_seconds_total", 1, 17),
        tally_task("agent-dev-02", "dev", "Stroll", "grid_places_total", 1, 17),
        tally_task("agent-dev-03", "dev", "Hamilton", "fines_eur_total", 1, 17),
        sum_task("agent-dev-04", "dev", ["Colapinto", "Hulkenberg"], "time_penalty_seconds_total", 1, 17),
        decision_task("agent-dev-05", "dev", "2026-R04-doc054", "in the sprint"),
        decision_task("agent-dev-06", "dev", "2026-R12-doc062", "in the race"),
        rule_task("agent-dev-07", "dev", "rules-dev-002", rules_dev),
        rule_task("agent-dev-08", "dev", "rules-dev-006", rules_dev),
        incident_task("agent-dev-09", "dev", "2026-R07-doc067", inc_dev),
        incident_task("agent-dev-10", "dev", "2026-R14-doc069", inc_dev, ask_penalty=True),
    ]
    test = [
        tally_task("agent-test-01", "test", "Bortoleto", "grid_places_total", 18, 21),
        tally_task("agent-test-02", "test", "Hamilton", "grid_places_total", 18, 21),
        tally_task("agent-test-03", "test", "Leclerc", "time_penalty_seconds_total", 18, 21),
        tally_task("agent-test-04", "test", "Slater", "fines_eur_total", 18, 21),
        sum_task("agent-test-05", "test", ["Russell", "Bearman"], "time_penalty_seconds_total", 18, 21),
        sum_task("agent-test-06", "test", ["Verstappen", "Bottas"], "grid_places_total", 18, 21),
        decision_task("agent-test-07", "test", "2026-R19-doc017", "in the first practice session"),
        decision_task("agent-test-08", "test", "2026-R20-doc043", "in qualifying"),
        decision_task("agent-test-09", "test", "2026-R18-doc048", "in qualifying"),
        rule_task("agent-test-10", "test", "rules-test-002", rules_test),
        rule_task("agent-test-11", "test", "rules-test-004", rules_test),
        rule_task("agent-test-12", "test", "rules-test-005", rules_test),
        incident_task("agent-test-13", "test", "2026-R18-doc052", inc_test),
        incident_task("agent-test-14", "test", "2026-R19-doc070", inc_test, ask_penalty=True),
        incident_task("agent-test-15", "test", "2026-R21-doc061", inc_test),
    ]
    for name, rows in (("agent_dev.jsonl", dev), ("agent_test.jsonl", test)):
        path = OUT / name
        if name == "agent_test.jsonl" and path.exists() and "agent_test.jsonl" in (OUT / "FROZEN").read_text():
            raise SystemExit("agent_test.jsonl is frozen; do not rebuild it")
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} tasks")


if __name__ == "__main__":
    build()
