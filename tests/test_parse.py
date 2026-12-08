"""Tests for citation linking (D6) and penalty parsing (D7), on wording taken from real 2026 documents."""

import pytest

from f1copilot.link import cited_articles, parents
from f1copilot.parse_decisions import extract_fields, parse_penalties

CITATIONS = [
    ("Alleged breach of Appendix L, Chapter IV Art 2(d) of the FIA International Sporting Code.", ["APL-IV-2d"]),
    ("Alleged breach of Appendix L, Chapter IV, Article 2b) of the FIA International Sporting Code.", ["APL-IV-2b"]),
    ("Breach of Appendix L Chapter IV Article 2 c) of the FIA International Sporting Code and Article B1.8.6 of the FIA F1 Regulations.",
     ["APL-IV-2c", "SR-B1.8.6"]),
    ("Breach of Appendix L Chapter IV Article 2c of the FIA International Sporting Code.", ["APL-IV-2c"]),
    ("Breach of Article B1.6.2 b) i) of the FIA F1 Regulations.", ["SR-B1.6.2"]),
    ("Breach\xa0of\xa0Article\xa0B1.6.3a\xa0of\xa0the\xa0FIA\xa0F1\xa0Regula tions.", ["SR-B1.6.3"]),
    ("Breach of Article C5.3.2 of the FIA F1 Regulations.", ["TR-C5.3.2"]),
    ("Alleged breach of Appendix H, Article 2.4.5 b) of the International Sporting Code.", ["APH-2.4.5"]),
    ("Breach of Article 12.2.1.i of the FIA International Sporting Code in combination with Item 14.1", ["ISC-12.2.1"]),
]


@pytest.mark.parametrize("text,expected", CITATIONS)
def test_cited_articles(text, expected):
    assert cited_articles(text) == expected


def test_parents():
    assert parents("SR-B1.6.2") == ["SR-B1.6.2", "SR-B1.6", "SR-B1"]
    assert parents("APL-IV-2d") == ["APL-IV-2d", "APL-IV-2"]


PENALTIES = [
    ("No further action.", "no_further_action", {}),
    ("No penalty is applied.", "no_further_action", {}),
    ("Driver: Warning.", "warning", {}),
    ("Driver: Reprimand (Driving).", "reprimand", {}),
    ("10\xa0second\xa0time\xa0penalty.", "time_penalty", {"seconds": 10}),
    ("5 second time penalty imposed after the Race.", "time_penalty", {"seconds": 5}),
    ("The Competitor (BWT Alpine F1 Team) is fined €5.000.", "fine", {"fine_eur": 5000}),
    ("The Competitor (Mercedes-AMG Petronas F1 Team) is fined €7,500.", "fine", {"fine_eur": 7500}),
    ("Stop and Go Penalty", "stop_go", {}),
    ("Drive through penalty imposed after the Race.", "drive_through", {}),
    ("Required to start the Race from the pit lane under Article B", "pit_lane_start", {}),
    ("Car 5 is disqualified from the Sprint classifications.", "disqualification", {}),
    ("Deletion of the lap times shown in accordance with Article 12.4.1.e", "lap_time_deleted", {}),
    ("Drop of 3 grid positions at the driver's next Race.", "grid_drop", {"grid_places": 3}),
]


@pytest.mark.parametrize("decision,ptype,extra", PENALTIES)
def test_parse_penalties(decision, ptype, extra):
    penalties, _ = parse_penalties(decision)
    match = [p for p in penalties if p.type == ptype]
    assert match, f"{ptype} not found in {penalties}"
    for k, v in extra.items():
        assert getattr(match[0], k) == v


def test_extract_fields_multiline():
    text = """The Stewards, having received a report from the Race Director, have considered the following
matter and determine the following:
No / Driver 10 - Pierre Gasly
Competitor BWT Alpine F1 Team
Time 15:34
Session Race
Fact Contact occurred between Car 10 and Car 31 at Turn 3.
Infringement Alleged breach of Appendix L, Chapter IV Art 2(d) of the FIA International Sporting
Code.
Decision No further action
Reason The Stewards reviewed video and in-car evidence.
Car 10 moved to overtake.
Competitors are reminded that they have the right to appeal"""
    f = extract_fields(text)
    assert f["No / Driver"] == "10 - Pierre Gasly"
    assert f["Session"] == "Race"
    assert f["Infringement"].endswith("Sporting Code.")
    assert f["Reason"] == "The Stewards reviewed video and in-car evidence. Car 10 moved to overtake."
