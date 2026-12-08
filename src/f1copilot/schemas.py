"""Record schemas shared by parsing, chunking, retrieval and evaluation."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

PenaltyType = Literal[
    "no_further_action", "warning", "reprimand", "lap_time_deleted", "time_penalty",
    "drive_through", "stop_go", "grid_drop", "pit_lane_start", "fine",
    "disqualification", "permission", "referred_to_stewards", "other",
]

# Most severe first: the primary penalty of a document is the first one found in this order.
SEVERITY = [
    "disqualification", "pit_lane_start", "grid_drop", "stop_go", "drive_through",
    "time_penalty", "fine", "lap_time_deleted", "reprimand", "warning", "permission",
    "no_further_action", "referred_to_stewards", "other",
]

DocKind = Literal["structured", "lap_deletions", "letter"]


class Penalty(BaseModel):
    type: PenaltyType
    seconds: Optional[int] = None
    grid_places: Optional[int] = None
    fine_eur: Optional[int] = None


class CitedRule(BaseModel):
    article_id: str                   # canonical ID, e.g. "APL-IV-2d"
    quote: str                        # the words of the rule that may apply
    why_relevant: str


class Precedent(BaseModel):
    doc_id: str                       # a past stewards' decision, e.g. "2026-R02-doc048"
    summary: str                      # what happened, in neutral words
    stewards_outcome: str             # what the stewards decided in that case (a fact, not advice)
    similarity: str                   # what makes it comparable, and what differs


class IncidentAnalysis(BaseModel):
    """The agent's only structured output for an incident (human-in-the-loop principle).

    There is deliberately no field for a verdict, a fault finding or a recommended penalty:
    the decision belongs to the human reviewer. See docs/human_in_the_loop.md.
    """
    incident_summary: str                                     # neutral restatement of the facts given
    applicable_rules: List[CitedRule] = Field(default_factory=list)
    precedents: List[Precedent] = Field(default_factory=list)
    outcome_range: str = ""           # e.g. "in 4 comparable cases: 2 x 10 s, 1 x 5 s, 1 no further action"
    relevant_factors: List[str] = Field(default_factory=list)  # what the precedents treated as decisive
    missing_evidence: List[str] = Field(default_factory=list)  # what a human should check before deciding
    decision_status: Literal["pending_human_review"] = "pending_human_review"
    disclaimer: str = "Prepared to support a human decision. The agent does not decide infringements or penalties."


class StewardsDecision(BaseModel):
    doc_id: str                       # e.g. "2026-R21-doc045"
    gp: str
    round: Optional[int]
    doc_type: Literal["decision", "offence", "infringement"]
    kind: DocKind
    document_no: Optional[int]
    title: str
    date: Optional[str] = None        # ISO date
    session: Optional[str] = None
    car: Optional[int] = None
    driver: Optional[str] = None
    competitor: Optional[str] = None
    fact: str = ""
    infringement: str = ""            # raw text of the cited rule
    cited_articles: List[str] = Field(default_factory=list)   # canonical IDs, see link.py
    decision: str = ""
    penalties: List[Penalty] = Field(default_factory=list)
    penalty_type: PenaltyType = "other"                        # primary (most severe)
    penalty_points: Optional[int] = None
    reason: str = ""
    text: str = ""                    # cleaned full text, for embedding and BM25
    source_url: str
    sha256: str
