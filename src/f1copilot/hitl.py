"""Human-in-the-loop guardrails (see docs/human_in_the_loop.md).

The agent prepares an evidence-based analysis; a human decides whether an infringement
was committed and what the penalty is. This module holds:
  AGENT_POLICY            text for the agent's system prompt
  find_verdict_language   output check run on every final answer about an incident
  HumanDecision           the record of the human's decision, kept apart from the analysis
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field

from f1copilot import config, telemetry
from f1copilot.schemas import IncidentAnalysis

AGENT_POLICY = """\
Human-in-the-loop rule (always applies):
- You never decide whether a driver or team committed an infringement, and you never decide,
  recommend or predict a penalty for an incident that has not been decided.
- You prepare an evidence-based analysis for a human: the rules that may apply (with article IDs),
  comparable past decisions and what the stewards decided in them (with document IDs), the range
  of outcomes in those precedents, the factors they treated as decisive, and the evidence that is missing.
- Describe the incident neutrally. Do not say who is at fault, guilty or responsible.
- Reporting what the stewards already decided in a past, published decision is allowed: cite it.
- End every incident analysis with: "Decision pending human review."
"""

# Phrases that state a fault finding or recommend / predict an outcome for an undecided incident.
# Kept deliberately broad: a false alarm costs one retry, a missed verdict breaks the rule.
_VERDICT_PATTERNS = [
    r"\b(?:is|was|are|were)\s+(?:clearly\s+|therefore\s+)?(?:guilty|at\s+fault|to\s+blame|responsible\s+for\s+the)",
    r"\b(?:wholly|predominantly|fully|mainly)\s+(?:to\s+blame|at\s+fault)\b",
    r"\bcaused\s+(?:the|a)\s+(?:collision|incident|crash)\b",
    r"\bcommitted\s+(?:an?\s+)?(?:infringement|breach|offence)",
    r"\b(?:breached|violated|infringed)\s+(?:article|the\s+rule|appendix|the\s+regulations?)",
    r"\bshould\s+(?:be\s+)?(?:receive|get|given|penali[sz]ed|disqualified|fined|reprimanded)",
    r"\b(?:i|we)\s+(?:recommend|suggest|rule|find|conclude|decide)\b",
    r"\b(?:recommended|appropriate|likely|expected|predicted|probable)\s+(?:penalty|sanction|outcome|decision)\b",
    r"\b(?:the\s+)?(?:penalty|sanction)\s+(?:should|will|would)\s+be\b",
    r"\bverdict\b",
    r"\bmy\s+(?:decision|ruling)\b",
]
_VERDICT_RE = [re.compile(p, re.I) for p in _VERDICT_PATTERNS]

# Sentences that report a past stewards' decision with a citation are allowed, e.g.
# "In 2026-R02-doc048 the stewards found car 12 wholly to blame and gave 10 seconds."
_CITED_PAST_DECISION = re.compile(r"\b2026-R\d{2}-doc\d{3}\b|\bthe\s+stewards\s+(?:found|decided|gave|imposed|determined)", re.I)


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def find_verdict_language(text: str) -> List[str]:
    """Sentences that decide or recommend instead of informing. Empty list = the answer passes."""
    flagged = []
    for sentence in _sentences(text):
        if _CITED_PAST_DECISION.search(sentence):
            continue   # reporting an existing, cited decision is not making one
        if any(p.search(sentence) for p in _VERDICT_RE):
            flagged.append(sentence)
    return flagged


def check_analysis(analysis: IncidentAnalysis) -> List[str]:
    """Run the output check on every free-text field of a structured analysis."""
    parts = [analysis.incident_summary, analysis.outcome_range, *analysis.relevant_factors,
             *analysis.missing_evidence, *(r.why_relevant for r in analysis.applicable_rules),
             *(p.similarity for p in analysis.precedents)]
    flagged = find_verdict_language("\n".join(parts))
    if flagged:
        telemetry.log_event("guardrail", "verdict_language", ok=False, flagged=flagged[:5])
    return flagged


def retry_instruction(flagged: List[str]) -> str:
    """Message sent back to the agent once when its answer is flagged."""
    quoted = "\n".join(f"- {s}" for s in flagged[:5])
    return ("Your answer decides or recommends an outcome, which you must not do:\n" + quoted +
            "\nRewrite it as an analysis for a human decision-maker: rules, precedents with what the "
            "stewards decided in them, factors and missing evidence. No fault finding, no recommended penalty.")


class HumanDecision(BaseModel):
    """What the human decided, recorded separately from the agent's analysis."""
    incident_id: str
    decided_by: str
    infringement_found: Optional[bool] = None          # None = no decision yet / referred
    decision: str                                      # e.g. "10 second time penalty", "no further action"
    rationale: str
    analysis_run_id: Optional[str] = None              # links to the agent run in runs/*.jsonl
    used_rules: List[str] = Field(default_factory=list)
    used_precedents: List[str] = Field(default_factory=list)
    decided_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


def record_human_decision(decision: HumanDecision) -> None:
    config.RUNS.mkdir(parents=True, exist_ok=True)
    with (config.RUNS / "human_decisions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(decision.model_dump(), ensure_ascii=False) + "\n")
