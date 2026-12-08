"""Tasks G1 to G3: the rule-retrieval golden set, built from the stewards' own citations.

Each stewards' decision states the rule it applied. The decision's Fact is rewritten by the
model into a neutral incident question that names no rule, article, car or driver; the gold
answer is the cited article. Split by round: dev = 1-17 (tuning), test = 18-21 (held out,
scored once). Every item is checked for leaks automatically, then reviewed by two people
using data/golden/review_rules.csv.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from f1copilot import config, llm
from f1copilot.link import parents
from f1copilot.schemas import StewardsDecision

CAP_PER_RULE = {"dev": 6, "test": 4}   # keep track limits and pit-lane speeding from dominating
SEED = 2026

LEAK = re.compile(
    r"\b(article|appendix|art\.|regulations?|sporting code|isc)\b|\b[BC]\d+(\.\d+)+|\b\d+\.\d+\.\d+"
    r"|\bcar\s*#?\d+|\b(?:car|no\.?)\s+\d{1,2}\b", re.I)


class GoldQuestion(BaseModel):
    qid: str
    split: str                      # dev or test
    round: int
    source_doc: str
    question: str
    gold_articles: List[str]        # resolved regulation article IDs
    cited_raw: List[str]
    session: Optional[str] = None
    fact: str
    penalty_type: str
    review: str = "auto"            # auto, ok, fixed, dropped (set by the human reviewers)
    leak: bool = False


class Rewrite(BaseModel):
    question: str = Field(description="One neutral question about the incident")


REWRITE_SYSTEM = (
    "You turn a Formula 1 stewards' finding into a question someone would ask a rules assistant, "
    "for example 'Which rule applies when a driver ...?' or 'What rule is breached if a team ...?'. "
    "Describe the incident in plain words. Do NOT mention any article, appendix, regulation name, "
    "rule number, car number, driver name or team name, and do not mention the penalty. One sentence."
)


def _known_articles() -> set:
    path = config.PROCESSED / "regulations.jsonl"
    return {json.loads(l)["article_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def resolve(cited: List[str], known: set) -> List[str]:
    out = []
    for a in cited:
        hit = next((p for p in parents(a) if p in known), None)
        if hit and hit not in out:
            out.append(hit)
    return out


def sample(decisions: List[StewardsDecision], known: set) -> Dict[str, List[StewardsDecision]]:
    rng = random.Random(SEED)
    picked: Dict[str, List[StewardsDecision]] = {"dev": [], "test": []}
    for split, rounds in (("dev", config.DEV_ROUNDS), ("test", config.TEST_ROUNDS)):
        groups: Dict[tuple, List[StewardsDecision]] = defaultdict(list)
        for d in decisions:
            if d.kind != "structured" or d.round not in rounds or not d.fact:
                continue
            gold = tuple(resolve(d.cited_articles, known))
            if gold:
                groups[gold].append(d)
        for gold, ds in sorted(groups.items()):
            seen_facts, chosen = set(), []
            for d in rng.sample(ds, len(ds)):
                key = re.sub(r"\d+", "#", d.fact.lower())[:70]   # near-identical facts count once
                if key not in seen_facts:
                    seen_facts.add(key)
                    chosen.append(d)
                if len(chosen) == CAP_PER_RULE[split]:
                    break
            picked[split].extend(chosen)
    return picked


def rewrite(d: StewardsDecision) -> str:
    msg = [{"role": "system", "content": REWRITE_SYSTEM},
           {"role": "user", "content": f"Session: {d.session}\nFinding: {d.fact}"}]
    return llm.chat(msg, response_format=Rewrite, temperature=0.0).choices[0].message.parsed.question.strip()


def build(decisions: List[StewardsDecision]) -> List[GoldQuestion]:
    known = _known_articles()
    out: List[GoldQuestion] = []
    for split, ds in sample(decisions, known).items():
        for i, d in enumerate(sorted(ds, key=lambda x: x.doc_id), start=1):
            q = rewrite(d)
            if LEAK.search(q):                 # one retry with a stricter reminder
                q2 = rewrite(d.model_copy(update={"fact": d.fact + " (Remember: no rule numbers, names or car numbers.)"}))
                q = q2 if not LEAK.search(q2) else q
            out.append(GoldQuestion(
                qid=f"rules-{split}-{i:03d}", split=split, round=d.round, source_doc=d.doc_id, question=q,
                gold_articles=resolve(d.cited_articles, known), cited_raw=d.cited_articles,
                session=d.session, fact=d.fact, penalty_type=d.penalty_type, leak=bool(LEAK.search(q))))
    return out


def load(split: str) -> List[GoldQuestion]:
    path = config.GOLDEN / f"rules_{split}.jsonl"
    items = [GoldQuestion.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in items if q.review != "dropped" and not q.leak]
