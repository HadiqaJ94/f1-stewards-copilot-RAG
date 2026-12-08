"""Task G3: build the human review sheet for the rule-retrieval golden set (at most 40 items).

Reads the generated candidates in data/golden/rules_{test,dev}.jsonl (no LLM call) and keeps
a small, clean, varied subset for two people to review:

  * 30 held-out test items (rounds 18-21): the only items used for the final score
  * 10 dev items (rounds 1-17): tuning and few-shot examples; never taken from the test rounds

Cleaning rules, applied before selection:
  * questions are reworded to the human-in-the-loop framing ("Which rule may apply when ...?"),
    never "What happens if ...?", which invites predicting a penalty
  * ISC-12.2.1 (the ISC's generic list of breaches) is removed from the gold answers when a
    specific article is also cited; items whose only gold is ISC-12.2.1 are skipped
  * duplicate questions are removed, and a dev question identical to a test question is skipped
  * at most 2 test items (1 dev item) per gold answer, spread over rounds, sessions and outcomes
  * items with a thin fact and no stewards' reason are skipped

Reviewers fill: review (ok / fixed / dropped), reviewer, corrected_question,
corrected_gold_articles, note. Reviews already typed into the sheet are kept (by qid).
"""
import collections
import csv
import json
import re

from f1copilot import config

LIMITS = {"test": 30, "dev": 10}
PER_GOLD = {"test": 2, "dev": 1}
GENERIC = "ISC-12.2.1"
REVIEW_COLS = ["review", "reviewer", "corrected_question", "corrected_gold_articles", "note"]


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def reframe(question: str) -> str:
    """Ask which rule may apply, not what the outcome is (human-in-the-loop rule)."""
    q = question.strip()
    q = re.sub(r"^What happens (if|when)\b", r"Which rule may apply \1", q, flags=re.I)
    q = re.sub(r"^What rule applies\b", "Which rule may apply", q, flags=re.I)
    q = re.sub(r"^Which rule applies\b", "Which rule may apply", q, flags=re.I)
    q = re.sub(r"\bwhat (?:is|are) the (?:penalty|penalties|consequences?)\b.*$", "", q, flags=re.I).strip()
    return q[0].upper() + q[1:] if q else q


def clean_gold(gold):
    specific = [a for a in gold if a != GENERIC]
    return specific if specific else []


_STOP = {"which", "rule", "may", "apply", "if", "when", "a", "an", "the", "during", "to", "of", "in", "and", "on", "is", "while"}


def similar(a: str, b: str, threshold: float = 0.5) -> bool:
    """Word-overlap (Jaccard) between two questions, ignoring the shared question frame."""
    wa = set(re.findall(r"[a-z]+", a)) - _STOP
    wb = set(re.findall(r"[a-z]+", b)) - _STOP
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= threshold


def previous_reviews(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        kept = {c: r.get(c, "") for c in REVIEW_COLS}
        kept["review"] = r.get("review") or r.get("review (ok / fixed / dropped)") or ""
        if any(kept.values()):
            out[r["qid"]] = kept
    return out


def select(items, split, decisions, taken_questions, avoid_like=()):
    """Greedy, deterministic selection favouring variety of gold answer, round, session and outcome."""
    pool = []
    for q in items:
        gold = clean_gold(q["gold_articles"])
        d = decisions.get(q["source_doc"], {})
        question = reframe(q["question"])
        key = question.lower()
        if not gold or q.get("leak") or key in taken_questions:
            continue
        if len(q["fact"]) < 40 and not d.get("reason"):
            continue
        pool.append({**q, "question_v2": question, "gold_v2": gold, "key": key,
                     "richness": len(q["fact"]) + min(len(d.get("reason", "")), 400)})
    # richest first, then pick round-robin across rules
    pool.sort(key=lambda q: (-q["richness"], q["qid"]))
    chosen, per_rule, per_round, per_session, seen = [], collections.Counter(), collections.Counter(), collections.Counter(), set()
    for pass_no in range(3):
        for q in pool:
            if len(chosen) >= LIMITS[split]:
                break
            rules = q["gold_v2"]
            if q["key"] in seen or any(per_rule[a] >= PER_GOLD[split] for a in rules):
                continue
            if any(similar(q["key"], c["key"]) for c in chosen) or any(similar(q["key"], k) for k in avoid_like):
                continue   # near-duplicate of a chosen question, or of a test question (keeps test held out)
            if pass_no == 0 and (any(per_rule[a] >= 1 for a in rules) or per_round[q["round"]] >= LIMITS[split] // 3):
                continue
            if pass_no == 1 and per_session[q.get("session")] >= LIMITS[split] // 2:
                continue
            chosen.append(q)
            seen.add(q["key"])
            for a in rules:
                per_rule[a] += 1
            per_round[q["round"]] += 1
            per_session[q.get("session")] += 1
    taken_questions.update(seen)
    return sorted(chosen, key=lambda q: q["qid"])


if __name__ == "__main__":
    decisions = {d["doc_id"]: d for d in load_jsonl(config.PROCESSED / "decisions.jsonl")}
    articles = {a["article_id"]: a for a in load_jsonl(config.PROCESSED / "regulations.jsonl")}
    out_path = config.GOLDEN / "review_rules.csv"
    kept = previous_reviews(out_path)

    taken = set()
    test = select(load_jsonl(config.GOLDEN / "rules_test.jsonl"), "test", decisions, taken)
    dev = select(load_jsonl(config.GOLDEN / "rules_dev.jsonl"), "dev", decisions, taken,
                 avoid_like=[q["key"] for q in test])

    rows = []
    for q in test + dev:
        d = decisions.get(q["source_doc"], {})
        removed = [a for a in q["gold_articles"] if a not in q["gold_v2"]]
        text = "\n\n".join(
            f'{a} ({articles[a].get("title", "")}):\n{articles[a]["text"]}' if a in articles else f"{a}: NOT FOUND"
            for a in q["gold_v2"])
        notes = []
        if removed:
            notes.append(f"removed generic {', '.join(removed)} from gold")
        if q["question_v2"] != q["question"].strip():
            notes.append("question reworded to 'Which rule may apply'")
        if len(q["gold_v2"]) > 1:
            notes.append("several gold articles: check each one applies")
        if len(q["fact"]) < 60:
            notes.append("thin fact: read the stewards' reason")
        row = {
            "qid": q["qid"],
            "split": q["split"],
            "use": "final score (held out)" if q["split"] == "test" else "tuning / few-shot example",
            "round": q["round"],
            "session": q.get("session") or "",
            "question": q["question_v2"],
            "gold_articles": " ".join(q["gold_v2"]),
            "gold_article_text": text,
            "stewards_fact": q["fact"],
            "stewards_reason": d.get("reason", ""),
            "stewards_cited": d.get("infringement", ""),
            "source_pdf": d.get("source_url", ""),
            "original_question": q["question"],
            "auto_notes": "\n".join(notes),
            **{c: "" for c in REVIEW_COLS},
        }
        row.update(kept.get(q["qid"], {}))
        rows.append(row)

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} rows: {len(test)} test + {len(dev)} dev -> {out_path}")
    for label, part in (("test", test), ("dev", dev)):
        print(f"  {label}: {len({' '.join(sorted(q['gold_v2'])) for q in part})} distinct gold answers, "
              f"rounds {dict(sorted(collections.Counter(q['round'] for q in part).items()))}")
        print(f"        sessions {dict(collections.Counter(q.get('session') for q in part))}")
        print(f"        outcomes {dict(collections.Counter(q['penalty_type'] for q in part))}")
