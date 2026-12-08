"""Tasks G1 to G3: build the rule-retrieval golden set and the human review sheet.

Refuses to overwrite the test file once it is frozen (data/golden/FROZEN exists).
"""
import collections
import csv
import json

from f1copilot import config, golden, llm
from f1copilot.schemas import StewardsDecision

if __name__ == "__main__":
    if (config.GOLDEN / "FROZEN").exists():
        raise SystemExit("golden set is frozen (data/golden/FROZEN); delete that file only if the team agrees")
    decisions = [StewardsDecision.model_validate_json(l)
                 for l in (config.PROCESSED / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    items = golden.build(decisions)
    arts = {json.loads(l)["article_id"]: json.loads(l)
            for l in (config.PROCESSED / "regulations.jsonl").read_text(encoding="utf-8").splitlines()}
    for split in ("dev", "test"):
        part = [q for q in items if q.split == split]
        with (config.GOLDEN / f"rules_{split}.jsonl").open("w", encoding="utf-8") as f:
            for q in part:
                f.write(q.model_dump_json() + "\n")
        rules = collections.Counter(a for q in part for a in q.gold_articles)
        print(f"{split}: {len(part)} questions, {sum(q.leak for q in part)} flagged as leaking, "
              f"{len(rules)} distinct gold articles")
    with (config.GOLDEN / "review_rules.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "split", "question", "stewards_fact", "gold_articles", "gold_article_text",
                    "leak_flag", "review (ok / fixed / dropped)", "reviewer", "note"])
        for q in items:
            text = " | ".join(f"{a}: {arts[a]['text'][:160]}" for a in q.gold_articles)
            w.writerow([q.qid, q.split, q.question, q.fact, " ".join(q.gold_articles), text,
                        "LEAK" if q.leak else "", "", "", ""])
    llm.cost.report("golden set")
