"""Task G6: write the dev and held-out incident sets.

dev  : 30 incidents from rounds 1-17, stratified by outcome type (for development runs)
test : every structured incident from rounds 18-21 (held out, scored once)
The stewards' decision is a hidden label: it is never shown to the agent.
"""
import collections
import json

from f1copilot import config
from f1copilot.incident_eval import build_incidents

if __name__ == "__main__":
    decisions = [json.loads(l) for l in (config.PROCESSED / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    for split, rounds, sample in (("dev", config.DEV_ROUNDS, 30), ("test", config.TEST_ROUNDS, None)):
        items = build_incidents(decisions, rounds, sample=sample)
        path = config.GOLDEN / f"incidents_{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        types = collections.Counter(it["stewards_outcome_type"] for it in items)
        print(f"{split}: {len(items)} incidents -> {path.name}; outcomes {dict(types)}")
