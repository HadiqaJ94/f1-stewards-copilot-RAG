"""Tasks D4 to D7: parse every downloaded stewards' document into data/processed/decisions.jsonl."""
import collections
import csv

from f1copilot import config
from f1copilot.parse_decisions import is_complete, parse
from f1copilot.scrape import decision_path, read_manifest

if __name__ == "__main__":
    rows = [r for r in read_manifest() if r.in_corpus and decision_path(r).exists()]
    out, failures = [], []
    for r in rows:
        try:
            d = parse(r)
        except Exception as e:
            failures.append((r.filename, f"error: {e}"))
            continue
        out.append(d)
        if not is_complete(d):
            failures.append((r.filename, f"incomplete: kind={d.kind} session={d.session!r} penalty={d.penalty_type} decision={d.decision[:80]!r}"))
    path = config.PROCESSED / "decisions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for d in out:
            f.write(d.model_dump_json() + "\n")
    with (config.PROCESSED / "parse_failures.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("filename", "problem"), *failures])
    ok = len(out) - sum(1 for _, p in failures if p.startswith("incomplete"))
    print(f"{len(rows)} documents, {ok} complete ({ok / max(1, len(rows)):.1%}), {len(failures)} problems")
    print("kinds:", dict(collections.Counter(d.kind for d in out)))
    print("penalties:", dict(collections.Counter(d.penalty_type for d in out).most_common()))
    cited = [d for d in out if d.kind == "structured"]
    print(f"structured docs with >=1 cited article: {sum(bool(d.cited_articles) for d in cited)}/{len(cited)}")
