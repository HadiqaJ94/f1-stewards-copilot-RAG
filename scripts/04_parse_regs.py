"""Tasks D8 to D11: parse the rulebooks and check that every cited article resolves."""
import collections
import json

from f1copilot import config, parse_regs
from f1copilot.link import parents
from f1copilot.schemas import StewardsDecision

if __name__ == "__main__":
    articles = parse_regs.parse_all()
    ids = [a.article_id for a in articles]
    dupes = [i for i, n in collections.Counter(ids).items() if n > 1]
    assert not dupes, f"duplicate article ids: {dupes[:10]}"
    parse_regs.write_jsonl(articles, config.PROCESSED / "regulations.jsonl")

    known = set(ids)
    decisions = [StewardsDecision.model_validate_json(l)
                 for l in (config.PROCESSED / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    cited = collections.Counter(a for d in decisions for a in d.cited_articles)
    resolved = {a: next((p for p in parents(a) if p in known), None) for a in cited}
    ok = sum(n for a, n in cited.items() if resolved[a])
    print(f"\n{len(articles)} articles; cited mentions resolved: {ok}/{sum(cited.values())} "
          f"({ok / sum(cited.values()):.1%})")
    missing = sorted(((a, n) for a, n in cited.items() if not resolved[a]), key=lambda x: -x[1])
    (config.PROCESSED / "link_coverage.json").write_text(json.dumps({
        "resolved_mentions": ok, "total_mentions": sum(cited.values()),
        "resolved_to": {a: r for a, r in resolved.items() if r and r != a},
        "unresolved": missing}, indent=1), encoding="utf-8")
    print("unresolved:", missing)
