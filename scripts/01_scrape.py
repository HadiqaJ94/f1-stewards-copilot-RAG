"""Task D1: list every 2026 FIA F1 document into data/manifest.csv."""
from f1copilot import scrape

if __name__ == "__main__":
    rows = scrape.merge(scrape.read_manifest(), scrape.list_documents())
    scrape.write_manifest(rows)
    corpus = [r for r in rows if r.in_corpus]
    missing_round = sorted({r.gp for r in rows if r.round is None})
    print(f"\n{len(rows)} documents, {len(corpus)} in corpus "
          f"({sum(r.doc_type == 'decision' for r in corpus)} decision, "
          f"{sum(r.doc_type == 'offence' for r in corpus)} offence, "
          f"{sum(r.doc_type == 'infringement' for r in corpus)} infringement)")
    if missing_round:
        print("WARNING: no round found for", missing_round, "- add them to GP_ALIASES")
