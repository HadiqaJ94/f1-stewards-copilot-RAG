"""Tasks D2 and D3: download corpus documents and the pinned rulebooks (resumable)."""
from f1copilot import scrape

if __name__ == "__main__":
    print("Rulebooks:")
    scrape.download_regulations()
    rows = scrape.read_manifest()
    print(f"Stewards' documents ({sum(r.in_corpus for r in rows)}):")
    failures = scrape.download_decisions(rows)
    scrape.write_manifest(rows)
    print(f"done, {len(failures)} failures")
    for f in failures:
        print("  FAILED", f)
