"""Keep downloading the corpus until every document is in, waiting out fia.com rate limits.

fia.com answers HTTP 429 after roughly 100 to 200 requests and lifts the block after
about an hour. This script resumes the normal downloader in rounds, waiting between
rounds. Waits are measured on the wall clock in short steps, so a computer that goes
to sleep resumes correctly instead of stalling.

    uv run python -u scripts/02b_download_until_done.py [--wait-min 15] [--max-hours 6]
"""

import argparse
import time

from f1copilot import scrape


def missing(rows):
    return [r for r in rows if r.in_corpus and not scrape.decision_path(r).exists()]


def wait_minutes(minutes: float) -> None:
    end = time.time() + minutes * 60
    while time.time() < end:
        time.sleep(min(30, max(1, end - time.time())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-min", type=float, default=15)
    ap.add_argument("--max-hours", type=float, default=6)
    args = ap.parse_args()

    scrape.DELAY_S = 5.0   # slower than the default to stay under the limit longer
    deadline = time.time() + args.max_hours * 3600
    round_no = 0
    while True:
        rows = scrape.read_manifest()
        todo = missing(rows)
        print(f"[{time.strftime('%H:%M')}] {len(todo)} documents left")
        if not todo:
            scrape.download_decisions(rows)   # fills any missing sha256 from local files
            scrape.write_manifest(rows)
            print("all documents downloaded")
            break
        if time.time() > deadline:
            print(f"gave up after {args.max_hours} hours with {len(todo)} left")
            break
        round_no += 1
        failures = scrape.download_decisions(rows)
        scrape.write_manifest(rows)
        left = len(missing(rows))
        print(f"[{time.strftime('%H:%M')}] round {round_no}: {left} left, {len(failures)} problems")
        for f in failures:
            print("  ", f)
        if left and any("429" in f for f in failures):
            print(f"  rate limited, waiting {args.wait_min} minutes")
            wait_minutes(args.wait_min)
        elif left:
            break   # failures that are not rate limits: stop and show them
