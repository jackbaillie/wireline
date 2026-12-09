#!/usr/bin/env python3
"""Search X through your Grok Bot and print the posts it found (JSON on stdout).

    python3 scripts/grok_x_search.py "local-first sync engines" --since-hours 48 --max-posts 10
    python3 scripts/grok_x_search.py "..." --ingest        # also store the posts as items
    python3 scripts/grok_x_search.py --wait-only x-search-20261203-101500-a1b2c3   # read an earlier run

Sends exactly one webhook POST (each run uses your Grok allowance; it is never retried), then
polls the results repo (GROK_RESULTS_REPO) for ``x-search/<request_id>.json``. A run usually
takes a few minutes. Progress goes to stderr. Exit 1 on failure. See docs/grok-bot.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from intel.envfile import load_settings

    load_settings(STACK_ROOT)
    from intel import grok_bot, paths, results_repo

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", default="", help="what to search X for")
    parser.add_argument("--since-hours", type=int, help="only posts from the last N hours")
    parser.add_argument("--max-posts", type=int, help="return at most N posts")
    parser.add_argument("--wait", type=float, default=900,
                        help="seconds to wait for the result (default %(default)s)")
    parser.add_argument("--wait-only", metavar="REQUEST_ID",
                        help="send nothing; read the result of an earlier request")
    parser.add_argument("--ingest", action="store_true",
                        help="store the returned posts as items (scored on the next run)")
    parser.add_argument("--db", type=Path, default=paths.db_path(),
                        help="store used by --ingest")
    args = parser.parse_args(argv)

    try:
        # Check everything needed to read the result before spending a run on it.
        repo = results_repo.require()
        ref = results_repo.branch()
        if args.wait_only:
            request_id = args.wait_only
        else:
            request_id = grok_bot.new_request_id()
            body = grok_bot.build_body(request_id, args.query, since_hours=args.since_hours,
                                       max_posts=args.max_posts)
            print(f"[grok] sending {request_id}", file=sys.stderr, flush=True)
            run_id = grok_bot.send(body)
            print(f"[grok] sent {request_id} (run {run_id or '?'}); waiting up to "
                  f"{int(args.wait)}s", file=sys.stderr, flush=True)
        result = grok_bot.wait_for_result(request_id, repo=repo, ref=ref, timeout=args.wait)
    except (grok_bot.GrokBotError, results_repo.ResultsRepoError, ValueError) as exc:
        print(f"[grok] failed: {exc}", file=sys.stderr)
        if getattr(exc, "may_have_started", False):
            print(f"[grok] the run may have started anyway; check with --wait-only {request_id} "
                  "before searching again", file=sys.stderr)
        return 1
    if args.ingest:
        from intel.store import ItemStore

        store = ItemStore(args.db)
        try:
            new = grok_bot.ingest_posts(store, result)
        finally:
            store.close()
        print(f"[grok] stored {new} new post(s) of {len(result['posts'])}", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
