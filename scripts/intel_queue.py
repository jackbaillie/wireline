#!/usr/bin/env python3
"""Render the unified Inbox result queue or reference shelf. READ-ONLY.

The command opens SQLite in ``mode=ro`` and prints the current filtered rows as Markdown or JSON.
It does not load ``.env`` or call an LLM.

    # current unread results:
    PYTHONPATH=src python3 scripts/intel_queue.py
    # every current learning result mentioning "mcp":
    PYTHONPATH=src python3 scripts/intel_queue.py --state all --category learning --contains mcp
    # the reference shelf for one topic:
    PYTHONPATH=src python3 scripts/intel_queue.py --reference --tag prompt-injection --format json
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query unified Inbox results or the reference shelf (read-only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--reference", action="store_true",
        help="query the reference shelf instead of unified Inbox results",
    )
    parser.add_argument("--scope", choices=("current", "archive", "all"), default="current")
    parser.add_argument(
        "--state", choices=("new", "seen", "dismissed", "all"), default="new",
        help="Inbox review state (default new; all disables this filter)",
    )
    parser.add_argument("--tag", help="filter by the primary source item's topic_tag")
    parser.add_argument("--destination", help="filter by suggested result destination")
    parser.add_argument("--category", help="filter by result category")
    parser.add_argument("--domain", help="filter by result domain")
    parser.add_argument("--since", help="only rows created/kept on or after this ISO date")
    parser.add_argument("--contains", help="case-insensitive result/source text search")
    parser.add_argument("--limit", type=int, default=50, help="max rows (default 50)")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    from intel import paths

    parser.add_argument("--db", default=str(paths.db_path()),
                        help="store (default INTEL_DB, else intel.sqlite3 in INTEL_STATE_DIR)")
    args = parser.parse_args()

    from intel import queue_view as qv
    from intel.store import ItemStore

    try:
        store = ItemStore(args.db, read_only=True)
    except sqlite3.OperationalError as exc:
        print(f"intel_queue: cannot open {args.db} read-only: {exc}", file=sys.stderr)
        return 1
    try:
        if args.reference:
            rows = qv.query_reference(
                store,
                tag=args.tag,
                since=args.since,
                contains=args.contains,
                limit=args.limit,
            )
        else:
            rows = qv.query_results(
                store,
                scope=args.scope,
                review_state=None if args.state == "all" else args.state,
                tag=args.tag,
                destination=args.destination,
                category=args.category,
                domain=args.domain,
                since=args.since,
                contains=args.contains,
                limit=args.limit,
            )
    except (sqlite3.OperationalError, ValueError) as exc:
        print(f"intel_queue: query failed ({exc})", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(qv.render_json(rows) if args.format == "json" else qv.render_md(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
