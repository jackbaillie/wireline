#!/usr/bin/env python3
"""Daily web research: neutral topics, then one sandboxed agent turn, findings stored as items
(``intel.web_research``).

    python3 scripts/research.py --dry-run   # print gate, budget, models, CLI and tools; no calls
    python3 scripts/research.py             # today's run, unless it succeeded or failed twice
    python3 scripts/research.py --force     # run again today

Skips with one line when research is off, no tool-capable agent CLI or analysis model is
configured, the CLI fails its sandbox self-test (run automatically when none is cached for the
installed CLI version), another run holds the lock, or today's run already succeeded or failed twice. Exit 1 only when an attempt ran and failed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


def main(argv: list[str] | None = None) -> int:
    load_settings(STACK_ROOT)
    from intel import paths, web_research
    from intel.enrich.x_enrich import fetch_article
    from intel.store import ItemStore

    clean = web_research.printable
    state_dir = paths.state_dir()
    ap = argparse.ArgumentParser(description="Daily web research with a sandboxed agent CLI.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print gate, budget, models, CLI and tools only")
    ap.add_argument("--force", action="store_true",
                    help="run even if today's run succeeded or failed twice")
    ap.add_argument("--db", type=Path, default=paths.db_path())
    ap.add_argument("--state", type=Path, default=state_dir / web_research.STATE_FILE)
    ap.add_argument("--configs", type=Path, default=STACK_ROOT / "configs")
    ap.add_argument("--max-tool-calls", type=int, help="override RESEARCH_MAX_TOOL_CALLS")
    ap.add_argument("--max-findings", type=int, help="override RESEARCH_MAX_FINDINGS")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch the findings' links")
    args = ap.parse_args(argv)

    s = web_research.settings()
    s = web_research.Settings(s.enabled, args.max_tool_calls or s.max_tool_calls,
                              args.max_findings or s.max_findings, s.timeout)
    if args.dry_run:
        web_research.run(None, state_path=args.state, configs=args.configs, s=s, dry_run=True)
        return 0
    store = None
    try:
        store = ItemStore(args.db)
        result = web_research.run(store, state_path=args.state, configs=args.configs,
                                  lock_path=state_dir / web_research.LOCK_FILE, s=s,
                                  force=args.force, fetch=None if args.no_fetch else fetch_article)
    finally:
        if store is not None:
            store.close()
    if result.status == "skipped":
        print(f"[research] skipped: {clean(result.reason)}", flush=True)
        return 0
    turn = result.turn
    stats = ""
    if turn is not None:
        tokens = (turn.prompt_tokens or 0) + (turn.completion_tokens or 0)
        stats = (f" ({turn.cli}, {len(turn.calls)} tool call(s), {tokens:,} tokens, "
                 f"{turn.duration_s:.0f}s)")
    if result.status == "failed":
        print(f"[research] failed{stats}: {clean(result.reason)}", file=sys.stderr, flush=True)
        return 1
    print(f"[research] created {len(result.created)} item(s), {result.existing} already stored, "
          f"{len(result.dropped)} dropped{stats}", flush=True)
    for item in result.created:
        print(f"  + {clean(item.title[:90])} ({clean(item.url)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
