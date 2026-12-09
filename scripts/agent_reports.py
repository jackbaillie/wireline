#!/usr/bin/env python3
"""Ingest your scheduled web-agent reports from the results repo as items (idempotent).

Fetches the results repo (``GROK_RESULTS_REPO``), reads the committed ``reports/<date>/*.md`` on
``origin/<branch>`` for the last three UTC dates and stores one item per finding
(``intel.agent_reports``). The checked-out branch and working files are never touched. The next
scoring pass judges the items like any other. Does nothing when ``GROK_RESULTS_REPO`` is unset.

    python3 scripts/agent_reports.py --dry-run   # parse and list; no writes
    python3 scripts/agent_reports.py             # fetch, ingest, record the ledger

Exit 1 only when the configured results repo is not a git checkout.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


def main(argv: list[str] | None = None) -> int:
    load_settings(STACK_ROOT)
    from intel import agent_reports, paths, results_repo
    from intel.alerts import alert_error
    from intel.enrich.x_enrich import fetch_article
    from intel.store import ItemStore

    ap = argparse.ArgumentParser(description="Ingest scheduled web-agent reports.")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse and list findings; no store, ledger, fetch or alert")
    ap.add_argument("--db", type=Path, default=paths.db_path())
    ap.add_argument("--state", type=Path, default=paths.state_dir() / agent_reports.STATE_FILE)
    ap.add_argument("--days", type=int, default=agent_reports.LOOKBACK_DAYS,
                    help="how many UTC dates back to read (default %(default)s)")
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch the repo; read what the clone already has")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch the findings' links")
    args = ap.parse_args(argv)

    if results_repo.repo_path() is None:
        print("[agent-reports] GROK_RESULTS_REPO is not set; nothing to ingest", flush=True)
        return 0
    try:
        repo = results_repo.require()
    except results_repo.ResultsRepoError as exc:
        print(f"[agent-reports] {exc}", file=sys.stderr)
        return 1
    ref = results_repo.branch()
    if not args.offline:
        reason = results_repo.fetch(repo)
        if reason:
            print(f"[agent-reports] warning: fetch failed; reading what the clone already has. {reason}",
                  file=sys.stderr, flush=True)

    store = None
    if not args.dry_run:
        store = ItemStore(args.db)
    elif args.db.exists():
        store = ItemStore(args.db, read_only=True)
    try:
        result = agent_reports.ingest(
            store, repo, args.state,
            ref=ref,
            today=datetime.now(timezone.utc).date(),
            report_url=lambda relative: results_repo.blob_url(repo, ref, relative),
            alert=alert_error,
            fetch=None if args.no_fetch else fetch_article,
            days=args.days,
            dry_run=args.dry_run,
        )
    finally:
        if store is not None:
            store.close()
    verb = "would create" if args.dry_run else "created"
    print(f"[agent-reports] reports {len(result.reports)}, invalid {len(result.invalid)}, "
          f"{verb} {len(result.created)} item(s), {result.existing} already stored, "
          f"{len(result.skipped)} finding(s) skipped", flush=True)
    for item in result.created:
        meta = item.provenance["agent_report"]
        project = meta["suggested_project"] or "-"
        print(f"  + [{meta['producer']}/{project}] {item.title[:90]} ({item.url})", flush=True)
    # An unsent alert is logged above and retried next run; it never stops the pipeline.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
