#!/usr/bin/env python3
"""Keep the wiki up to date: write-ups for new saves and high-value items, topic pages, dossiers,
the index, and the search mirror the MCP server reads (``intel.wiki_update``).

    python3 scripts/wiki_update.py --dry-run   # what would run; no model call, no writes
    python3 scripts/wiki_update.py

Settings come from ``.env``: ``WIKI_ENABLED``, ``WIKI_DIR``, ``WIKI_MAX_ITEMS``,
``WIKI_ITEM_FLOOR``, ``WIKI_MAX_SUMMARIES``, ``WIKI_MAX_DOSSIERS``, ``WIKI_DOSSIER_SOURCES`` and
``WIKI_GIT_COMMIT`` (see ``.env.example``). The model is the configured LLM backend; with no
model chosen yet it prints one line and exits 0. Exit 1 on a broken model setup or when a step
failed (its work is retried next run).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from intel.envfile import load_settings

    load_settings(STACK_ROOT)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be written; no model call, no writes")
    args = parser.parse_args(argv)

    from intel import llm_backend, paths
    from intel import wiki_layout as wl
    from intel.focus import load_focus_registry
    from intel.store import ItemStore
    from intel.wiki_dossiers import dry_run_lines as dossier_lines
    from intel.wiki_topics import dry_run_lines as topic_lines
    from intel.wiki_update import Settings, run_update, update_lock
    from intel.wiki_writeups import dry_run_lines as writeup_lines

    settings = Settings.from_env()
    if not settings.enabled:
        print("[wiki] WIKI_ENABLED=0; nothing to do", flush=True)
        return 0
    try:
        registry = load_focus_registry()
    except ValueError as exc:
        print(f"[wiki] focus registry: {exc}", file=sys.stderr)
        return 1
    db = paths.db_path()

    if args.dry_run:
        if not db.exists():
            print(f"[wiki] dry run: no store yet at {db}; nothing collected to write up")
            return 0
        state = wl.load_state(settings.state_path)
        guard = wl.PageGuard(settings.root, state)
        store = ItemStore(db, read_only=True)
        try:
            lines = writeup_lines(store, state, cap=settings.max_items, floor=settings.item_floor)
        finally:
            store.close()
        new = len(lines) - 1  # one line per write-up candidate after the header
        lines += topic_lines(settings.root, state, guard, extra=new)
        lines += dossier_lines(settings.root, state, registry, per_dossier=settings.per_dossier)
        print(f"[wiki] dry run; wiki at {settings.root}")
        for line in lines:
            print(line)
        return 0

    config_error = llm_backend.configuration_error()
    if config_error:
        if llm_backend.model_unset():
            print(f"[wiki] {llm_backend.NOT_CONFIGURED}", flush=True)
            return 0
        print(f"[wiki] model setup is broken: {config_error}", file=sys.stderr)
        return 1
    store = ItemStore(db)
    try:
        with update_lock(settings.state_path):
            result = run_update(store, settings, registry=registry,
                                log=lambda message: print(message, flush=True))
    except RuntimeError as exc:
        print(f"[wiki] {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(f"[wiki] {result.summary()}", flush=True)
    for warning in result.warnings:
        print(f"[wiki] warning: {warning}", flush=True)
    for failure in result.failures:
        print(f"[wiki] failed: {failure}", file=sys.stderr, flush=True)
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
