#!/usr/bin/env python3
"""Batch triage: one model call over everything new since the last successful triage run.

    python3 scripts/triage.py --dry-run   # window, input counts, payload size; no model, no writes
    python3 scripts/triage.py

Proposals become Inbox cards (clear project owner: filed to that project's ``docs/WIRELINE.md`` at
once), urgent groups go to the Telegram ``urgent`` topic once and are mirrored once into their home
topic (without a forum group: to the push chat, unmirrored; with Telegram off: to the Discord alert
webhook, unmirrored), worth-knowing buckets stay on the run.
The same call's General/Content pushes stay on the run
(``TRIAGE_GENERAL_PUSHES=0``, shadow) or are sent (``=1``). The model is the configured LLM
backend (``intel.llm_backend``); with no model chosen yet the stage prints one line and exits 0.
The store and the lock come from ``intel.paths`` (``INTEL_STATE_DIR``, ``INTEL_DB``). Exit 1 on a
broken model setup, a failed run, a failed urgent push or mirror, a failed General push or a
failed automatic project delivery.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))


def _topic_push():
    """``(push, mirrors)``: ``push`` sends one markdown message to a Telegram topic, or is None when
    no chat can take urgent stories. Without a forum group, urgent stories go to the push chat and
    there are no home topics to mirror into. With Telegram off, they go to the Discord alert
    webhook, unmirrored."""
    from intel import delivery
    from intel.telegram_delivery import TelegramConfig, render_topic_push, send_topic

    config = TelegramConfig.from_env()
    if config is None:
        webhook = delivery.alert_webhook()
        if not webhook:
            return None, False
        return (lambda topic, markdown: delivery.post_alert(webhook, topic, markdown)), False
    if not (config.forum_chat or config.chat_push):
        return None, False

    def push(topic: str, markdown: str) -> None:
        if not send_topic(topic, render_topic_push(markdown), config=config):
            raise RuntimeError("Telegram sent nothing")

    return push, bool(config.forum_chat)


def main(argv: list[str] | None = None) -> int:
    from intel.envfile import load_settings

    load_settings(STACK_ROOT)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="build the payload and print counts; no model call, no DB writes")
    args = parser.parse_args(argv)

    from intel.focus import load_focus_registry
    from intel.brief_engine import load_project_map, project_routing
    from intel import llm_backend, paths
    from intel.store import ItemStore
    from intel import triage

    db = paths.db_path()
    registry = load_focus_registry()
    routing = project_routing()
    descriptions = load_project_map()
    projects = {name: descriptions[name] for name in routing.projects if name in descriptions}

    if args.dry_run:
        if not db.exists():
            print(f"[triage] dry-run: no store yet at {db}; nothing collected to triage")
            return 0
        store = ItemStore(db, read_only=True)
        try:
            view = triage.preview(store, registry, projects)
        except FileNotFoundError as exc:
            print(f"[triage] dry-run: {exc.filename} is missing; run `python3 wireline.py setup`")
            return 1
        finally:
            store.close()
        kinds = Counter(i["entry"]["from"] for i in view["inputs"])
        print(f"[triage] dry-run window {view['window_start']} -> {view['window_end']}")
        print(f"[triage] {len(view['inputs'])} item(s) "
              f"({sum(i['is_save'] for i in view['inputs'])} saves); "
              f"{len(view['carried'])} carried to the next run; "
              f"payload {view['payload_chars']:,} chars; projects={','.join(projects) or '-'}")
        for origin, count in kinds.most_common():
            print(f"  {count:4d}  {origin}")
        for warning in view["warnings"]:
            print(f"[triage] warning: {warning}")
        return 0

    config_error = llm_backend.configuration_error()
    if config_error:
        if llm_backend.model_unset():
            print(f"[triage] {llm_backend.NOT_CONFIGURED}", flush=True)
            return 0
        print(f"[triage] model setup is broken: {config_error}", file=sys.stderr, flush=True)
        return 1
    from intel.inbox_analysis import analysis_lock

    started = time.monotonic()
    push, mirrors = _topic_push()
    store = ItemStore(db)
    try:
        # The Inbox analysis lock: triage never overlaps itself, and a long-running morning
        # analysis finishes (and writes its extractions) before triage reads them.
        with analysis_lock(paths.state_dir()):
            result = triage.run_triage(
                store, registry, projects, project_targets=list(routing.targets),
                push=push, mirrors=mirrors,
            )
    finally:
        store.close()
    general = result["general"]
    delivery = result["general_delivery"]
    print(f"[triage] run {result['run_id']} {result['status']} in "
          f"{time.monotonic() - started:.0f}s: items={result['item_count']} "
          f"counts={result['counts']} carried={len(result['carried'])} "
          f"proposals={len(result['proposals'])} urgent_sent={len(result['urgent'])} "
          f"urgent_held={len(result['urgent_held'])} "
          f"urgent_failed={result['urgent_failed']} mirror_failed={result['mirror_failed']} "
          f"automatic={result['automatic']} "
          f"automatic_failed={result['automatic_failed']} warnings={len(result['warnings'])}",
          flush=True)
    if general is not None:
        print(f"[triage] general {general['mode']}: pushes={len(general['pushes'])}"
              + (f" sent={delivery['sent']} failed={delivery['failed']} "
                 f"held={len(delivery['held'])} {delivery['held_reason']}".rstrip()
                 if delivery else ""), flush=True)
    for warning in result["warnings"]:
        print(f"[triage] warning: {warning}", flush=True)
    if result["error"]:
        print(f"[triage] failed: {result['error']}", flush=True)
    return int(result["status"] != "ok" or bool(result["urgent_failed"])
               or bool(result["mirror_failed"]) or bool(result["automatic_failed"])
               or bool(result["general_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
