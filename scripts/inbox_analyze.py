#!/usr/bin/env python3
"""Source analysis runner: selected source items become briefs and unified Inbox results.

The runner is decoupled from collection because each analysis is slow. Selection, briefs
and the newsletter are tool-free model turns through ``intel.llm_backend`` (``LLM_BACKEND``).
Deliberate saves bypass selection. Successful briefs and zero-or-more result decisions commit
atomically; failures retry next run.

    PYTHONPATH=src python3 scripts/inbox_analyze.py --dry-run
    PYTHONPATH=src python3 scripts/inbox_analyze.py
    PYTHONPATH=src python3 scripts/inbox_analyze.py --calibrate

On unless BRIEFS_ENABLED=0. With no model chosen yet the stage prints one line and exits 0; a
broken model setup (a chosen model without its key, an unknown provider, a CLI not on PATH) exits 1.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))

from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


def _rel(item) -> float:
    return float(
        item.scores.get("relevance_to_me", item.scores.get("relevance", 0.0)) or 0.0
    )


def _print_items(label: str, items) -> None:
    print(f"[inbox] {label}: {len(items)} item(s)", flush=True)
    for item in items:
        print(
            f"  + [{_rel(item):.1f}] {item.source_kind}: {item.title[:80]}", flush=True
        )


def _print_dry_run(preview: dict, *, cap: int, floor: float) -> None:
    """Print a preview without implying that an uncalled model made a selection."""
    mode = preview["mode"]
    extractions = preview.get("extractions") or []
    if extractions:
        _print_items("extractions: saves, kept references (would analyse)", extractions)
    if mode == "extractions":
        print(
            f"[inbox] dry-run: would analyse {len(extractions)} item(s); "
            "FEED_SUMMARIES_ENABLED=0, no feed selection or feed briefs",
            flush=True,
        )
        return
    if mode == "top_scored":
        picks = preview["picks"]
        print(
            f"[inbox] dry-run: would analyse {len(picks) + len(extractions)} "
            f"item(s) (selection cap {cap}, floor {floor}; extractions uncapped)",
            flush=True,
        )
        for item in picks:
            print(
                f"  + [{_rel(item):.1f}] {item.source_kind}: {item.title[:80]}",
                flush=True,
            )
        return

    print(
        f"[inbox] dry-run: {mode} selection preview (model-free; no writes)", flush=True
    )
    _print_items("deliberate saves (would analyse)", preview["saves"])
    if mode == "queue":
        _print_items(
            f"auto-floor admissions at >= {float(preview['auto_floor_value']):g} (would analyse)",
            preview["auto_floor"],
        )
        _print_items("backlog admissions (would analyse)", preview["backlog"])
        _print_items(
            "fresh candidates the model would judge", preview["model_candidates"]
        )
    else:
        _print_items(
            "candidates the model would select from", preview["model_candidates"]
        )
    print(
        "[inbox] final analysis count is unknown because the model was not called",
        flush=True,
    )


def _discover_project_routing() -> tuple[list[str], list]:
    """Discover delivery targets and the described names the model may choose (once per run)."""
    from intel.brief_engine import project_routing

    routing = project_routing()
    return list(routing.projects), list(routing.targets)


def main() -> int:
    load_settings(STACK_ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cap",
        type=int,
        default=int(os.getenv("INBOX_ANALYSIS_CAP", "20")),
        help="max items read when model selection is off or fails",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=int(os.getenv("INBOX_ANALYSIS_CONCURRENCY", "3")),
        help="parallel brief calls",
    )
    ap.add_argument(
        "--floor",
        type=float,
        default=float(os.getenv("INBOX_ANALYSIS_FLOOR", "2.0")),
        help="drop items scoring below this (deliberate saves bypass)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be analysed; no model calls",
    )
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="a model reviews the scorer's calibration; print suggestions and exit",
    )
    args = ap.parse_args()

    from intel import paths
    from intel.store import ItemStore

    db = paths.db_path()
    if args.dry_run and not db.exists():
        print(f"[inbox] dry-run: no store yet at {db}; nothing collected to analyse", flush=True)
        return 0
    store = ItemStore(db, read_only=args.dry_run)
    held = contextlib.ExitStack()
    try:
        if args.calibrate:
            from intel.scorer import calibration_review

            print(calibration_review(store) or "(no scored items to review)")
            return 0

        from intel import inbox_analysis

        if args.dry_run:
            preview = inbox_analysis.preview_brief_selection(
                store,
                cap=args.cap,
                floor=args.floor,
            )
            _print_dry_run(preview, cap=args.cap, floor=args.floor)
            return 0

        from intel import llm_backend

        if not inbox_analysis.briefs_enabled():
            print("[inbox] BRIEFS_ENABLED=0 — full reads are off", flush=True)
            return 0
        problem = llm_backend.configuration_error()
        if problem:
            if llm_backend.model_unset():
                print(f"[inbox] {llm_backend.NOT_CONFIGURED}", flush=True)
                return 0
            print(f"[inbox] model setup is broken: {problem}", file=sys.stderr, flush=True)
            return 1
        # Waits for (never overlaps) another analysis run, manual or scheduled.
        held.enter_context(inbox_analysis.analysis_lock(paths.state_dir()))
        projects, project_targets = _discover_project_routing()

        _warn_stale(
            store
        )  # alert-and-proceed: stale analysis still has value, silence doesn't

        res = inbox_analysis.analyse_store(
            store,
            cap=args.cap,
            concurrency=args.concurrency,
            floor=args.floor,
            projects=projects,
            project_targets=project_targets,
        )
        print(
            f"[inbox] analysed={res['analysed']} created={res['results_created']} "
            f"evidence_attached={res['evidence_attached']} updates={res['updates']} "
            f"no_result={res['no_result']} automatic={res['automatic_candidates']} "
            f"automatic_failed={res['automatic_failures']} failed={res['failed']} "
            f"given_up={res['given_up']}",
            flush=True,
        )
        _maybe_alert_briefs(res)
        _send_telegram_saves(res.get("briefed_saves") or [])
        _send_high_impact_decisions(store)
        _post_newsletter(store)
        return _exit_code(res)
    finally:
        held.close()
        store.close()


def _exit_code(res: dict) -> int:
    """Return a failing status for systemic brief or automatic-delivery failures.

    Ordinary partial brief failures remain fail-open. Automatic project delivery is retried on
    later runs, but an unrecovered failure must leave the unit visibly failed meanwhile.
    """
    attempted = int(res.get("analysed", 0)) + int(res.get("failed", 0))
    if attempted and not int(res.get("analysed", 0)):
        print(
            f"[inbox] EVERY brief failed ({attempted} attempted) — exiting nonzero so the "
            f"unit shows failed; see the Telegram Errors alert above",
            flush=True,
        )
        return 2
    automatic_failures = int(res.get("automatic_failures", 0))
    if automatic_failures:
        print(
            f"[inbox] {automatic_failures} automatic project route(s) remain undelivered — "
            "exiting nonzero so the unit and OnFailure alert show the problem",
            flush=True,
        )
        return 3
    return 0


def _warn_stale(store) -> None:
    """Freshness guard: the analysis timers run after the collect timers and assume the collector
    succeeded. If it didn't, say so out loud (alert) instead of silently analysing a stale store — but PROCEED
    (deep-reading yesterday's survivors still beats doing nothing)."""
    hours = float(os.getenv("FRESHNESS_MAX_HOURS", "14"))
    if hours <= 0:
        return
    from intel.health import freshness_warning

    msg = freshness_warning(store, max_age_hours=hours, label="collect run")
    if msg:
        print(f"[inbox] ⚠ {msg}", flush=True)
        from intel.alerts import alert_error

        alert_error(f"wireline-inbox-analyze: {msg} (analysis proceeding anyway)")


def _maybe_alert_briefs(res: dict) -> None:
    """Alert Telegram Errors once if the brief pass couldn't complete. Decision logic lives in
    ``intel.alerts.brief_alert_message`` (unit-tested). ALERT-ONLY; nothing is paused."""
    from intel.alerts import alert_error, brief_alert_message

    msg = brief_alert_message(res)
    if msg:
        alert_error(msg)


def _send_high_impact_decisions(store) -> None:
    """Push newly-created high-impact Decisions once; activation seeds old unread rows.

    ``DECISION_PUSH_ENABLED=0`` mutes the push while
    still marking new Decisions seen, so unmuting never replays the muted backlog."""
    try:
        from intel.decision_push import push_high_impact_decisions

        send = os.getenv("DECISION_PUSH_ENABLED", "1") == "1"
        result = push_high_impact_decisions(
            store,
            send=send,
        )
        if not send:
            print(
                f"[inbox] high-impact alerts muted (DECISION_PUSH_ENABLED=0): marked "
                f"{result['seeded']} new Decision(s) seen, sent none",
                flush=True,
            )
        elif result["seeded"]:
            print(
                f"[inbox] high-impact alerts first-run: seeded "
                f"{result['seeded']} existing Decision(s), sent none",
                flush=True,
            )
        elif result["sent"]:
            print(
                f"[inbox] high-impact alerts sent {len(result['sent'])} Decision(s)",
                flush=True,
            )
    except Exception as exc:
        print(f"[inbox] high-impact alerts skipped: {exc!r}", flush=True)


def _newsletter_window_open(now=None) -> bool:
    """Whether the morning newsletter pass should run at this local time."""
    from datetime import datetime

    hours = (os.getenv("NEWSLETTER_HOURS") or "").strip()
    if not hours:
        return True
    now = now or datetime.now()
    try:
        lo, hi = (int(part) for part in hours.split("-", 1))
    except ValueError:
        print(
            f"[inbox] NEWSLETTER_HOURS malformed ({hours!r}); ignoring window",
            flush=True,
        )
        return True
    if lo <= now.hour <= hi:
        return True
    print(
        f"[inbox] newsletter outside NEWSLETTER_HOURS={hours}; skipping this run",
        flush=True,
    )
    return False


def _post_newsletter(store) -> None:
    """Run synthesis and fanout only when ordinary briefing is enabled."""
    if os.getenv("NEWSLETTER_ENABLED", "0") != "1":
        print("[inbox] ordinary briefing paused (NEWSLETTER_ENABLED != 1)", flush=True)
        return

    from datetime import datetime

    now = datetime.now()
    if not _newsletter_window_open(now):
        return
    hook = (
        os.getenv("NEWSLETTER_WEBHOOK_URL") or os.getenv("DIGEST_WEBHOOK_URL")
    ) or None
    from intel.newsletter import (
        run_newsletter,
        finalize_newsletter,
        default_state_path as newsletter_state_path,
    )

    title = f"Daily Brief — {now:%Y-%m-%d}"
    try:
        state_file = newsletter_state_path()
        if not state_file.exists():
            from intel.newsletter import mark_existing_backlog

            seeded = mark_existing_backlog(
                store,
                floor=float(os.getenv("NEWSLETTER_FLOOR", "6")),
                state_path=state_file,
            )
            print(
                f"[inbox] newsletter first-run: seeded {seeded} backlog item(s), no brief this run",
                flush=True,
            )
            return
        res = run_newsletter(
            store,
            floor=float(os.getenv("NEWSLETTER_FLOOR", "6")),
            cap=int(os.getenv("NEWSLETTER_CAP", "30")),
            min_items=int(os.getenv("NEWSLETTER_MIN_ITEMS", "2")),
            dedup_days=float(os.getenv("NEWSLETTER_DEDUP_DAYS", "10")),
            recency_half_life_days=float(os.getenv("NEWSLETTER_RECENCY_HALFLIFE", "7")),
            # Deliberate saves (X bookmarks, YouTube playlist saves) are OUT of the daily newsletter by
            # default: the reader already chose them. They stay scored/briefed/Library/MCP-visible, and stay unledgered
            # so NEWSLETTER_INCLUDE_SAVES=1 later re-admits them instead of finding them consumed.
            include_saves=os.getenv("NEWSLETTER_INCLUDE_SAVES", "0") == "1",
            webhook_url=hook,
            title=title,
            state_path=state_file,
        )
        print(
            f"[inbox] newsletter posted={res['posted']} items={res['items']}",
            flush=True,
        )
        if res.get("error"):
            from intel.alerts import alert_error

            alert_error(
                f"newsletter synthesis failed (nothing posted; retries next run): {res['error']}"
            )
            return
        blocks, picks = res.get("blocks") or [], res.get("picks") or []
        if not blocks or not picks:
            return  # below-min skip: nothing synthesized this run, nothing to fan out or finalize
        fanout = _fanout_newsletter(blocks, subject=title)
        no_surface_configured = (
            not fanout["email_configured"]
            and not fanout["telegram_configured"]
            and not hook
        )
        delivered = (
            fanout["email_sent"]
            or fanout["telegram_sent"]
            or res.get("discord_sent", 0) >= 1
            or no_surface_configured
        )
        if delivered:
            finalize_newsletter(
                store, picks, blocks, title=title, state_path=state_file, log=print
            )
        else:
            from intel.alerts import alert_error

            alert_error(
                "newsletter delivery FAILED on every configured surface (email/Telegram/"
                "Discord); brief NOT marked delivered, will retry next run"
            )
            print(
                "[inbox] newsletter delivery failed everywhere; not finalized, will retry",
                flush=True,
            )
    except Exception as exc:  # never let the newsletter crash the analyze run
        print(f"[inbox] newsletter skipped: {exc!r}", flush=True)


def _fanout_newsletter(
    blocks: list, *, subject: str
) -> dict:
    """Email = full read; Telegram = glanceable brief summary.
    Each is independently env-gated and best-effort. Returns configured/sent flags so the caller
    finalizes only after at least one configured delivery succeeds."""
    result = {
        "email_configured": False,
        "email_sent": False,
        "telegram_configured": False,
        "telegram_sent": False,
    }
    if not blocks:
        return result
    try:
        from intel.email_delivery import EmailConfig, send_newsletter_email

        cfg = EmailConfig.from_env()
        if cfg:
            result["email_configured"] = True
            if send_newsletter_email(blocks, subject=subject, config=cfg):
                result["email_sent"] = True
                print(f"[inbox] newsletter emailed -> {cfg.to_addr}", flush=True)
    except Exception as exc:
        print(f"[inbox] email send skipped: {exc!r}", flush=True)
        # Without a Discord digest webhook, email IS the newsletter's primary read; a silent
        # email failure would mean the edition effectively vanished (UI Today page aside).
        if not os.getenv("DIGEST_WEBHOOK_URL"):
            from intel.alerts import alert_error

            alert_error(
                f"newsletter email send FAILED (and no Discord digest webhook is set): {exc!r}"
            )
    try:
        from intel.telegram_delivery import TelegramConfig, send_push

        tg = TelegramConfig.from_env()
        if tg:
            result["telegram_configured"] = True
            sent = send_push(blocks, config=tg)
            if sent:
                result["telegram_sent"] = True
            print(f"[inbox] telegram push sent ({len(sent)} chunk[s])", flush=True)
    except Exception as exc:
        print(f"[inbox] telegram push skipped: {exc!r}", flush=True)
    return result


def _send_telegram_saves(entries) -> None:
    """Mirror this run's freshly-briefed deliberate saves to the Telegram saves·analysed chat."""
    if not entries:
        return
    try:
        from intel.telegram_delivery import TelegramConfig, send_saves

        tg = TelegramConfig.from_env()
        if tg:
            sent = send_saves(entries, config=tg)
            if sent:
                print(f"[inbox] telegram saves sent ({len(sent)} chunk[s])", flush=True)
    except Exception as exc:
        print(f"[inbox] telegram saves skipped: {exc!r}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
