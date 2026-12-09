#!/usr/bin/env python3
"""Collect runner: source lanes and X lanes -> normalized store -> scoring -> delivery.

The built-in source lanes (``intel.sources``: RSS/Atom, Hacker News, GitHub, Telegram, configured
in ``configs/sources.json``, else ``configs/sources.example.json``) and the X lanes ingest into the
normalized store; condense and personalized scoring follow, then per-lane delivery and health.

Run from anywhere (resolves its own paths):

    python3 scripts/collect.py --hours 24

Flags:
    --no-deliver   run + ingest only, skip the Discord post
    --no-sources   skip the built-in source lanes
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


def _scheduled_health_timestamps(store) -> dict[str, str]:
    """Successful scheduled jobs that write no normal items (batch triage)."""
    latest: dict[str, str] = {}
    batch = store.latest_triage_run("ok")
    if batch and batch["finished_at"]:
        latest["batch_triage"] = batch["finished_at"]
    return latest


def _collect_x_lists(store, specs, common: dict, *, run_cap: int, day_cap: int) -> dict | None:
    """Give every weighted first slice its turn, then spend quiet-list leftovers on pending windows.

    Allowances count returned rows, not just new inserts. First slices retain whole pages and can
    overshoot by up to 19 rows per list; redistribution stops once the shared remainder is spent.
    The daily admission count remains stored new items, not a hard provider-invoice cap.
    """
    from intel.adapters.x import (
        XListAdapter, plan_list_budget, list_saturation_warning, _midnight_utc_iso,
    )

    seen = store.items_seen_since_kind("x_list", _midnight_utc_iso())
    remaining = max(0, min(run_cap, day_cap - seen))
    plan = plan_list_budget(specs, run_cap=run_cap, day_seen=seen, day_cap=day_cap)
    # Provider blip guard: if every list returns empty pages, each window would be marked complete
    # and those hours skipped for good. One quiet list is normal;
    # all of them empty in one run is not, so we restore their last safe checkpoints and alert.
    # An empty continuation page is not a blip: when the prior page spent the budget, the provider
    # still hands back a cursor (x_gateway TRAP), so only cursorless requests count.
    before = {lid: store.x_list_checkpoint(f"x-list:{lid}") for lid, _, _ in plan}
    fetched_total = 0
    if not plan:
        print(f"[collect] x-lists: global daily cap spent ({seen}); skipping", flush=True)
    agg_new, err = 0, None
    states = {}

    def collect_slice(lid, label, alloc):
        nonlocal remaining, agg_new, err, fetched_total
        state = states.setdefault(lid, {"new": 0, "alloc": 0, "failed": False})
        state["alloc"] += alloc
        adapter = None
        try:
            adapter = XListAdapter(store, list_id=lid, label=label,
                                   max_results=alloc, daily_cap=0, **common)
            n_new, n_upd = adapter.collect()
            state["new"] += n_new
            agg_new += n_new
            print(f"[collect] {adapter.name}: new={n_new} updated={n_upd} "
                  f"seen={adapter.fetched_rows} alloc={alloc}", flush=True)
        except Exception as exc:  # a failed list gets no more requests in this run
            state["failed"] = True
            err = str(exc)[:200]
            print(f"[collect] x-list:{lid} failed: {exc!r}", flush=True)
        finally:
            if adapter is not None:
                remaining -= adapter.fetched_rows
                fetched_total += adapter.fetched_rows
        # Zero-row slices must not spin, even if a broken fetch kept its checkpoint unchanged.
        return adapter is not None and adapter.fetched_rows > 0

    for lid, label, alloc in plan:
        collect_slice(lid, label, alloc)

    while remaining > 0:
        pending = [
            spec for spec in specs
            if spec[0] in states and not states[spec[0]]["failed"]
            and (checkpoint := store.x_list_checkpoint(f"x-list:{spec[0]}")) is not None
            and checkpoint["completed_until"] != checkpoint["until_time"]
        ]
        if not pending:
            break
        extra_plan = plan_list_budget(
            pending, run_cap=remaining, day_seen=0, day_cap=remaining,
        )
        progressed = False
        for lid, label, alloc in extra_plan:
            if remaining <= 0:
                break
            progressed |= collect_slice(lid, label, min(alloc, remaining))
        if not progressed:
            break

    initial = [lid for lid, _, _ in plan if before[lid] is None or before[lid]["cursor"] is None]
    if initial and fetched_total == 0:
        for lid in initial:
            current = store.x_list_checkpoint(f"x-list:{lid}")
            if current is None or current["completed_until"] != current["until_time"]:
                continue  # never opened or already pending: nothing was wrongly closed
            prior = before[lid]
            # A previously closed checkpoint must stay closed: its next window can extend
            # through now without advancing the lower watermark. Only an existing partial
            # window keeps its frozen bounds, so its older unseen pages cannot be skipped.
            # With no prior checkpoint, this window was seeded from max_published_at.
            watermark = current["since_time"] + XListAdapter._INCREMENTAL_OVERLAP_SECONDS
            store.save_x_list_checkpoint(
                f"x-list:{lid}",
                since_time=prior["since_time"] if prior else current["since_time"],
                until_time=prior["until_time"] if prior else watermark,
                cursor=None, cursor_history=[],
                completed_until=prior["completed_until"] if prior else watermark,
            )
        empty = f"every X list ({len(plan)}) returned zero rows; last safe checkpoints restored for the next run"
        print(f"[collect] x-lists: {empty}", flush=True)
        return {"error": f"{err}; {empty}" if err else empty}

    warnings = []
    for lid, label, _weight in specs:
        checkpoint = store.x_list_checkpoint(f"x-list:{lid}")
        pending = checkpoint is not None and checkpoint["completed_until"] != checkpoint["until_time"]
        state = states.get(lid, {"new": 0, "alloc": 0})
        warning = list_saturation_warning(
            label, new=state["new"], alloc=state["alloc"], pending=pending,
        )
        if warning:
            print(f"[collect] {warning}", flush=True)
            warnings.append(warning)
    if not plan and not warnings:
        return None
    result = {"error": err} if err else {"new": agg_new}
    if warnings:
        result["warnings"] = warnings
    return result


async def main() -> int:
    load_settings(STACK_ROOT)

    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--only", choices=("x_list",),
                    help="fetch only X lists; keep normal downstream processing")
    ap.add_argument("--no-deliver", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="skip personalized scoring")
    ap.add_argument("--no-condense", action="store_true", help="skip the long-content condense pass")
    ap.add_argument("--no-sources", action="store_true", help="skip the built-in source lanes")
    ap.add_argument("--no-x", action="store_true", help="skip the X (bookmarks + following) lanes")
    ap.add_argument("--no-x-scrape", action="store_true",
                    help="skip external-article scraping during X enrichment")
    ap.add_argument("--threshold", type=float, default=6.0,
                    help="min relevance_to_me to include in the Discord digest")
    args = ap.parse_args()
    if args.only and args.no_x:
        ap.error("--only x_list cannot be combined with --no-x")
    run_sources = not args.only and not args.no_sources

    run_started = datetime.now(timezone.utc)  # for the end-of-run model usage rollup

    from intel.sources import LANES as SOURCE_LANES, collect as collect_sources, enabled_lanes, load_config
    from intel import paths
    from intel.store import ItemStore

    store = ItemStore(paths.db_path())
    lane_runs: dict[str, dict] = {}  # source_kind -> {"new": n} | {"error": str}: this run's per-lane outcome (health)
    sources_config = load_config()

    # --- built-in source lanes (RSS, HN, GitHub, Telegram, YouTube) ---------
    # Items arrive raw: the personalized scorer (configs/profile.md) is the only relevance gate.
    if run_sources:
        for lane, outcome in collect_sources(store, sources_config, since_hours=args.hours).items():
            lane_runs[lane] = outcome
            if "error" in outcome:
                print(f"[collect] {lane} failed: {outcome['error']}", flush=True)
                continue
            print(f"[collect] {lane}: new={outcome['new']} updated={outcome['updated']} "
                  f"seen={outcome['seen']}", flush=True)
            for line in [*outcome["feed_errors"], *outcome.get("notes", [])]:
                print(f"[collect] {lane}: {line}", flush=True)

    # --- X lanes: bookmarks + following (xurl OAuth -> Smaug-style enrich) ---
    if not args.no_x:
        from intel.adapters.x import XBookmarksAdapter, XFollowingAdapter

        common = {"do_scrape": not args.no_x_scrape}

        # Bookmarks always; following opt-in (X_FOLLOWING_ENABLED=0 retires the firehose). Each runs
        # on its own X_MAX_RESULTS / X_DAILY_CAP budget.
        simple = [] if args.only else [XBookmarksAdapter(store, **common)]
        if not args.only and os.getenv("X_FOLLOWING_ENABLED", "1") == "1":
            simple.append(XFollowingAdapter(store, **common))
        for adapter in simple:
            try:
                n_new, n_upd = adapter.collect()
                lane_runs[adapter.source_kind] = {"new": n_new}
                print(f"[collect] {adapter.name}: new={n_new} updated={n_upd}", flush=True)
            except Exception as exc:  # one X lane failing must not sink the run
                lane_runs[adapter.source_kind] = {"error": str(exc)[:200]}
                print(f"[collect] {adapter.name} failed: {exc!r}", flush=True)

        # Curated lists share ONE global budget (X_LIST_MAX/run, X_LIST_DAILY_CAP/day — NOT per list).
        # Each entry is `id[:label[:weight]]`; the run budget splits by weight (heaviest first).
        specs: list[tuple[str, str | None, float]] = []
        for raw in (os.getenv("X_LIST_IDS") or "").split(","):
            parts = [p.strip() for p in raw.split(":")]
            if not parts or not parts[0]:
                continue
            label = parts[1] if len(parts) > 1 and parts[1] else None
            try:
                weight = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
            except ValueError:
                weight = 1.0
            specs.append((parts[0], label, max(weight, 0.0)))
        if specs:
            result = _collect_x_lists(
                store, specs, common,
                run_cap=int(os.getenv("X_LIST_MAX") or os.getenv("X_MAX_RESULTS", "50")),
                day_cap=int(os.getenv("X_LIST_DAILY_CAP") or os.getenv("X_DAILY_CAP", "100")),
            )
            if result is not None:
                lane_runs["x_list"] = result

    print(f"[collect] store_total={store.count_items()}", flush=True)

    # --- the scoring model (condense and scoring): none chosen yet skips both; a broken setup
    # skips both and fails the run once ingest and delivery are done ---
    from intel import llm_backend

    run_condense = not args.no_condense and os.getenv("CONDENSE_ENABLED", "1") == "1"
    run_score = not args.no_score
    model_problem = ""
    if run_condense or run_score:
        model_problem = llm_backend.configuration_error(llm_backend.SCORING)
        if model_problem and llm_backend.model_unset(llm_backend.SCORING):
            print(f"[collect] condense and scoring {llm_backend.NOT_CONFIGURED}", flush=True)
            model_problem = ""
            run_condense = run_score = False
        elif model_problem:
            print(f"[collect] condense and scoring skipped: model setup is broken: {model_problem}",
                  file=sys.stderr, flush=True)
            run_condense = run_score = False

    # --- condense long content (before scoring, so scores see dense signal not a truncated intro) ---
    if run_condense:
        from intel.condense import Condenser
        try:
            condenser = Condenser.from_env()
            n = condenser.condense_store(store)
            deferred = (f" ({condenser.last_deferred} deferred by CONDENSE_MAX_PER_RUN)"
                        if condenser.last_deferred > 0 else "")
            print(f"[collect] condensed {n} long item(s){deferred}", flush=True)
            _maybe_alert_provider(condenser, provider="Condense")
        except Exception as exc:  # never let condense abort ingest/score/deliver
            print(f"[collect] condense skipped: {exc!r}", flush=True)

    # --- personalized scoring: relevance_to_me per profile -----
    if run_score:
        from intel.scorer import BackendClient, ProfileScorer

        profile_path = STACK_ROOT / "configs/profile.md"
        if not profile_path.exists():
            print("[collect] no configs/profile.md — skipping personalized scoring", flush=True)
        else:
            try:
                scorer = ProfileScorer.from_path(BackendClient(), profile_path)
                n = scorer.score_store(store)
                given_up = (f"; {scorer.last_given_up} left unscored after "
                            f"{scorer.max_attempts} failed attempts" if scorer.last_given_up else "")
                print(f"[collect] personalized-scored {n} item(s) vs profile{given_up}", flush=True)
                _maybe_alert_provider(scorer, provider="Scorer")
            except Exception as exc:  # don't let scoring abort ingest/delivery
                print(f"[collect] scoring skipped: {exc!r}", flush=True)

    # --- collections auto-fill: deterministic source-label/topic-tag assignment after scoring.
    # Three-day scans stay small; live memberships and current verdicts are skipped idempotently.
    if not args.no_score and os.getenv("COLLECTIONS_AUTO", "1") == "1":
        try:
            from intel.collections_tag import run_assignment, source_labels_from_x_list_specs

            summary = run_assignment(
                store,
                window_days=3,
                source_labels=source_labels_from_x_list_specs(os.getenv("X_LIST_IDS", "")),
            )
            print(f"[collect] collections: assigned {summary.get('assigned', 0)} of "
                  f"{summary.get('selected', 0)} eligible item(s)", flush=True)
        except Exception as exc:  # never let shelving abort the run
            print(f"[collect] collections auto-fill skipped: {exc!r}", flush=True)

    # --- deliver: per-lane channels + the unified daily digest --------------
    # Briefs and Inbox results are DECOUPLED into scripts/inbox_analyze.py (its own timer +
    # generous timeout): model briefs are too slow to run inline here. Collection still reserves
    # the deliberate-save lanes for that brief (see _deliver_all + BRIEFS_ENABLED below).
    if not args.no_deliver:
        _deliver_all(store, threshold=args.threshold)

        # --- lane health: alert to Telegram Errors if a lane failed this run or has gone stale ---
        if os.getenv("HEALTH_ENABLED", "1") == "1":
            try:
                from intel.health import check_health

                # Scheduled lanes write no normal items, so their freshness comes from run tables.
                # Health entries self-gate on enable knobs, so disabled work never alerts stale.
                snapshot = store.latest_ingest_by_lane()
                snapshot.update(_scheduled_health_timestamps(store))
                # A source lane switched off in configs/sources.json is off by design, not stale.
                for lane in set(SOURCE_LANES) - enabled_lanes(sources_config):
                    snapshot.pop(lane, None)
                if args.only:
                    # A midday list poll must not diagnose unrelated lanes as stale.
                    snapshot = {lane: at for lane, at in snapshot.items() if lane == args.only}
                alerts = check_health(latest_by_lane=snapshot, lane_runs=lane_runs)
                _post_alerts(alerts)
            except Exception as exc:  # monitoring must never break the run
                print(f"[collect] health check skipped: {exc!r}", flush=True)

    # --- per-run model usage rollup (reads the JSONL meter) ---
    try:
        from intel.usage_report import run_summary_line
        usage_line = run_summary_line(since=run_started)
        if usage_line:
            print(f"[collect] {usage_line}", flush=True)
    except Exception:  # reporting must never break the run
        pass

    store.close()
    # Ingest and delivery still ran; a broken model setup fails the unit so it gets fixed.
    return _exit_code(lane_runs) or int(bool(model_problem))


def _exit_code(lane_runs: dict[str, dict]) -> int:
    """0 normally; 2 when every lane that ran this cycle errored — a total ingest wipe.

    The scheduler is the only consumer of this value. A collect run that always returns 0 records
    success even when every fetch lane blew up, so ``OnFailure=wireline-alert@`` never fires.

    ``lane_runs`` already carries exactly the signal needed, so this adds no instrumentation: each
    lane records ``{"new": n}`` on success or ``{"error": str}`` on failure. A quiet lane with
    nothing to fetch still records ``{"new": 0}``, NOT an error — so an idle cycle can never be
    mistaken for a wipe. Partial breakage stays fail-open: one dead lane out of eight is ordinary
    (X rate limits, a 429 from one feed host) and must not fail the unit twice a day.
    """
    if not lane_runs:                       # nothing ran (every lane disabled by flags) — not a wipe
        return 0
    if all("error" in outcome for outcome in lane_runs.values()):
        print(f"[collect] EVERY lane failed ({len(lane_runs)} attempted) — exiting nonzero so the "
              f"unit shows failed", flush=True)
        return 2
    return 0


def _maybe_alert_provider(pass_obj, *, provider: str) -> None:
    """Alert Telegram Errors once if a scoring/condense pass hit a provider outage — so a silent
    'scored 0 items' can't hide (a lane that silently fetches nothing looks healthy otherwise).
    Decision logic lives in ``intel.alerts.provider_alert_message`` (unit-tested). ALERT-ONLY."""
    from intel.alerts import alert_error, provider_alert_message

    msg = provider_alert_message(pass_obj, provider=provider)
    if msg:
        alert_error(msg)


def _post_alerts(alerts) -> None:
    """Post each health alert once through the shared Errors sink. No-op when clean."""
    from intel.alerts import alert_error

    if not alerts:
        print("[collect] health: all lanes OK", flush=True)
        return
    for a in alerts:
        print(f"[collect] HEALTH ALERT [{a.kind}] {a.lane}", flush=True)
        alert_error(a.message)


# Each lane: (source_kind, webhook env var, channel label). Items also flow into the unified digest.
_LANES = [
    ("x_bookmark", "X_WEBHOOK_BOOKMARKS_URL", "🔖 X bookmarks"),
    ("x_following", "X_WEBHOOK_FOLLOWING_URL", "👤 X following"),
]


def _deliver_all(store, *, threshold: float, lane_max: int = 80, digest_max: int = 50) -> None:
    """Three tiers, then mark delivered exactly what went out (nothing repeats, nothing is lost):

    - per-lane channels (#x-bookmarks/#x-following): RAW —
      every item in that lane, no relevance filter.
    - #raw firehose (RAW_WEBHOOK_URL): everything across lanes, light junk filter only.
    - #daily-digest (DIGEST_WEBHOOK_URL): curated — personalized relevance_to_me >= threshold,
      PLUS deliberate saves (X bookmarks, YouTube playlist saves) which are always shown (see
      delivery.ALWAYS_SHOW_KINDS).
    """
    from intel.delivery import ALWAYS_SHOW_KINDS, deliver_digest, select_for_digest

    raw_floor = float(os.getenv("RAW_FLOOR", "2.0"))  # drop only obvious noise from the firehose
    done = {"delivered", "routed", "actioned", "dismissed"}
    fresh = [it for it in store.list_items(limit=3000, for_model=True) if it.status not in done]
    if not fresh:
        print("[collect] nothing fresh to deliver", flush=True)
        return
    title = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    posted: set[str] = set()

    def _post(items, env, label, *, thr, compact, personalized, cap, document=False):
        hook = os.environ.get(env)
        if not hook or not items:
            return
        try:
            sent = deliver_digest(
                items, hook, title=title, threshold=thr, max_items=cap,
                label=label, compact=compact, personalized=personalized, document=document,
            )
        except Exception as exc:  # a bad webhook must not crash the run or block other channels
            print(f"[collect] {label} delivery failed: {exc!r}", flush=True)
            return
        if sent:
            chosen = select_for_digest(items, threshold=thr, max_items=cap, personalized=personalized)
            posted.update(i.id for i in chosen)
            print(f"[collect] {label}: {sent} msg(s), {len(chosen)} items", flush=True)

    # per-lane channels (thr<0 => no filter) — rich embeds (title->link, content as body, score as
    # colour). Deliberate saves (x_bookmark): when briefs are on, their lane shows the
    # model BRIEF (the summary you actually want — you already know what you saved), posted by
    # inbox_analyze.py, so skip the redundant raw embed here. Subscriptions get raw-content embeds
    # (you don't already know those). NOTE: the brief is written by the separate analysis timer, so a
    # save's lane summary lands when that next runs; it's visible immediately in #raw.
    from intel.inbox_analysis import briefs_enabled

    briefs_on = briefs_enabled()
    for kind, env, label in _LANES:
        if briefs_on and kind in ALWAYS_SHOW_KINDS:
            continue
        _post([it for it in fresh if it.source_kind == kind], env, label,
              thr=-1.0, compact=False, personalized=False, cap=lane_max)
    # combined #raw firehose (light junk filter) — rich embeds too (everything uses embeds now)
    _post(fresh, "RAW_WEBHOOK_URL", "🌊 Raw firehose",
          thr=raw_floor, compact=False, personalized=False, cap=lane_max, document=True)
    # curated #daily-digest (personalized cream + always-shown saves)
    _post(fresh, "DIGEST_WEBHOOK_URL", "🛰 Daily Digest",
          thr=threshold, compact=False, personalized=True, cap=digest_max, document=True)

    for it in fresh:
        if it.id in posted:
            it.status = "delivered"
            store.upsert_item(it)
    if posted:
        print(f"[collect] delivered {len(posted)} item(s) to Discord content channels", flush=True)
    else:
        # No Discord content channel is configured; the newsletter/email read carries the
        # primary delivery semantics and stamps included items delivered. 0 here is expected.
        print("[collect] no Discord content channel configured; newsletter/email carries the read", flush=True)

    # optional Telegram firehose (parallel to Discord #raw; only if a firehose chat is configured)
    _maybe_telegram_firehose(fresh, floor=raw_floor)


def _maybe_telegram_firehose(items, *, floor: float, cap: int = 40) -> None:
    """Send the run's above-floor items as compact one-liners to the Telegram firehose chat, if set.
    Additive + best-effort — a failure only logs and never affects Discord or the run.

    LEDGERED (telegram_firehose.json in the state directory): each item id is sent at most once, so a chat that stays
    configured never re-receives the same top items every run. Newsletter inclusion now stamps those
    picked items ``delivered``; this independent best-effort firehose still keeps its own ledger because
    it can run before the newsletter and is not the lifecycle owner."""
    try:
        import json
        from intel.telegram_delivery import TelegramConfig, send_firehose
        tg = TelegramConfig.from_env()
        if not tg or not tg.chat_firehose:
            return

        def _rel(it):
            return float(it.scores.get("relevance_to_me", it.scores.get("relevance", 0.0)) or 0.0)

        from intel import paths

        ledger_path = paths.state_dir() / "telegram_firehose.json"
        try:
            prev = json.loads(ledger_path.read_text(encoding="utf-8"))
            sent_ids = prev if isinstance(prev, list) else []
        except Exception:  # missing/corrupt ledger -> start fresh (best-effort)
            sent_ids = []
        seen = set(sent_ids)

        ranked = sorted((it for it in items if _rel(it) >= floor), key=_rel, reverse=True)
        picks = [it for it in ranked if it.id not in seen][:cap]
        if not picks:
            return
        lines = [f"[{_rel(it):.0f}] {it.source_kind} · [{(it.title or '(untitled)')[:80]}]({it.url})"
                 for it in picks]
        n = send_firehose(lines, config=tg)
        if n:
            sent_ids.extend(it.id for it in picks)
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps(sent_ids[-3000:]), encoding="utf-8")  # bound the ledger
            print(f"[collect] telegram firehose sent ({len(n)} chunk[s], {len(picks)} new)", flush=True)
    except Exception as exc:  # noqa: BLE001 — never let a parallel channel break the run
        print(f"[collect] telegram firehose skipped: {exc!r}", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
