"""Lane health checks -> operational alerts (Telegram Errors topic).

Catches the two ways ingestion silently dies:
- **fetch_failed**: a lane threw this run (e.g. X OAuth credentials wiped) -> alert immediately,
  on day one rather than days later when someone notices the digest is thin.
- **stale**: a lane's newest item is older than its threshold -> alert (catches silent rot with no
  error — nothing raises, items just stop arriving).

Pure logic: `check_health` takes a snapshot dict (lane -> last-ingest ISO) + this run's per-lane
outcomes, and returns `Alert`s. The runner computes the snapshot and posts the alerts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

# lane (source_kind) -> (staleness_watched, default_stale_hours, label)
# x_bookmark and github are NOT staleness-watched: deliberate saves can be weeks apart, and so can
# releases. They still alert on actual lane errors.
# NOTE: staleness is AGGREGATE per lane — if you follow several Telegram channels (or RSS feeds) and one
# dies while the others keep posting, the lane still looks fresh; the source lanes report such a dead
# feed as a per-run ``feed_errors`` warning instead. Telegram uses a generous 72h default because a
# low-volume channel legitimately goes quiet; override with HEALTH_STALE_HOURS_TELEGRAM.
# Scheduled lanes use successful-run ledgers, not item ingests, folded in by the runner.
# Each scheduled lane's enable knob gates staleness monitoring.
_LANES: dict[str, tuple[bool, float, str]] = {
    "rss":              (True, 28.0, "RSS"),
    "hackernews":       (True, 28.0, "Hacker News"),
    "github":           (False, 0.0, "GitHub"),
    "telegram":         (True, 72.0, "Telegram"),
    "youtube":          (False, 0.0, "YouTube"),
    "x_following":      (True, 28.0, "X following"),
    "x_bookmark":       (False, 0.0, "X bookmarks"),
    "x_list":           (True, 28.0, "X lists"),
    "batch_triage":     (True, 28.0, "Batch triage"),
}


@dataclass
class Alert:
    lane: str
    kind: str          # "fetch_failed" | "stale" | "warning"
    message: str


def _age_hours(iso: Optional[str], now: datetime) -> Optional[float]:
    if not iso:
        return None
    try:
        return (now - datetime.fromisoformat(iso)).total_seconds() / 3600
    except ValueError:
        return None


def _stale_limit(lane: str, default_hours: float) -> float:
    """Per-lane `HEALTH_STALE_HOURS_<LANE>` overrides the global `HEALTH_STALE_HOURS`, else the default."""
    raw = os.getenv(f"HEALTH_STALE_HOURS_{lane.upper()}") or os.getenv("HEALTH_STALE_HOURS")
    try:
        return float(raw) if raw else default_hours
    except ValueError:
        return default_hours


def check_health(
    *,
    latest_by_lane: dict[str, str],
    lane_runs: Optional[dict[str, dict]] = None,
    now: Optional[datetime] = None,
) -> list[Alert]:
    """Return alerts for lanes that failed this run or have gone stale.

    ``latest_by_lane``: lane -> newest-ingest ISO timestamp (absent lane = unknown, skipped, no
    false alarm). ``lane_runs``: lane -> {"error": str, ...} for this run's fetch outcomes.
    """
    now = now or datetime.now(timezone.utc)
    lane_runs = lane_runs or {}
    alerts: list[Alert] = []
    for lane, (watched, default_hours, label) in _LANES.items():
        if lane == "batch_triage" and os.getenv("SOURCE_DECISIONS_ENABLED", "1") != "0":
            continue
        run = lane_runs.get(lane)
        if run and run.get("warnings"):
            warnings = run["warnings"]
            alerts.append(Alert(
                lane, "warning",
                f"**{label} warning**: {len(warnings)} saturated list(s) this run.\n"
                + "\n".join(warnings),
            ))
        if run and run.get("feed_errors"):
            failed = run["feed_errors"]
            alerts.append(Alert(
                lane, "warning",
                f"**{label} warning**: {len(failed)} feed(s) failed this run.\n" + "\n".join(failed),
            ))
        if run and run.get("error"):
            alerts.append(Alert(lane, "fetch_failed",
                                f"⚠️ **{label}** fetch FAILED this run: `{run['error']}`"))
            continue  # a failed fetch already explains any staleness — don't double-alert
        if not watched:
            continue
        if lane == "x_following" and os.getenv("X_FOLLOWING_ENABLED", "1") != "1":
            continue  # following switched off (X_FOLLOWING_ENABLED=0) -> don't flag it stale
        age = _age_hours(latest_by_lane.get(lane), now)
        if age is None:
            continue  # unknown / no data yet — don't false-alarm
        limit = _stale_limit(lane, default_hours)
        if age > limit:
            alerts.append(Alert(lane, "stale",
                                f"⚠️ **{label}**: no new items in **{age:.0f}h** (limit {limit:.0f}h). "
                                f"Last ingest {latest_by_lane[lane]}"))
    return alerts


def freshness_warning(
    store, *,
    max_age_hours: float,
    sources: Optional[tuple[str, ...]] = None,
    now: Optional[datetime] = None,
    label: str = "collect run",
) -> Optional[str]:
    """None when the store was fed recently; else one legible line for a downstream consumer.

    The timers are choreographed by fixed offsets (collection first, analysis after it), so a failed or
    overrun collect run would otherwise be consumed SILENTLY as a stale store. Consumers call this at
    start and alert/skip instead.
    """
    now = now or datetime.now(timezone.utc)
    last = store.last_success_at(sources)
    if last is None:
        return f"{label}: no successful collection run recorded yet"
    age = _age_hours(last, now)
    if age is not None and age > max_age_hours:
        return (f"{label}: last successful run {age:.1f}h ago (> {max_age_hours:.0f}h limit) — "
                "running on a stale store")
    return None
