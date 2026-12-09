"""Tiny time humanizer for the templates — pure, tested."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional


def _parse(iso: Optional[str]) -> Optional[datetime]:
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def rel_time(iso: Optional[str], *, now: Optional[datetime] = None) -> str:
    """ISO timestamp -> '3h 12m ago' / 'in 41m' / '—' (missing/unparseable)."""
    dt = _parse(iso)
    if dt is None:
        return "—"
    now = now or datetime.now(timezone.utc)
    seconds = (now - dt).total_seconds()
    future = seconds < 0
    seconds = abs(seconds)
    if seconds < 60:
        text = f"{int(seconds)}s"
    elif seconds < 3600:
        text = f"{int(seconds // 60)}m"
    elif seconds < 86400:
        text = f"{int(seconds // 3600)}h {int(seconds % 3600 // 60)}m"
    else:
        text = f"{int(seconds // 86400)}d {int(seconds % 86400 // 3600)}h"
    return f"in {text}" if future else f"{text} ago"


def rel_compact(iso: Optional[str], *, now: Optional[datetime] = None) -> str:
    """ISO timestamp -> one dense unit for list rows: '41m' / '7h' / '3d' / '—'."""
    dt = _parse(iso)
    if dt is None:
        return "—"
    seconds = abs(((now or datetime.now(timezone.utc)) - dt).total_seconds())
    if seconds < 60:
        return "now"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"


def duration(start_iso: Optional[str], end_iso: Optional[str]) -> str:
    """'4m 08s' between two ISO stamps, '—' when either is missing or negative."""
    start, end = _parse(start_iso), _parse(end_iso)
    if not start or not end or end < start:
        return "—"
    seconds = int((end - start).total_seconds())
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m {seconds % 60:02d}s"


def clock(iso: Optional[str]) -> str:
    """ISO -> 'Thu 07-03 06:00' (UTC), '—' when missing."""
    dt = _parse(iso)
    return dt.strftime("%a %m-%d %H:%M") if dt else "—"


# Stored ``source_kind`` values in the words a reader uses; unknown kinds fall back to spaced words.
SOURCE_LABELS = {
    "x_bookmark": "X bookmark",
    "x_list": "X list",
    "x_following": "X following",
    "youtube": "YouTube",
    "youtube_save": "YouTube save",
    "rss": "Feed",
    "github": "GitHub release",
    "hackernews": "Hacker News",
    "telegram": "Telegram",
    "agent_report": "Agent report",
}


def source_label(kind: Optional[str]) -> str:
    """'x_bookmark' -> 'X bookmark'; '' -> ''."""
    kind = (kind or "").strip()
    return SOURCE_LABELS.get(kind, kind.replace("_", " ").capitalize())
