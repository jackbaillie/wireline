"""What Wireline sent: the urgent Telegram alerts recorded in the intel store.

Read straight from ``triage_urgent_pushes`` through a read-only connection, so a page that shows
alerts never creates or migrates the store. An absent store or an older one without the table
reads as "no alerts".
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .config import Config

ALERT_WINDOW_DAYS = 30


def recent_alerts(config: Config, *, limit: int, now: Optional[datetime] = None) -> dict[str, Any]:
    """``{"rows": newest first, "total": alerts in the window, "failed": failed sends in the
    window, "days": window}``. Each row: ``text`` (markdown), ``state``, ``error``, ``at``."""
    out: dict[str, Any] = {"rows": [], "total": 0, "failed": 0, "days": ALERT_WINDOW_DAYS}
    if not Path(config.intel_db).exists():
        return out
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=ALERT_WINDOW_DAYS)).isoformat()
    try:
        conn = sqlite3.connect(f"file:{config.intel_db}?mode=ro", uri=True, timeout=5)
        try:
            window = "FROM triage_urgent_pushes WHERE julianday(created_at) >= julianday(?)"
            out["total"], out["failed"] = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(state = 'failed'), 0) {window}", (since,)
            ).fetchone()
            out["rows"] = [
                {"text": text, "state": state, "error": error, "at": at}
                for text, state, error, at in conn.execute(
                    f"SELECT text, state, error, created_at {window} ORDER BY id DESC LIMIT ?",
                    (since, limit),
                )
            ]
        finally:
            conn.close()
    except sqlite3.Error:
        return {"rows": [], "total": 0, "failed": 0, "days": ALERT_WINDOW_DAYS}
    return out
