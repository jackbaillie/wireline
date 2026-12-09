"""Intel-stack vitals — read-only peeks at the store (the Ops page's vitals strip).

Opens the intel SQLite with `mode=ro` (the writer stays in the wireline pipeline) and degrades
gracefully: a missing/locked store yields an `error` field, never an exception — the Ops page
shows a banner instead of dying (no silent failure survives a glance).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def collect_vitals(intel_db: Path) -> dict[str, Any]:
    try:
        return _store_vitals(intel_db)
    except (sqlite3.Error, OSError) as exc:
        return {"error": f"intel store unavailable: {exc}"}


def _store_vitals(intel_db: Path) -> dict[str, Any]:
    if not Path(intel_db).exists():
        return {"error": f"intel store not found at {intel_db}"}
    conn = sqlite3.connect(f"file:{intel_db}?mode=ro", uri=True, timeout=5)
    try:
        day_ago = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        items_24h = conn.execute(
            "SELECT COUNT(*) FROM items WHERE captured_at >= ?", (day_ago,)
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM inbox_results WHERE archived_at IS NULL "
            "AND inbox_admission = 'decision' AND review_state = 'new'"
        ).fetchone()[0]
        lanes = conn.execute(
            "SELECT source_kind, MAX(captured_at) FROM items GROUP BY source_kind"
            " ORDER BY source_kind"
        ).fetchall()
        return {
            "items_24h": items_24h,
            "inbox_results_pending": pending,
            "lanes": [{"kind": kind, "last": last} for kind, last in lanes],
        }
    finally:
        conn.close()
