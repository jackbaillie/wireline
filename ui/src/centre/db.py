"""Centre's own SQLite (WAL): ops snapshots + an audit trail.

The intel store is NEVER written through this module; this database holds only what the
console itself produces. Snapshots are whole JSON documents — the poller writes one per cycle,
pages read the latest — which keeps reads instant and the collector crash-isolated from requests.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    taken_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_kind_id ON snapshots (kind, id DESC);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS calibration_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS inbox_pins (
    result_id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    note TEXT NOT NULL,
    pinned_at TEXT NOT NULL
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CentreDB:
    """Thread-safe-enough for our shape: every method opens a short-lived connection."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path in ("", ":memory:"):
            raise ValueError("CentreDB requires a file-backed SQLite database")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def save_snapshot(self, kind: str, payload: dict[str, Any], *, keep: int = 500) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO snapshots (kind, taken_at, payload) VALUES (?, ?, ?)",
                (kind, utcnow_iso(), json.dumps(payload)),
            )
            conn.execute(  # bounded history: keep the newest `keep` rows per kind
                "DELETE FROM snapshots WHERE kind = ? AND id NOT IN "
                "(SELECT id FROM snapshots WHERE kind = ? ORDER BY id DESC LIMIT ?)",
                (kind, kind, keep),
            )

    def latest_snapshot(self, kind: str) -> Optional[dict[str, Any]]:
        """The newest snapshot of `kind` as {'taken_at': iso, 'payload': dict}, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT taken_at, payload FROM snapshots WHERE kind = ? ORDER BY id DESC LIMIT 1",
                (kind,),
            ).fetchone()
        if row is None:
            return None
        return {"taken_at": row[0], "payload": json.loads(row[1])}

    def record_audit(self, action: str, detail: str = "") -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO audit (at, action, detail) VALUES (?, ?, ?)",
                         (utcnow_iso(), action, detail))

    def set_calibration(self, status: str, result: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO calibration_review (at, status, result) VALUES (?, ?, ?)",
                (utcnow_iso(), status, result),
            )

    def latest_calibration(self) -> Optional[dict[str, Any]]:
        """The newest calibration run as {'at': iso, 'status': ..., 'result': ...}, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT at, status, result FROM calibration_review ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return {"at": row[0], "status": row[1], "result": row[2]}

    # --- Inbox pins -----------------------------------------------------------
    # A Send or Keep applied with its own note pins the card to the top of the Active Inbox
    # (the default New view included) until Done or Dismiss. One row per result: a later noted
    # Apply re-pins it with the new note and time. Console-owned ordering state, so it lives here.

    def pin_inbox_result(self, result_id: str, *, action: str, note: str) -> None:
        # Microseconds: two Applies in the same second must still order by which came last.
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO inbox_pins (result_id, action, note, pinned_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(result_id) DO UPDATE SET action = excluded.action, "
                "note = excluded.note, pinned_at = excluded.pinned_at",
                (result_id, action, note, now),
            )

    def unpin_inbox_result(self, result_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM inbox_pins WHERE result_id = ?", (result_id,))
        return cur.rowcount > 0

    def inbox_pins(self) -> dict[str, dict[str, str]]:
        """``{result_id: {action, note, pinned_at}}`` for every pinned card."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT result_id, action, note, pinned_at FROM inbox_pins"
            ).fetchall()
        return {r[0]: {"action": r[1], "note": r[2], "pinned_at": r[3]} for r in rows}
