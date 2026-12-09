"""Pure parsers over systemctl/journalctl output — no subprocess in this module.

Everything here is unit-tested against canned output captured from the real box (systemd 255),
so format drift shows up as a test failure, not a blank Ops page.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

# systemctl show <svc> -p ... — the property set the console reads
SHOW_PROPERTIES = (
    "Id", "Description", "LoadState", "Result", "ActiveState", "SubState",
    "ExecMainStartTimestamp", "ExecMainExitTimestamp", "ExecMainStatus", "NRestarts",
)


def _from_usec(value: Any) -> Optional[str]:
    """Microsecond epoch (int/str) -> ISO-8601 UTC, or None for 0/absent/garbage."""
    try:
        usec = int(value)
    except (TypeError, ValueError):
        return None
    if usec <= 0:
        return None
    return datetime.fromtimestamp(usec / 1_000_000, tz=timezone.utc).isoformat(timespec="seconds")


def parse_timers(json_text: str) -> list[dict[str, Any]]:
    """`systemctl list-timers --all --output=json` -> [{unit, activates, next, last}] (ISO or None)."""
    try:
        rows = json.loads(json_text or "[]")
    except json.JSONDecodeError:
        return []
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not row.get("unit"):
            continue
        out.append({
            "unit": row["unit"],
            "activates": row.get("activates") or "",
            "next": _from_usec(row.get("next")),
            "last": _from_usec(row.get("last")),
        })
    return out


def parse_show(text: str) -> dict[str, str]:
    """`systemctl show -p K,K,...` output (Key=Value lines) -> dict."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            out[key.strip()] = val.strip()
    return out


def _systemd_ts(value: str) -> Optional[str]:
    """systemd's 'Fri 2026-07-03 06:00:01 UTC' -> ISO-8601, None if absent/unparseable."""
    val = (value or "").strip()
    if not val or val in ("n/a", "0"):
        return None
    parts = val.split()
    if len(parts) == 4:  # drop weekday, trust the zone label
        try:
            dt = datetime.strptime(f"{parts[1]} {parts[2]}", "%Y-%m-%d %H:%M:%S")
            return dt.replace(tzinfo=timezone.utc).isoformat(timespec="seconds") \
                if parts[3] == "UTC" else dt.isoformat(timespec="seconds")
        except ValueError:
            return None
    return None


def service_status(show: dict[str, str]) -> dict[str, Any]:
    """Normalize a `parse_show` dict into the console's service row."""
    try:
        exit_status: Optional[int] = int(show.get("ExecMainStatus", ""))
    except ValueError:
        exit_status = None
    return {
        "unit": show.get("Id", ""),
        "description": show.get("Description", ""),
        "result": show.get("Result", ""),
        "active_state": show.get("ActiveState", ""),
        "sub_state": show.get("SubState", ""),
        "last_start": _systemd_ts(show.get("ExecMainStartTimestamp", "")),
        "last_exit": _systemd_ts(show.get("ExecMainExitTimestamp", "")),
        "exit_status": exit_status,
        "n_restarts": int(show.get("NRestarts", "0") or 0),
    }


def classify(svc: dict[str, Any]) -> str:
    """'ok' | 'warn' | 'fail' for a normalized service row. Quiet unless something is wrong."""
    if svc.get("active_state") == "failed":
        return "fail"
    result = svc.get("result", "")
    if result not in ("success", ""):
        return "fail"
    exit_status = svc.get("exit_status")
    if exit_status not in (None, 0):
        return "fail"
    if svc.get("n_restarts", 0) > 0:
        return "warn"
    return "ok"


def parse_journal(json_lines: str) -> list[dict[str, Any]]:
    """`journalctl -o json` (one object per line) -> [{at, priority, message}], oldest first."""
    out = []
    for line in (json_lines or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = entry.get("MESSAGE")
        if isinstance(message, list):  # journald can emit byte arrays for non-UTF8
            message = bytes(message).decode("utf-8", errors="replace")
        try:
            priority = int(entry.get("PRIORITY", 6))
        except (TypeError, ValueError):
            priority = 6
        out.append({
            "at": _from_usec(entry.get("__REALTIME_TIMESTAMP")),
            "priority": priority,
            "message": str(message or ""),
        })
    return out
