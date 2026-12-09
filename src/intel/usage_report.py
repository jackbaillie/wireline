"""Rollup over the model usage meter written by ``intel.llm_backend`` (``state/llm_usage.jsonl``).

Groups calls by day, role, purpose, model, backend or provider and reports calls, failures,
tokens, time, and dollar cost where the API reported one (OpenRouter does, per response). Other
APIs report tokens only; subscription CLI calls report neither and are counted as such. No
pricing table exists here to drift.

``--live`` (OpenRouter only) compares the meter with the key's own usage via
``GET /api/v1/auth/key``, a metadata endpoint that spends nothing.

Read-only: nothing here writes the log, calls a model, or touches the store.
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from intel.llm_backend import usage_log_path

OPENROUTER_KEY_ENDPOINT = "https://openrouter.ai/api/v1/auth/key"

_GROUPERS = {
    "day": lambda r: str(r.get("timestamp") or "?")[:10],
    "role": lambda r: str(r.get("role") or "?"),
    "purpose": lambda r: str(r.get("purpose") or "?"),
    "model": lambda r: str(r.get("model") or "?"),
    "backend": lambda r: f"{r.get('backend') or '?'} · {r.get('provider') or '?'}",
    "billing": lambda r: str(r.get("billing") or "?"),
    "purpose-model": lambda r: f"{r.get('purpose') or '?'} · {r.get('model') or '?'}",
}
_LABELS = {"day": "day (UTC)", "backend": "backend · provider", "purpose-model": "purpose · model"}


def load_rows(path: Optional[Path] = None, *, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Parse the JSONL meter, skipping unparseable lines; optionally keep only rows >= ``since``."""
    log = path or usage_log_path()
    if not log.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with log.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or "timestamp" not in row:
                continue
            if since is not None:
                try:
                    ts = datetime.fromisoformat(str(row["timestamp"]))
                except ValueError:
                    continue
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts < since:
                    continue
            rows.append(row)
    return rows


def row_cost(row: Dict[str, Any]) -> Optional[float]:
    """Dollar cost the API reported for this call, if any."""
    cost = row.get("cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    return float(cost)


def _empty() -> Dict[str, Any]:
    return {"calls": 0, "failed": 0, "subscription": 0, "costed_calls": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "seconds": 0.0, "cost": 0.0}


def aggregate(rows: Iterable[Dict[str, Any]], *, by: str = "purpose") -> List[Tuple[str, Dict[str, Any]]]:
    """Group rows -> ``[(key, {calls, failed, subscription, costed_calls, prompt_tokens,
    completion_tokens, seconds, cost})]``.

    ``costed_calls`` < ``calls`` flags calls with no reported cost (subscription CLI calls, APIs
    that report tokens only). Sorted by cost then calls descending, except ``by="day"``, which is
    chronological.
    """
    if by not in _GROUPERS:
        raise ValueError(f"unknown grouping {by!r}; expected one of {sorted(_GROUPERS)}")
    key_of = _GROUPERS[by]
    groups: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        g = groups.setdefault(key_of(row), _empty())
        g["calls"] += 1
        g["failed"] += row.get("ok") is False
        g["subscription"] += row.get("billing") == "subscription"
        g["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
        g["completion_tokens"] += int(row.get("completion_tokens") or 0)
        g["seconds"] += float(row.get("duration_s") or 0.0)
        cost = row_cost(row)
        if cost is not None:
            g["costed_calls"] += 1
            g["cost"] += cost
    if by == "day":
        return sorted(groups.items())
    return sorted(groups.items(), key=lambda kv: (kv[1]["cost"], kv[1]["calls"]), reverse=True)


def totals(agg: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    out = _empty()
    for _, g in agg:
        for k in out:
            out[k] += g[k]
    return out


def meter_started(path: Optional[Path] = None) -> Optional[str]:
    """Timestamp of the first parseable row — calls before this never hit the meter."""
    log = path or usage_log_path()
    if not log.exists():
        return None
    with log.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                ts = json.loads(line).get("timestamp")
            except (ValueError, AttributeError):
                continue
            if ts:
                return str(ts)
    return None


def fetch_openrouter_key_usage(api_key: Optional[str] = None, *, timeout: int = 15) -> Dict[str, Any]:
    """GET /api/v1/auth/key -> {usage, limit, limit_remaining, ...}. Costs nothing; raises on failure."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY") or (
        os.environ.get("LLM_API_KEY") if (os.environ.get("LLM_PROVIDER") or "openrouter")
        .strip().lower() == "openrouter" else None)
    if not key:
        raise RuntimeError("no OpenRouter key (OPENROUTER_API_KEY, or LLM_API_KEY with "
                           "LLM_PROVIDER=openrouter)")
    req = urllib.request.Request(OPENROUTER_KEY_ENDPOINT, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    payload = data.get("data")
    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected auth/key response: {str(data)[:200]}")
    return payload


def _money(v: float) -> str:
    return f"${v:.4f}"


def _spend(g: Dict[str, Any]) -> str:
    if not g["costed_calls"]:
        return "cost n/a"
    return _money(g["cost"]) + ("+?" if g["costed_calls"] < g["calls"] else "")


def run_summary_line(*, since: datetime, path: Optional[Path] = None) -> Optional[str]:
    """One-line per-purpose rollup of rows logged since ``since`` — printed by the collect runner.

    Returns None when nothing was logged in the window (e.g. --no-score --no-condense runs).
    """
    agg = aggregate(load_rows(path, since=since), by="purpose")
    if not agg:
        return None
    parts = [f"{k} {g['calls']}x {_spend(g)}" for k, g in agg]
    t = totals(agg)
    parts.append(f"total {t['calls']}x {_spend(t)}")
    return "model usage this run: " + " · ".join(parts)


def format_report(agg: List[Tuple[str, Dict[str, Any]]], *, by: str) -> str:
    label = _LABELS.get(by, by)
    width = max([len(label), len("TOTAL")] + [len(k) for k, _ in agg])
    header = (f"{label:<{width}}  {'calls':>5}  {'failed':>6}  {'subscr':>6}  {'prompt':>9}  "
              f"{'compl':>8}  {'seconds':>8}  {'cost':>9}")

    def line(key: str, g: Dict[str, Any]) -> str:
        uncosted = g["calls"] - g["costed_calls"]
        note = f"  ({uncosted} without cost)" if uncosted and g["costed_calls"] else ""
        cost = _money(g["cost"]) if g["costed_calls"] else "n/a"
        return (f"{key:<{width}}  {g['calls']:>5}  {g['failed']:>6}  {g['subscription']:>6}  "
                f"{g['prompt_tokens']:>9}  {g['completion_tokens']:>8}  {g['seconds']:>8.1f}  "
                f"{cost:>9}{note}")

    lines = [header] + [line(k, g) for k, g in agg]
    lines.append(line("TOTAL", totals(agg)))
    return "\n".join(lines)


def format_live_key(live: Dict[str, Any], *, attributed: float) -> str:
    """Render the OpenRouter auth/key payload next to the meter's attributed cost.

    Flags a missing key limit: ``limit: null`` means nothing caps the key's spend.
    """
    bits = []
    for label, field in (("today", "usage_daily"), ("week", "usage_weekly"),
                         ("month", "usage_monthly"), ("lifetime", "usage")):
        v = live.get(field)
        if isinstance(v, (int, float)):
            bits.append(f"{label} {_money(v)}")
    limit = live.get("limit")
    reset = live.get("limit_reset")
    if isinstance(limit, (int, float)):
        bits.append(f"limit {_money(limit)}" + (f"/{reset}" if reset else ""))
        remaining = live.get("limit_remaining")
        if isinstance(remaining, (int, float)):
            bits.append(f"remaining {_money(remaining)}")
    lines = [f"OpenRouter key (auth/key): {' · '.join(bits) if bits else 'no usage fields returned'}"]
    if not isinstance(limit, (int, float)):
        lines.append("⚠ key limit NOT SET" + (f" (reset mode: {reset})" if reset else "")
                     + " — only the prepaid credit balance caps spend.")
    daily = live.get("usage_daily")
    lines.append(f"Attributed in window: {_money(attributed)}"
                 + (f" vs key today {_money(daily)}; a gap is spend outside the window or by "
                    f"other clients of the key." if isinstance(daily, (int, float)) else ""))
    return "\n".join(lines)


def cli_main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Summarize model calls from the usage meter (state/llm_usage.jsonl).")
    win = ap.add_mutually_exclusive_group()
    win.add_argument("--hours", type=float, help="window: last N hours")
    win.add_argument("--days", type=float, help="window: last N days (default 7)")
    win.add_argument("--all", action="store_true", help="whole log, no time window")
    ap.add_argument("--by", choices=sorted(_GROUPERS), default="purpose")
    ap.add_argument("--live", action="store_true",
                    help="also fetch the OpenRouter key's usage and limit (auth/key; free)")
    ap.add_argument("--json", action="store_true", dest="as_json")
    ap.add_argument("--log", type=Path, help="override the JSONL path (default LLM_USAGE_LOG)")
    args = ap.parse_args(argv)

    if args.all:
        since = None
    elif args.hours is not None:
        since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    else:
        since = datetime.now(timezone.utc) - timedelta(days=args.days if args.days is not None else 7.0)

    rows = load_rows(args.log, since=since)
    agg = aggregate(rows, by=args.by)
    t = totals(agg)
    started = meter_started(args.log)

    live: Optional[Dict[str, Any]] = None
    live_error: Optional[str] = None
    if args.live:
        try:
            live = fetch_openrouter_key_usage()
        except Exception as exc:  # report still useful without the live half
            live_error = str(exc)[:200]

    if args.as_json:
        print(json.dumps({
            "window_since": since.isoformat() if since else None,
            "meter_started": started,
            "by": args.by,
            "groups": [{"key": k, **g} for k, g in agg],
            "total": t,
            "live": live,
            "live_error": live_error,
        }, indent=2, sort_keys=True))
        return 0

    window = f"since {since.isoformat(timespec='seconds')}" if since else "whole log"
    print(f"Model usage — {window}" + (f" (meter started {started})" if started else ""))
    if agg:
        print(format_report(agg, by=args.by))
    else:
        print("no logged calls in this window")
    if live is not None:
        print("\n" + format_live_key(live, attributed=t["cost"]))
    elif live_error is not None:
        print(f"\nOpenRouter key check failed: {live_error}")
    return 0
