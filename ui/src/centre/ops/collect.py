"""Ops snapshot collection — the only place that shells out (injectable, best-effort per unit).

Scope is Wireline's own systemd **user** units and nothing else on the host: the pipeline's
units (``Config.ops_units``), ``wireline-ui.service`` and any explicitly configured extra units.
Timers come from ``systemctl --user list-timers`` filtered to those units, states from
``systemctl --user show``, and journal tails from ``journalctl --user`` — all unprivileged. Units
that are not installed are left out. A failing collector never raises — errors land in the
snapshot's `errors` list so the Ops page can show them instead of dying.
"""
from __future__ import annotations

import subprocess
from typing import Any, Callable

from . import parsers

# Long-running services worth watching even though no timer activates them.
DEFAULT_LONG_RUNNING = ("wireline-ui.service",)
_TIMEOUT = 20


def _run(cmd: list[str], run: Callable = subprocess.run) -> tuple[bool, str, str]:
    try:
        r = run(cmd, capture_output=True, text=True, timeout=_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 — collection is best-effort by design
        return False, "", f"{cmd[0]} failed to run: {exc!r}"
    if getattr(r, "returncode", 1) != 0:
        return False, "", (getattr(r, "stderr", "") or f"exit {r.returncode}").strip()[:300]
    return True, getattr(r, "stdout", "") or "", ""


def watched_units(ops_units: tuple[str, ...], extra_units: tuple[str, ...] = ()) -> list[str]:
    """The full unit names the Ops page reports on, in display order, without duplicates."""
    units: list[str] = []
    for unit in (*(f"{u}.service" for u in ops_units), *DEFAULT_LONG_RUNNING, *extra_units):
        if unit not in units:
            units.append(unit)
    return units


def collect_snapshot(
    *, ops_units: tuple[str, ...], extra_units: tuple[str, ...] = (), journal_lines: int = 8,
    run: Callable = subprocess.run,
) -> dict[str, Any]:
    """One full ops snapshot: timers, normalized services, journal tails for non-ok units."""
    errors: list[str] = []
    units = watched_units(ops_units, extra_units)
    wanted = set(units)

    ok, out, err = _run(["systemctl", "--user", "list-timers", "--all", "--output=json"], run)
    timers = [t for t in parsers.parse_timers(out) if t["activates"] in wanted] if ok else []
    if not ok:
        errors.append(f"list-timers: {err}")

    services: dict[str, Any] = {}
    for unit in units:
        ok, out, err = _run(
            ["systemctl", "--user", "show", unit,
             "--property=" + ",".join(parsers.SHOW_PROPERTIES)], run)
        if not ok:
            errors.append(f"show {unit}: {err}")
            continue
        show = parsers.parse_show(out)
        if show.get("LoadState") == "not-found":
            continue
        svc = parsers.service_status(show)
        svc["unit"] = svc["unit"] or unit
        svc["health"] = parsers.classify(svc)
        services[unit] = svc

    failures: dict[str, list[dict[str, Any]]] = {}
    for unit, svc in services.items():
        if svc["health"] == "ok":
            continue
        ok, out, err = _run(
            ["journalctl", "--user", "-u", unit, "-n", str(journal_lines),
             "-o", "json", "--no-pager"], run)
        if ok:
            failures[unit] = parsers.parse_journal(out)
        else:
            errors.append(f"journal {unit}: {err}")

    return {"timers": timers, "services": services, "failures": failures, "errors": errors}
