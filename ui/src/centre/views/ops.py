"""Ops page — 'is everything actually running?' answered in one glance.

Renders the latest poller snapshot (never collects inline on GET, so the page is instant);
the Refresh button POSTs a synchronous collection cycle. Answer-first layout: verdict strip,
then failures (only when they exist), then timers, services, and lane freshness.
"""
from __future__ import annotations

import subprocess
import threading
from typing import Any

from flask import Blueprint, abort, current_app, flash, redirect, render_template, url_for

from .. import humanize, intel_bridge

bp = Blueprint("ops", __name__)
bp.add_app_template_filter(humanize.rel_time, "ago")
bp.add_app_template_filter(humanize.clock, "clock")
bp.add_app_template_filter(humanize.rel_compact, "age")
bp.add_app_template_filter(lambda u: (u or "").removesuffix(".service"), "svcbase")


def verdict(services: dict[str, Any]) -> dict[str, Any]:
    """The one-glance health call over the snapshot's services (shared with the Home dashboard).
    ``none``: no unit is installed, so nothing can be called running."""
    fails = sorted(u for u, s in services.items() if s.get("health") == "fail")
    warns = sorted(u for u, s in services.items() if s.get("health") == "warn")
    return {"fails": fails, "warns": warns, "none": not services,
            "ok": bool(services) and not fails and not warns}


def topbar_status(db) -> dict[str, Any]:
    """The shell top bar's status cluster: last collect run, one health LED, next collect fire.

    Reads the same Ops snapshot every page already trusts (never collects inline — the bar must
    cost one SQLite read). ``{"have": False}`` when no snapshot exists yet; each field is
    independently optional so the bar degrades to fewer readouts, never breaks.

    "next" is the COLLECT timer's next fire specifically — the label reads "next run" beside
    the last-collect age, so the soonest of all the pipeline's timers would be the wrong fire.
    """
    snap = db.latest_snapshot("ops")
    if snap is None:
        return {"have": False}
    payload = snap["payload"]
    services = payload.get("services", {})
    v = verdict(services)
    collect = nxt = None
    for t in payload.get("timers", []):
        if "collect" in (t.get("activates") or ""):
            collect = services.get(t.get("activates"), {}).get("last_start")
            nxt = t.get("next")
            break
    return {"have": True,
            "led": ("none" if v["none"] else "ok" if v["ok"]
                    else "fail" if v["fails"] else "warn"),
            "collect": collect,
            "next": nxt}


@bp.app_context_processor
def _inject_topbar() -> dict[str, Any]:
    """Every page renders the shell's status cluster; a failed read degrades to an empty bar."""
    db = current_app.config.get("CENTRE_DB")
    try:
        return {"topbar": topbar_status(db) if db else {"have": False}}
    except Exception:  # noqa: BLE001 — the shell must render over a broken snapshot store
        current_app.logger.exception("topbar: ops snapshot read failed")
        return {"topbar": {"have": False}}


@bp.get("/ops")
def ops_page():
    config = current_app.config["CENTRE"]
    db = current_app.config["CENTRE_DB"]
    calibration = db.latest_calibration()
    snap = db.latest_snapshot("ops")
    if snap is None:
        return render_template("ops.html", snapshot=None, calibration=calibration)
    payload = snap["payload"]
    services = payload.get("services", {})
    timers = sorted(payload.get("timers", []), key=lambda t: t.get("next") or "9999")
    for t in timers:  # attach the activated service's status to its timer row
        svc = services.get(t.get("activates", ""), {})
        t["svc"] = svc
        t["duration"] = humanize.duration(svc.get("last_start"), svc.get("last_exit"))
    timer_units = {t.get("activates") for t in timers}
    standalone = {u: s for u, s in sorted(services.items()) if u not in timer_units}
    return render_template(
        "ops.html",
        snapshot=snap,
        verdict=verdict(services),
        timers=timers,
        standalone=standalone,
        failures=payload.get("failures", {}),
        vitals=payload.get("vitals", {}),
        errors=payload.get("errors", []),
        runnable=frozenset() if config.demo else frozenset(config.ops_units),
        calibration=calibration,
    )


@bp.post("/ops/refresh")
def ops_refresh():
    current_app.config["OPS_REFRESH"]()
    return redirect(url_for("ops.ops_page"))


def run_unit(db, unit: str, allowed: frozenset[str]) -> tuple[bool, str]:
    """Fire-and-forget ``systemctl --user start`` for one allowlisted oneshot, so a failed or
    skipped run can be retried without a shell. `start` returns as soon as systemd has queued the
    job, not when the unit exits. A URL can never fire a unit outside ``allowed``.

    Returns ``(ok, flash_message)``; 404s (via Flask's ``abort``) on a non-allowlisted unit."""
    name = unit.removesuffix(".service")
    if name not in allowed:
        abort(404)
    result = subprocess.run(
        ["systemctl", "--user", "start", f"{name}.service"],
        capture_output=True, text=True, timeout=15,
    )
    db.record_audit("ops.run", name)
    if result.returncode == 0:
        return True, f"Started {name} — watch Ops/journal for the result."
    tail = (result.stderr or "").strip().splitlines()
    return False, (tail[-1] if tail else f"Failed to start {name}.")


@bp.post("/ops/run/<unit>")
def ops_run(unit: str):
    config = current_app.config["CENTRE"]
    db = current_app.config["CENTRE_DB"]
    if config.demo:  # the demo UI must never start the machine's real units
        abort(403)
    ok, message = run_unit(db, unit, frozenset(config.ops_units))
    flash(message, "ok" if ok else "warn")
    return redirect(url_for("ops.ops_page"))


def _do_calibrate(config, db, runner) -> None:
    """Run the calibration `runner`, recording its outcome for the Ops panel to pick up.

    Called either inline (sync test path) or off a daemon thread (real POST) — either way it
    opens its own short-lived CentreDB connection per call, so no cursor crosses threads."""
    try:
        result = runner()
        db.set_calibration("done", result)
    except Exception as exc:  # noqa: BLE001 — advisory review, never crash the request/thread
        db.set_calibration("error", str(exc))


@bp.post("/ops/calibrate")
def ops_calibrate():
    """Kick off a scorer-calibration review over the intel store. Advisory only — nothing here
    changes the scorer; the operator reads the result and decides whether to retune."""
    config = current_app.config["CENTRE"]
    db = current_app.config["CENTRE_DB"]
    db.record_audit("ops.calibrate")
    runner = current_app.config.get("OPS_CALIBRATE") or (
        lambda: intel_bridge.run_calibration_review(config))
    if current_app.config.get("OPS_CALIBRATE_SYNC"):
        _do_calibrate(config, db, runner)
        flash("Calibration review complete.", "ok")
    else:
        db.set_calibration("running")
        threading.Thread(target=_do_calibrate, args=(config, db, runner), daemon=True).start()
        flash("Calibration review started — refresh Ops in a bit for the result.", "ok")
    return redirect(url_for("ops.ops_page"))
