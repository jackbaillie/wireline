"""collect_snapshot with an injected subprocess; vitals against a real tmp sqlite."""

import json
import sqlite3
from types import SimpleNamespace

from centre.ops.collect import collect_snapshot
from centre.vitals import collect_vitals

OPS_UNITS = ("wireline-collect", "wireline-triage")


def _timer(name: str) -> dict:
    return {"next": 1783093604669150, "last": 1783093544660466,
            "unit": f"{name}.timer", "activates": f"{name}.service"}


# The user manager's list-timers also carries timers Wireline does not own.
TIMERS = json.dumps([_timer("wireline-collect"), _timer("logrotate"), _timer("other-project")])
SHOW_FAIL = (
    "Result=exit-code\nNRestarts=0\nExecMainStartTimestamp=\nExecMainExitTimestamp=\n"
    "ExecMainStatus=1\nId={unit}\nDescription=d\nLoadState=loaded\nActiveState=failed\n"
    "SubState=failed"
)
SHOW_OK = (
    "Result=success\nNRestarts=0\nExecMainStartTimestamp=\nExecMainExitTimestamp=\n"
    "ExecMainStatus=0\nId={unit}\nDescription=d\nLoadState=loaded\nActiveState=active\n"
    "SubState=running"
)
SHOW_MISSING = "Id={unit}\nLoadState=not-found\nActiveState=inactive\nSubState=dead"
JOURNAL_LINE = json.dumps(
    {"MESSAGE": "kaput", "PRIORITY": "3", "__REALTIME_TIMESTAMP": "1783058649603868"}
)


def _fake_run(calls: list):
    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["systemctl", "--user", "list-timers"]:
            return SimpleNamespace(returncode=0, stdout=TIMERS, stderr="")
        if cmd[:3] == ["systemctl", "--user", "show"]:
            unit = cmd[3]
            tmpl = {"wireline-collect.service": SHOW_FAIL,
                    "wireline-triage.service": SHOW_MISSING}.get(unit, SHOW_OK)
            return SimpleNamespace(returncode=0, stdout=tmpl.format(unit=unit), stderr="")
        if cmd[:4] == ["journalctl", "--user", "-u", "wireline-collect.service"]:
            return SimpleNamespace(returncode=0, stdout=JOURNAL_LINE, stderr="")
        raise AssertionError(f"unexpected cmd {cmd}")
    return run


def test_collect_snapshot_reports_only_wireline_user_units():
    calls: list = []
    snap = collect_snapshot(ops_units=OPS_UNITS, extra_units=("extra.service",),
                            run=_fake_run(calls))
    assert snap["errors"] == []
    # foreign timers on the same manager never reach the snapshot
    assert [t["unit"] for t in snap["timers"]] == ["wireline-collect.timer"]
    # ops units + wireline-ui + the configured extra; the uninstalled triage unit is left out
    assert list(snap["services"]) == [
        "wireline-collect.service", "wireline-ui.service", "extra.service"]
    assert snap["services"]["wireline-collect.service"]["health"] == "fail"
    assert snap["services"]["extra.service"]["health"] == "ok"
    # journal fetched ONLY for the failing unit
    assert list(snap["failures"]) == ["wireline-collect.service"]
    assert snap["failures"]["wireline-collect.service"][0]["message"] == "kaput"
    # every command targets the user manager, unprivileged, and never touches a foreign unit
    flat = [arg for cmd in calls for arg in cmd]
    assert "sudo" not in flat
    assert all(cmd[1] == "--user" for cmd in calls)
    assert not any("logrotate" in a or "other-project" in a for a in flat)


def test_collect_survives_broken_systemctl():
    def bad_run(cmd, **kw):
        raise OSError("no systemctl here")

    snap = collect_snapshot(ops_units=OPS_UNITS, run=bad_run)
    assert snap["timers"] == [] and snap["services"] == {}
    assert snap["errors"]  # surfaced, not raised


def test_vitals_reads_store(tmp_path):
    db = tmp_path / "intel.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE items (id TEXT, source_kind TEXT, captured_at TEXT)")
    conn.execute("INSERT INTO items VALUES ('1', 'rss', '2099-01-01T00:00:00+00:00')")
    conn.execute(
        "CREATE TABLE inbox_results ("
        "id TEXT, review_state TEXT, inbox_admission TEXT, archived_at TEXT)"
    )
    conn.executemany(
        "INSERT INTO inbox_results VALUES (?, ?, ?, ?)",
        [
            ("r1", "new", "decision", None),
            ("r2", "new", "reference", None),
            ("r3", "new", "decision", "2026-07-03T00:00:00+00:00"),
            ("r4", "kept", "decision", None),
        ],
    )
    conn.commit()
    conn.close()

    v = collect_vitals(db)
    assert v["items_24h"] == 1
    assert v["inbox_results_pending"] == 1
    assert v["lanes"] == [{"kind": "rss", "last": "2099-01-01T00:00:00+00:00"}]


def test_vitals_missing_store_degrades(tmp_path):
    v = collect_vitals(tmp_path / "nope.sqlite3")
    assert "error" in v
