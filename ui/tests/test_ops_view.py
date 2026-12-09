import copy
import sqlite3
import subprocess

import pytest

from centre.db import CentreDB
from centre import create_app
from centre.config import DEFAULT_OPS_UNITS
from conftest import SNAPSHOT, make_config


PIPELINE_UNITS = ["wireline-collect", "wireline-inbox-analyze", "wireline-triage"]


def _pipeline_snapshot() -> dict:
    """A snapshot copy with three pipeline timers and their services."""
    snap = copy.deepcopy(SNAPSHOT)
    snap["timers"] = [
        {"unit": f"{u}.timer", "activates": f"{u}.service",
         "next": "2026-07-03T18:00:00+00:00", "last": "2026-07-03T06:00:01+00:00"}
        for u in PIPELINE_UNITS
    ]
    snap["services"] = {
        f"{u}.service": {
            "unit": f"{u}.service", "description": f"{u} description", "result": "success",
            "active_state": "inactive", "sub_state": "dead",
            "last_start": "2026-07-03T06:00:01+00:00", "last_exit": "2026-07-03T06:04:09+00:00",
            "exit_status": 0, "n_restarts": 0, "health": "ok",
        }
        for u in PIPELINE_UNITS
    }
    snap["services"]["wireline-ui.service"] = SNAPSHOT["services"]["wireline-ui.service"]
    snap["failures"] = {}
    return snap


def _client_for(tmp_path, snapshot):
    config = make_config(tmp_path)
    db = CentreDB(config.centre_db)
    db.save_snapshot("ops", snapshot)
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    return client


@pytest.mark.parametrize("path", [":memory:", ""])
def test_centre_db_requires_a_file(path):
    with pytest.raises(ValueError, match="requires a file-backed SQLite database"):
        CentreDB(path)


def test_ops_renders_snapshot(client):
    r = client.get("/ops")
    html = r.data.decode()
    assert r.status_code == 200
    assert "1 failing" in html                       # verdict counts broken.service
    assert "wireline-collect.service" in html
    assert "boom" in html                            # journal tail surfaced
    assert "wireline-ui.service" in html             # standalone service section
    assert "items / 24h" in html and "123" in html   # vitals strip
    assert "4m 08s" in html                          # run duration computed


def test_ops_empty_state(tmp_path):
    config = make_config(tmp_path)
    app = create_app(config, db=CentreDB(config.centre_db))   # no snapshot saved
    app.config["TESTING"] = True
    client = app.test_client()
    r = client.get("/ops")
    assert r.status_code == 200
    assert b"No snapshot yet" in r.data


def test_refresh_collects_and_redirects(app, client):
    calls = []
    app.config["OPS_REFRESH"] = lambda: calls.append(1)
    r = client.post("/ops/refresh")
    assert r.status_code == 302
    assert calls == [1]


def test_topbar_next_is_the_collect_timer_not_the_soonest(tmp_path):
    """Regression: 'next run' sits beside the last-collect age — it must be the COLLECT timer's
    next fire, not whichever pipeline timer happens to fire soonest."""
    from centre.views.ops import topbar_status
    config = make_config(tmp_path)
    db = CentreDB(config.centre_db)
    db.save_snapshot("ops", {
        "timers": [
            {"unit": "wireline-triage.timer", "activates": "wireline-triage.service",
             "next": "2026-07-10T02:53:30+00:00"},                      # sooner, other unit
            {"unit": "wireline-collect.timer", "activates": "wireline-collect.service",
             "next": "2026-07-10T06:00:00+00:00"},
        ],
        "services": {"wireline-collect.service": {"last_start": "2026-07-09T18:00:01+00:00"}},
    })
    status = topbar_status(db)
    assert status["next"] == "2026-07-10T06:00:00+00:00"
    assert status["collect"] == "2026-07-09T18:00:01+00:00"


def test_run_now_starts_allowlisted_unit_and_records_audit(app, client, monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr("centre.views.ops.subprocess.run", fake_run)
    r = client.post("/ops/run/wireline-collect")
    assert r.status_code == 302
    assert r.headers["Location"].endswith("/ops")

    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == ["systemctl", "--user", "start", "wireline-collect.service"]
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["timeout"] == 15

    conn = sqlite3.connect(app.config["CENTRE_DB"].path)
    row = conn.execute("SELECT action, detail FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    assert row == ("ops.run", "wireline-collect")

    html = client.get("/ops").data.decode()
    assert "Started wireline-collect" in html


def test_run_now_accepts_explicit_service_suffix(client, monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr("centre.views.ops.subprocess.run", fake_run)
    r = client.post("/ops/run/wireline-triage.service")
    assert r.status_code == 302
    assert calls == [["systemctl", "--user", "start", "wireline-triage.service"]]


def test_run_now_rejects_non_allowlisted_unit(client, monkeypatch):
    calls = []
    monkeypatch.setattr("centre.views.ops.subprocess.run",
                         lambda *a, **k: calls.append(1))
    r = client.post("/ops/run/ssh")
    assert r.status_code == 404
    assert calls == []


def test_run_now_failure_flashes_stderr_and_still_redirects(client, monkeypatch):
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 1, stdout="", stderr="Job for wireline-triage.service failed.\n"
        )

    monkeypatch.setattr("centre.views.ops.subprocess.run", fake_run)
    r = client.post("/ops/run/wireline-triage")
    assert r.status_code == 302

    html = client.get("/ops").data.decode()
    assert "Job for wireline-triage.service failed." in html


def test_run_now_rejects_get(client):
    r = client.get("/ops/run/wireline-collect")
    assert r.status_code == 405


def test_ops_timers_show_their_systemd_description(tmp_path):
    client = _client_for(tmp_path, _pipeline_snapshot())
    html = client.get("/ops").data.decode()
    for unit in PIPELINE_UNITS:
        assert f'<span class="desc">{unit} description</span>' in html


def test_ops_run_button_only_on_ops_units(tmp_path):
    """Pipeline timers get a Run-now action; the always-on UI service is shown but not runnable."""
    client = _client_for(tmp_path, _pipeline_snapshot())
    html = client.get("/ops").data.decode()
    assert "wireline-ui.service" in html
    assert 'action="/ops/run/wireline-ui"' not in html
    for unit in PIPELINE_UNITS:
        assert f'action="/ops/run/{unit}"' in html


def test_run_now_button_renders_for_allowlisted_unit(client):
    html = client.get("/ops").data.decode()
    assert 'action="/ops/run/wireline-collect"' in html
    assert "Run now" in html


def test_units_outside_ops_units_rejected_on_ops_run(client, monkeypatch):
    calls = []
    monkeypatch.setattr("centre.views.ops.subprocess.run", lambda *a, **k: calls.append(1))
    for unit in ("backup-report", "wireline-ui", "broken"):
        r = client.post(f"/ops/run/{unit}")
        assert r.status_code == 404
    assert calls == []


def test_configured_ops_units_are_the_run_allowlist(tmp_path, monkeypatch):
    from dataclasses import replace

    config = replace(make_config(tmp_path), ops_units=("backup-report",))
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr("centre.views.ops.subprocess.run", fake_run)
    assert client.post("/ops/run/wireline-collect").status_code == 404
    assert client.post("/ops/run/backup-report").status_code == 302
    assert calls == [["systemctl", "--user", "start", "backup-report.service"]]
    assert "wireline-collect" in DEFAULT_OPS_UNITS


def test_calibration_sync_run_shows_result_and_records_audit(app, client):
    app.config["OPS_CALIBRATE_SYNC"] = True
    app.config["OPS_CALIBRATE"] = lambda: "sample calibration review text"
    r = client.post("/ops/calibrate")
    assert r.status_code == 302
    assert r.headers["Location"].endswith("/ops")

    conn = sqlite3.connect(app.config["CENTRE_DB"].path)
    row = conn.execute("SELECT action, detail FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    assert row == ("ops.calibrate", "")

    html = client.get("/ops").data.decode()
    assert "sample calibration review text" in html
    assert "done" in html


def test_calibration_panel_with_no_prior_run_shows_only_button(client):
    html = client.get("/ops").data.decode()
    assert "Review calibration" in html
    assert 'action="/ops/calibrate"' in html
    assert "calib-status" not in html


def test_no_installed_units_is_not_called_running(tmp_path):
    snap = copy.deepcopy(SNAPSHOT)
    snap["timers"], snap["services"], snap["failures"] = [], {}, {}
    html = _client_for(tmp_path, snap).get("/ops").data.decode()
    assert "Everything is running" not in html
    assert "All running" not in html
    assert "No scheduled jobs installed" in html


def test_demo_mode_never_starts_a_unit(tmp_path, monkeypatch):
    import dataclasses

    started = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: started.append(a))
    config = dataclasses.replace(make_config(tmp_path), demo=True)
    db = CentreDB(config.centre_db)
    db.save_snapshot("ops", _pipeline_snapshot())
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    assert "Run now" not in client.get("/ops").data.decode()
    assert client.post("/ops/run/wireline-collect").status_code == 403
    assert started == []


def test_page_views_never_create_a_missing_store(tmp_path):
    config = make_config(tmp_path)
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    for page in ("/", "/inbox", "/library", "/today"):
        assert client.get(page).status_code == 200, page
    assert not config.intel_db.exists()
