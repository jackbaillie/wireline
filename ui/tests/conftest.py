import pytest
from flask import Flask
from flask.testing import FlaskClient
from werkzeug.datastructures import Headers

from centre import create_app
from centre.config import Config
from centre.db import CentreDB


SNAPSHOT = {
    "timers": [
        {
            "unit": "wireline-collect.timer",
            "activates": "wireline-collect.service",
            "next": "2026-07-03T18:00:00+00:00",
            "last": "2026-07-03T06:00:01+00:00",
        },
        {
            "unit": "broken.timer",
            "activates": "broken.service",
            "next": "2026-07-03T20:00:00+00:00",
            "last": "2026-07-03T08:00:00+00:00",
        },
    ],
    "services": {
        "wireline-collect.service": {
            "unit": "wireline-collect.service",
            "description": "collect",
            "result": "success",
            "active_state": "inactive",
            "sub_state": "dead",
            "last_start": "2026-07-03T06:00:01+00:00",
            "last_exit": "2026-07-03T06:04:09+00:00",
            "exit_status": 0,
            "n_restarts": 0,
            "health": "ok",
        },
        "broken.service": {
            "unit": "broken.service",
            "description": "it broke",
            "result": "exit-code",
            "active_state": "failed",
            "sub_state": "failed",
            "last_start": "2026-07-03T08:00:00+00:00",
            "last_exit": "2026-07-03T08:00:05+00:00",
            "exit_status": 1,
            "n_restarts": 0,
            "health": "fail",
        },
        "wireline-ui.service": {
            "unit": "wireline-ui.service",
            "description": "centre",
            "result": "success",
            "active_state": "active",
            "sub_state": "running",
            "last_start": "2026-07-01T00:00:00+00:00",
            "last_exit": None,
            "exit_status": 0,
            "n_restarts": 0,
            "health": "ok",
        },
    },
    "failures": {
        "broken.service": [
            {"at": "2026-07-03T08:00:05+00:00", "priority": 3, "message": "boom"},
        ],
    },
    "errors": [],
    "vitals": {
        "items_24h": 123,
        "inbox_results_pending": 7,
        "lanes": [{"kind": "rss", "last": "2026-07-03T06:00:00+00:00"}],
    },
}


def make_config(tmp_path) -> Config:
    project_hosts_config = tmp_path / "configs/project-hosts.json"
    project_hosts_config.parent.mkdir(parents=True, exist_ok=True)
    project_hosts_config.write_text(
        '{"hosts":{},"canonical_hosts":{},"excluded_repos":[]}\n',
        encoding="utf-8",
    )
    return Config(
        secret_key="test-secret",
        centre_db=tmp_path / "centre.sqlite3",
        intel_db=tmp_path / "missing-intel.sqlite3",
        intel_state_dir=tmp_path,
        projects_root=tmp_path / "projects",  # never append to real repos in tests
        project_hosts_config=project_hosts_config,
        projects_map_path=tmp_path / "configs/projects.json",
        profile_path=tmp_path / "configs/profile.md",
        sources_config_path=tmp_path / "configs/sources.json",
    )


class CsrfClient(FlaskClient):
    """Test client that sends the session's CSRF token on state-changing requests, as the UI's
    own forms do. Tests of the guard itself use a plain ``FlaskClient``."""

    def open(self, *args, **kwargs):
        if (kwargs.get("method") or "GET").upper() not in ("GET", "HEAD", "OPTIONS"):
            with self.session_transaction() as sess:
                token = sess.setdefault("csrf", "test-csrf-token")
            headers = Headers(kwargs.get("headers"))
            headers.setdefault("X-CSRF-Token", token)
            kwargs["headers"] = headers
        return super().open(*args, **kwargs)


@pytest.fixture(autouse=True)
def _csrf_aware_test_client(monkeypatch):
    monkeypatch.setattr(Flask, "test_client_class", CsrfClient)


@pytest.fixture(autouse=True)
def _server_is_this_host(monkeypatch):
    """UI tests model the host named "server" as this host; never depend on the hostname.

    ``intel.mcp_server`` binds ``discover_project_targets`` by name at import. Import it here,
    before any test stubs ``project_delivery.discover_project_targets``: otherwise the first test
    to open the MCP facade under a stub fixes that stub (and its temp root) for every later test.
    """
    from centre.intel_bridge import _wire

    _wire(Config.intel_src)
    import intel.mcp_server  # noqa: F401 — see above
    from intel import project_delivery

    monkeypatch.setattr(project_delivery, "LOCAL_HOST", "server")


@pytest.fixture
def app(tmp_path):
    config = make_config(tmp_path)
    db = CentreDB(config.centre_db)
    db.save_snapshot("ops", SNAPSHOT)
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    app.config["OPS_REFRESH"] = lambda: db.save_snapshot("ops", SNAPSHOT)
    return app


@pytest.fixture
def client(app):
    return app.test_client()
