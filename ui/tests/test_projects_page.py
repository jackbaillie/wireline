"""Projects page: one row per ACTIVE routing project (configs/projects.json resolved to host-aware
targets) with its host and delivered-note counts, honest unavailable rows, then a collapsed
Parked section. Read-only."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from centre import intel_bridge
from centre.views import projects as projects_view
from conftest import make_config

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)


def _ago(days):
    return (NOW - timedelta(days=days)).isoformat()


@pytest.fixture
def delivery(app):
    """The pipeline's ``project_delivery`` module; tests stub its discovery boundary."""
    config = app.config["CENTRE"]
    intel_bridge._wire(config.intel_src)
    from intel import project_delivery

    return project_delivery


def _stub_discovery(monkeypatch, project_delivery, root, *, local=(), remote=(), errors=None):
    targets = tuple(
        [project_delivery.ProjectTarget(f"server:{n}", n, "server", root) for n in local]
        + [project_delivery.ProjectTarget(f"workstation:{n}", n, "workstation",
                                          "/opt/projects", "workstation") for n in remote]
    )
    monkeypatch.setattr(
        project_delivery, "discover_project_targets",
        lambda *args, **kwargs: project_delivery.ProjectDiscovery(targets, dict(errors or {})),
    )


def _write_map(config, active, dormant=None):
    config.projects_map_path.parent.mkdir(parents=True, exist_ok=True)
    config.projects_map_path.write_text(json.dumps({
        "_comment": "not a project",
        **active,
        "_dormant": {**(dormant or {}), "_note": "ignored"},
    }), encoding="utf-8")


def _write_routing_fixture(config):
    _write_map(
        config,
        {"alpha": "Alpha routes  market\n notes.", "beta": "Beta routes security notes."},
        {"gamma": "Gamma is parked."},
    )
    conn = sqlite3.connect(config.intel_db)
    conn.execute(
        "CREATE TABLE inbox_result_actions (action_kind TEXT, destination TEXT,"
        " delivery_state TEXT, updated_at TEXT)"
    )
    conn.executemany("INSERT INTO inbox_result_actions VALUES (?, ?, ?, ?)", [
        ("send_candidate", "server:alpha", "succeeded", _ago(3)),   # host:name destination
        ("send_candidate", "alpha", "succeeded", _ago(40)),         # outside the 30-day window
        ("send_candidate", "beta", "succeeded", _ago(5)),           # bare-name destination
        ("send_candidate", "beta", "failed", _ago(0)),              # never reached the project
        ("queue", "beta", "succeeded", _ago(0)),                    # not a send
        ("send_candidate", "gamma", "succeeded", _ago(2)),          # now-parked project
    ])
    conn.commit()
    conn.close()


def _active_panel(html):
    return html.split('id="routing"', 1)[1].split('<details class="route-parked"', 1)[0]


def test_active_list_is_the_routing_map_with_local_and_remote_targets(
    client, monkeypatch, app, delivery
):
    config = app.config["CENTRE"]
    _write_routing_fixture(config)
    # discovery also finds a parked repo and an unmapped repo on this host: neither is active
    _stub_discovery(monkeypatch, delivery, config.projects_root,
                    local=("alpha", "gamma", "stray"), remote=("beta",))

    routing = projects_view.project_routing(config, now=NOW)
    shown = {p["name"]: p["host"] for p in routing["active"]}
    assert shown == {"alpha": "server", "beta": "workstation"}
    # parity: exactly the targets the send pickers and POST resolution accept
    picker = intel_bridge.active_project_targets(config).targets
    assert {(t.name, t.host) for t in picker} == set(shown.items())

    html = client.get("/projects").get_data(as_text=True)
    active = _active_panel(html)
    assert ">alpha<" in active and ">beta<" in active
    assert ">gamma<" not in active and "stray" not in active
    assert "Alpha routes market notes." in active
    beta = active.split(">beta<", 1)[1].split("</tr>", 1)[0]
    assert ">workstation<" in beta and "unreachable" not in beta
    alpha = active.split(">alpha<", 1)[1].split("</tr>", 1)[0]
    assert ">this machine<" in alpha and "server" not in alpha  # the local hostname never shows
    assert "2 receive notes · 1 on another machine" in html


def test_offline_host_marks_its_projects_unavailable(client, monkeypatch, app, delivery):
    config = app.config["CENTRE"]
    _write_routing_fixture(config)
    _stub_discovery(monkeypatch, delivery, config.projects_root,
                    local=("alpha",), errors={"workstation": "ssh timed out"})

    assert [t.name for t in intel_bridge.active_project_targets(config).targets] == ["alpha"]
    html = client.get("/projects").get_data(as_text=True)
    active = _active_panel(html)
    beta = active.split(">beta<", 1)[1].split("</tr>", 1)[0]
    assert "unreachable" in beta
    assert "No reachable machine has this project's checkout" in beta
    assert "could not reach workstation: ssh timed out" in active
    assert "2 receive notes · 1 unreachable" in html


def test_map_edit_is_active_on_the_next_request(client, monkeypatch, app, delivery):
    config = app.config["CENTRE"]
    _write_map(config, {"alpha": "Alpha."}, {"newtool": "Newtool drafts things."})
    _stub_discovery(monkeypatch, delivery, config.projects_root, local=("alpha", "newtool"))
    assert ">newtool<" not in _active_panel(client.get("/projects").get_data(as_text=True))

    _write_map(config, {"alpha": "Alpha.", "newtool": "Newtool drafts things."})
    assert ">newtool<" in _active_panel(client.get("/projects").get_data(as_text=True))


def test_projects_empty_state(client, monkeypatch, delivery, app):
    _stub_discovery(monkeypatch, delivery, app.config["CENTRE"].projects_root, local=("stray",))
    html = client.get("/projects").get_data(as_text=True)
    assert "No project receives notes yet." in html and "stray" not in html


def test_projects_no_auto_refresh(client, monkeypatch, delivery, app):
    _stub_discovery(monkeypatch, delivery, app.config["CENTRE"].projects_root)
    html = client.get("/projects").get_data(as_text=True)
    assert 'http-equiv="refresh"' not in html


def test_projects_count_line_helper_skips_absent_parts():
    local = {"host": "server", "remote": False}
    remote = {"host": "workstation", "remote": True}
    missing = {"host": None, "remote": False}
    assert projects_view.count_line([local]) == "1 receives notes"
    assert projects_view.count_line([local, remote]) == "2 receive notes · 1 on another machine"
    assert projects_view.count_line([local, remote, missing]) == (
        "3 receive notes · 1 on another machine · 1 unreachable"
    )
    assert projects_view.count_line([]) == ""


# --- delivered-note counts from the intel store ------------------------------------------------

def test_project_routing_counts_succeeded_sends_in_both_destination_formats(
    tmp_path, monkeypatch, delivery
):
    config = make_config(tmp_path)
    _write_routing_fixture(config)
    _stub_discovery(monkeypatch, delivery, config.projects_root, remote=("alpha",))
    routing = projects_view.project_routing(config, now=NOW)

    active = {p["name"]: p for p in routing["active"]}
    assert list(active) == ["alpha", "beta"]
    assert active["alpha"] == {"name": "alpha", "description": "Alpha routes market notes.",
                               "host": "workstation", "remote": True,
                               "recent": 1, "last": _ago(3)}
    assert active["beta"]["recent"] == 1 and active["beta"]["last"] == _ago(5)
    assert active["beta"]["host"] is None and active["beta"]["remote"] is False
    assert routing["dormant"] == [{"name": "gamma", "description": "Gamma is parked.",
                                   "recent": 1, "last": _ago(2)}]
    assert routing["errors"] == []


def test_project_routing_degrades_without_store_or_map(tmp_path, monkeypatch, delivery):
    config = make_config(tmp_path)
    _stub_discovery(monkeypatch, delivery, config.projects_root, local=("stray",))
    routing = projects_view.project_routing(config, now=NOW)
    assert routing["active"] == [] and routing["dormant"] == []
    assert any("could not read" in error for error in routing["errors"])
    assert any("delivery counts unavailable" in error for error in routing["errors"])


def test_parked_projects_are_collapsed_with_historical_counts(client, monkeypatch, app, delivery):
    config = app.config["CENTRE"]
    _write_routing_fixture(config)
    _stub_discovery(monkeypatch, delivery, config.projects_root, local=("alpha",))
    html = client.get("/projects").get_data(as_text=True)
    parked = html.split('<details class="route-parked">', 1)[1].split("</details>", 1)[0]
    assert "Paused projects · 1" in parked
    assert ">gamma<" in parked and "Gamma is parked." in parked
    assert ">alpha<" not in parked


WIRELINE_MD = """# Wireline list

Entries are delivered by Wireline for review.

## Inbox
### High
- [ ] **Adopt the faster cache** — swap the cache layer before the next release.
  Why: halves page latency.
  <!-- inbox-result:r-cache -->
### Medium
### Low

## Done
- [x] **Pin the parser** — pinned to 2.1.
  Done: 2026-11-08 — shipped
"""


def test_projects_show_index_facts_and_each_local_list(client, monkeypatch, app, delivery):
    config = app.config["CENTRE"]
    repo = config.projects_root / "alpha"
    (repo / ".git").mkdir(parents=True)  # a checkout delivery's real discovery finds
    (repo / "docs").mkdir()
    (repo / "docs" / "WIRELINE.md").write_text(WIRELINE_MD, encoding="utf-8")
    config.projects_map_path.parent.mkdir(parents=True, exist_ok=True)
    config.projects_map_path.write_text(json.dumps({
        "alpha": "Alpha routes caching notes.",
        "beta": "Beta lives elsewhere.",
        "_index": {"alpha": {"description": "A web shop backend.", "stack": ["python", "redis"],
                             "fileable": True}},
    }), encoding="utf-8")
    # The routing panel's discovery is stubbed; the proposal lists come from the MCP facade,
    # which runs the real local discovery over projects_root (it never uses this stub).
    _stub_discovery(monkeypatch, delivery, config.projects_root, local=("alpha",))

    html = client.get("/projects?sel=alpha&view=detail").get_data(as_text=True)
    overview = html.split('id="proposals"', 1)[1].split('id="routing"', 1)[0]
    assert "A web shop backend." in overview and '<span class="tag">redis</span>' in overview
    assert "Alpha routes caching notes." in overview
    high = overview.split(">High <", 1)[1].split("</ul>", 1)[0]
    assert '<strong class="proposal-title">Adopt the faster cache</strong>' in high
    assert "swap the cache layer before the next release." in high
    assert "halves page latency" in high and "inbox-result" not in high
    done = overview.split("Done · 1", 1)[1].split("</details>", 1)[0]
    assert '<strong class="proposal-title">Pin the parser</strong>' in done and "shipped" in done

    beta = client.get("/projects?sel=beta&view=detail").get_data(as_text=True)
    beta = beta.split('id="proposals"', 1)[1].split('id="routing"', 1)[0]
    assert "checkout isn't on this machine" in beta and "Nothing filed yet." in beta
