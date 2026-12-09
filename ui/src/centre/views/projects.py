"""Projects page — every known project, what Wireline filed into it, the alerts it sent, and
where notes go.

The project list and each project's proposals come from the pipeline's MCP query facade
(``intel_bridge.knowledge_store``: ``list_projects`` and ``list_proposals``), so the page shows
exactly what coding agents get over MCP: ``configs/projects.json`` with its ``_index`` facts, and
each local checkout's ``docs/WIRELINE.md`` split into open entries by importance and done entries.
A project that is not a local checkout shows the filings the store recorded instead. Each open
entry is dated by the store's send receipt for the Inbox result its marker names.

Below it, the routing panel (``#routing``) is the active map resolved to host-aware delivery
targets (``intel_bridge.active_project_targets``): which machine holds the checkout, what notes it
receives, and how many reached it. A project the map names but no reachable machine has is
listed as unreachable. A collapsed section lists paused ``_dormant`` projects with their
historical counts.

No daemon, no cache, no writes; the intel store is opened read-only.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from flask import Blueprint, current_app, render_template, request

from .. import activity, intel_bridge
from ..config import Config
from ..humanize import source_label

bp = Blueprint("projects", __name__)

ROUTING_WINDOW_DAYS = 30
PROPOSAL_LIMIT = 100  # entries per section; the MCP facade's own maximum
ALERT_LIMIT = 8
# (section key, heading) in the order a reader works through a list.
OPEN_SECTIONS = (("high", "High"), ("medium", "Medium"), ("low", "Low"),
                 ("loose", "Not yet sorted"))
IMPORTANCE_RANK = {key: rank for rank, (key, _label) in enumerate(OPEN_SECTIONS)}
_TITLE = re.compile(r"\*\*(.+?)\*\*")
_MARKER = re.compile(r"^\s*<!--.*-->\s*$")
_FIELD = re.compile(r"^(Source|Evidence):\s*(.*)$", re.IGNORECASE)
_SOURCE = re.compile(r"^(?:feed:\s*)?([a-z][a-z0-9_]*)(?:\s*\((.+)\))?$")
_URL = re.compile(r"https?://\S+")


def entry_body(text: str) -> str:
    """A list entry block as markdown, without its checkbox, bold title and ownership marker."""
    lines = (text or "").splitlines()
    if not lines:
        return ""
    first = _TITLE.sub("", lines[0][6:], count=1).strip().lstrip("—–-:").strip()
    rest = [line.strip() for line in lines[1:] if not _MARKER.match(line)]
    return "\n".join(part for part in (first, *rest) if part)


def _source_text(raw: str) -> str:
    """'feed: x_list (edge-list)' -> 'X list · edge-list'; anything else stays as written."""
    match = _SOURCE.match(raw.strip())
    if not match:
        return raw.strip()
    kind, detail = match.groups()
    return " · ".join(part for part in (source_label(kind), detail) if part)


def entry_view(row: dict[str, Any]) -> dict[str, Any]:
    """One list entry for the template: the prose body, plus its ``Source:`` line in plain words
    and its ``Evidence:`` links lifted out of the prose into the entry's footer."""
    body_lines: list[str] = []
    source = ""
    evidence: list[str] = []
    for line in entry_body(str(row.get("text") or "")).splitlines():
        field = _FIELD.match(line)
        if field and field.group(1).lower() == "source":
            source = _source_text(field.group(2))
        elif field:
            evidence.extend(url.rstrip(".,;)") for url in _URL.findall(field.group(2)))
        else:
            body_lines.append(line)
    return {**row, "body": "\n".join(body_lines), "source": source, "evidence": evidence}


def _proposal_view(raw: dict[str, Any], filed: dict[str, str]) -> dict[str, Any]:
    """One ``list_proposals`` entry shaped for the template: open sections with rendered
    bodies, counts and filing dates, done entries newest first, or the store's filing receipts."""
    view = dict(raw)
    if not raw.get("available"):
        view["open_total"] = len(raw.get("filed") or [])
        view["high_total"] = sum(1 for f in raw.get("filed") or [] if f.get("importance") == "high")
        return view
    open_rows = raw.get("open") or {}
    counts = raw.get("counts") or {}
    view["sections"] = [
        {"key": key, "label": label, "count": counts.get(key, 0),
         "entries": [{**entry_view(row), "filed_at": filed.get(str(row.get("result_id") or ""), "")}
                     for row in open_rows.get(key, [])]}
        for key, label in OPEN_SECTIONS
        if open_rows.get(key)
    ]
    view["open_total"] = sum(counts.get(key, 0) for key, _label in OPEN_SECTIONS)
    view["high_total"] = counts.get("high", 0)
    view["done"] = [entry_view(row) for row in raw.get("done") or []]
    view["done_total"] = counts.get("done", 0)
    return view


def _filing_dates(intel_db: Path, result_ids: Iterable[str]) -> dict[str, str]:
    """``{result_id: newest succeeded send/queue time}`` for the given Inbox results; an absent
    or older store degrades to no dates."""
    ids = sorted({rid for rid in result_ids if rid})
    if not ids or not Path(intel_db).exists():
        return {}
    try:
        conn = sqlite3.connect(f"file:{intel_db}?mode=ro", uri=True, timeout=5)
        try:
            rows = conn.execute(
                "SELECT result_id, MAX(updated_at) FROM inbox_result_actions "
                "WHERE action_kind IN ('send_candidate', 'queue') AND delivery_state = 'succeeded' "
                f"AND result_id IN ({','.join('?' * len(ids))}) GROUP BY result_id",
                ids,
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return {str(rid): str(at) for rid, at in rows}


def project_overview(config: Config) -> dict[str, Any]:
    """Every project ``list_projects`` knows, most active first, each with its proposals
    (``None`` for paused projects). Failures degrade into ``errors`` or the project's own
    ``proposal_error``; the page always renders."""
    errors: list[str] = []
    raw_lists: dict[str, dict[str, Any]] = {}
    try:
        with intel_bridge.knowledge_store(config) as store:
            projects = store.list_projects()
            for project in projects:
                project["proposals"] = None
                project["proposal_error"] = ""
                if project["status"] == "dormant":
                    continue
                try:
                    raw_lists[project["name"]] = store.list_proposals(
                        project=project["name"], limit=PROPOSAL_LIMIT)[0]
                except Exception as exc:  # one unreadable list must not hide the others
                    project["proposal_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # broken intel import or unreadable store: show it, keep the page
        projects = []
        errors.append(f"Could not load the project list: {type(exc).__name__}: {exc}")
    filed = _filing_dates(config.intel_db, (
        str(row.get("result_id") or "")
        for raw in raw_lists.values()
        for rows in (raw.get("open") or {}).values()
        for row in rows
    ))
    for project in projects:
        if project["name"] in raw_lists:
            project["proposals"] = _proposal_view(raw_lists[project["name"]], filed)
    return {"projects": projects, "errors": errors}


def newest_proposals(projects: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Open proposals across every project: newest filing day first, then by importance. Each row
    names its project and importance; receipts from projects without a local list count too."""
    rows: list[dict[str, Any]] = []
    for project in projects:
        pr = project.get("proposals")
        if not pr:
            continue
        if pr.get("available"):
            for section in pr.get("sections") or []:
                rows.extend({**entry, "project": project["name"], "importance": section["key"],
                             "importance_label": section["label"]}
                            for entry in section["entries"])
        else:
            rows.extend({"title": f.get("title") or "", "body": f.get("decision_question") or "",
                         "source": "", "evidence": [], "filed_at": f.get("filed_at") or "",
                         "project": project["name"], "importance": f.get("importance") or "medium",
                         "importance_label": dict(OPEN_SECTIONS).get(
                             f.get("importance") or "medium", "Medium")}
                        for f in pr.get("filed") or [])
    # newest filing day first; within a day the most important first
    rows.sort(key=lambda row: IMPORTANCE_RANK.get(row["importance"], len(OPEN_SECTIONS)))
    rows.sort(key=lambda row: (row["filed_at"] or "")[:10], reverse=True)
    return rows[:limit]


def count_line(rows: list[dict]) -> str:
    """'3 receive notes · 1 on another machine · 1 unreachable' — only what's actually present."""
    parts = [f"{len(rows)} receive{'s' if len(rows) == 1 else ''} notes"] if rows else []
    if (remote := sum(1 for row in rows if row["remote"])):
        parts.append(f"{remote} on another machine")
    if (unavailable := sum(1 for row in rows if not row["host"])):
        parts.append(f"{unavailable} unreachable")
    return " · ".join(parts)


def _parse_time(value: object) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _delivery_rows(intel_db: Path) -> list[tuple[str, str]]:
    """``(project, updated_at)`` per succeeded Inbox send-to-project action (``host:name`` or a
    bare name)."""
    if not Path(intel_db).exists():
        raise FileNotFoundError(f"intel store not found at {intel_db}")
    conn = sqlite3.connect(f"file:{intel_db}?mode=ro", uri=True, timeout=5)
    try:
        sent = conn.execute(
            "SELECT destination, updated_at FROM inbox_result_actions "
            "WHERE action_kind = 'send_candidate' AND delivery_state = 'succeeded'"
        ).fetchall()
    finally:
        conn.close()
    return [(str(destination).rpartition(":")[2], str(at)) for destination, at in sent]


def delivery_stats(rows: list[tuple[str, str]], now: datetime) -> dict[str, dict[str, Any]]:
    """``{project: {"recent": notes in the window, "last": newest ISO timestamp}}``."""
    cutoff = now - timedelta(days=ROUTING_WINDOW_DAYS)
    stats: dict[str, dict[str, Any]] = {}
    newest: dict[str, datetime] = {}
    for project, at in rows:
        when = _parse_time(at)
        if when is None:
            continue
        entry = stats.setdefault(project, {"recent": 0, "last": None})
        if when >= cutoff:
            entry["recent"] += 1
        if project not in newest or when > newest[project]:
            newest[project], entry["last"] = when, at
    return stats


def project_routing(config: Config, *, now: Optional[datetime] = None) -> dict[str, Any]:
    """Active routing projects with their machine and delivered-note counts, then paused
    projects with their historical counts. Every source degrades on its own into ``errors``;
    the panel always renders."""
    now = now or datetime.now(timezone.utc)
    errors: list[str] = []
    path = Path(config.projects_map_path)
    dormant_raw: object = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        dormant_raw = raw.get("_dormant", {}) if isinstance(raw, dict) else {}
    except (OSError, ValueError) as exc:
        errors.append(f"could not read {path}: {exc}")
    try:
        active = intel_bridge.active_project_map(config)
    except Exception as exc:  # broken intel import: show the error, keep the page
        active = {}
        errors.append(f"could not load the project map: {type(exc).__name__}: {exc}")
    try:
        discovery = intel_bridge.active_project_targets(config)
        targets = {target.name: target for target in discovery.targets}
        errors.extend(f"could not reach {host}: {error}"
                      for host, error in sorted(discovery.errors.items()))
    except Exception as exc:
        targets = {}
        errors.append(f"could not look for project checkouts: {type(exc).__name__}: {exc}")
    try:
        stats = delivery_stats(_delivery_rows(config.intel_db), now)
    except (sqlite3.Error, OSError) as exc:
        stats = {}
        errors.append(f"delivery counts unavailable: {exc}")

    empty = {"recent": 0, "last": None}
    dormant = {
        name: " ".join(value.split())
        for name, value in (dormant_raw.items() if isinstance(dormant_raw, dict) else ())
        if isinstance(value, str) and not name.startswith("_")
    }
    return {
        "path": str(path),
        "file": path.name,
        "window_days": ROUTING_WINDOW_DAYS,
        "active": [
            {"name": name, "description": description,
             "host": target.host if target else None,
             "remote": bool(target and target.ssh_target),
             **stats.get(name, empty)}
            for name, description in sorted(active.items())
            for target in [targets.get(name)]
        ],
        "dormant": [
            {"name": name, "description": description, **stats.get(name, empty)}
            for name, description in sorted(dormant.items())
        ],
        "errors": errors,
    }


@bp.get("/projects")
def projects_page():
    config = current_app.config["CENTRE"]
    overview = project_overview(config)
    projects = overview["projects"]
    sel = request.args.get("sel", "")
    selected = next((p for p in projects if p["name"] == sel), projects[0] if projects else None)
    view = "detail" if request.args.get("view") == "detail" else "list"
    routing = project_routing(config)
    alerts = activity.recent_alerts(config, limit=ALERT_LIMIT)
    open_total = sum((p["proposals"] or {}).get("open_total", 0) for p in projects)
    return render_template("projects.html", count_line=count_line(routing["active"]),
                           routing=routing, projects=projects, overview_errors=overview["errors"],
                           selected=selected, view=view, alerts=alerts, open_total=open_total)
