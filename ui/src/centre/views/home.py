"""Home (``/``) — what Wireline did for you lately, answer first.

Leads with the newest proposals filed into your project repos and the urgent alerts sent to
Telegram, then recent saves, the Inbox queue and today's brief. It takes no actions and performs
no writes. Every section reuses its owning page's bounded data path (Projects' proposal lists,
the alert ledger, Library briefs and references, Inbox counts) and degrades to an informative
empty state over an empty or locked store. ``/dashboard`` redirects here.
"""
from __future__ import annotations

from flask import Blueprint, current_app, redirect, render_template, url_for

from .. import activity, md_view
from ..humanize import source_label
from ..intel_bridge import intel_store
from . import projects as projects_view
from . import today as today_view

bp = Blueprint("home", __name__)
bp.add_app_template_filter(md_view.render, "md_view")   # alert text and the brief's TL;DR

_TOP_RESULTS = 5
_RECENT_SAVES = 8
_NEWEST_PROPOSALS = 6
_RECENT_ALERTS = 5
_HERO_BULLETS = 3


def _is_heading(line: str) -> bool:
    return line.lstrip().startswith("#")


def tldr_markdown(body_md: str, *, max_bullets: int = _HERO_BULLETS) -> str:
    """The newsletter's TL;DR as a markdown slice for the glance (md_view renders it).

    Returns the bullets under the first 'TL;DR' heading; with no such heading, the first content
    block (lead bullets or paragraph). Capped to ``max_bullets`` bullets for the glance. Pure —
    tested directly.
    """
    lines = (body_md or "").splitlines()
    start = None
    for i, line in enumerate(lines):
        s = line.lstrip()
        if s.startswith("#"):
            heading = s.lstrip("#").strip().lower().replace(" ", "")
            if heading.startswith(("tl;dr", "tldr")):
                start = i + 1
                break
    if start is not None:
        block: list[str] = []
        for line in lines[start:]:
            if _is_heading(line):
                break
            block.append(line)
    else:
        block = _lead_block(lines)
    return _cap(block, max_bullets)


def _lead_block(lines: list[str]) -> list[str]:
    """The document's first non-empty content block (skipping a leading title heading)."""
    block: list[str] = []
    for line in lines:
        if _is_heading(line):
            if any(b.strip() for b in block):
                return block
            block = []          # a leading title heading — take the next section's content
            continue
        block.append(line)
    return block


def _cap(block: list[str], max_bullets: int) -> str:
    out: list[str] = []
    bullets = 0
    for line in block:
        if line.strip().startswith(("- ", "* ", "• ")):
            if bullets >= max_bullets:
                break
            bullets += 1
        out.append(line)
    return "\n".join(out).strip("\n")


def _save_row(kind: str, item_id: str, title: str, when: str, source_kind: str) -> dict:
    label = "Reference" if kind == "kept" else (source_label(source_kind) or "Save")
    return {"kind": kind, "label": label, "title": title or "(untitled)", "when": when,
            "sel": f"source:item:{item_id}"}


def _saves(store, limit: int = _RECENT_SAVES) -> list[dict]:
    """Deliberate saves (X bookmarks, YouTube saves) and references, newest first.

    Both source queries are already bounded + indexed (`list_briefs`, `list_reference`); this just
    interleaves them by time and re-caps to ``limit``. Automatic briefs of collected items are
    left to the Library: a save is something you chose to keep.
    """
    saves = [
        _save_row("kept", row["item"].id, row["item"].title, row["reference_at"],
                  row["item"].source_kind)
        for row in store.list_reference(limit=limit)
    ]
    seen = {row["sel"] for row in saves}
    for b in store.list_briefs(limit=limit * 3):
        if b["kind"] != "save" or f"source:item:{b['item_id']}" in seen:
            continue
        saves.append(_save_row("save", b["item_id"], b.get("title"), b.get("created_at"),
                               b.get("source_kind") or ""))
    saves.sort(key=lambda s: s["when"] or "", reverse=True)
    return saves[:limit]


@bp.get("/")
def home_page():
    config = current_app.config["CENTRE"]

    overview = projects_view.project_overview(config)
    projects = overview["projects"]
    proposals = projects_view.newest_proposals(projects, _NEWEST_PROPOSALS)
    open_total = sum((p["proposals"] or {}).get("open_total", 0) for p in projects)
    high_total = sum((p["proposals"] or {}).get("high_total", 0) for p in projects)
    alerts = activity.recent_alerts(config, limit=_RECENT_ALERTS)

    newsletter = tldr = None
    inbox = {"new": 0, "tool": 0, "learning": 0, "method": 0}
    top_results: list = []
    saves: list[dict] = []
    try:
        with intel_store(config) as store:
            newsletter = today_view.latest_newsletter(store)
            if newsletter:
                tldr = tldr_markdown(newsletter.get("body_md") or "")
            counts = store.count_inbox_results()
            inbox = {
                "new": counts.get("all", 0),
                "tool": counts.get("tool", 0),
                "learning": counts.get("learning", 0),
                "method": counts.get("method", 0),
            }
            # The operator's queue, like the count above: auto-filed cards need no decision.
            top_results = store.list_inbox_results(auto_filed=False, limit=_TOP_RESULTS)
            saves = _saves(store)
    except Exception:  # noqa: BLE001 — the landing page must render over a missing/locked store
        current_app.logger.exception("home: intel store read failed")

    return render_template(
        "home.html",
        proposals=proposals, open_total=open_total, high_total=high_total,
        project_count=sum(1 for p in projects if p["status"] == "active"),
        project_errors=overview["errors"],
        alerts=alerts,
        newsletter=newsletter, tldr=tldr,
        inbox=inbox, top_results=top_results,
        saves=saves,
    )


@bp.get("/dashboard")
def dashboard_redirect():
    """The old Dashboard address; its glance now lives on Home."""
    return redirect(url_for("home.home_page"), code=301)
