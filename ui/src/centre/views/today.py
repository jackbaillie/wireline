"""Today — the daily brief as a proper reading surface, with its archive and the items behind it.

The newsletter used to exist only as Discord messages / an email; here it renders as a real page
(md_view), any past brief is one select away, and "behind this brief" lists the scored items from
the 24h window it covered (title, score, condensed summary) for drill-down.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from flask import Blueprint, current_app, render_template, request

from .. import md_view
from ..intel_bridge import intel_store

bp = Blueprint("today", __name__)
bp.add_app_template_filter(md_view.render, "md_view")

_ITEM_FLOOR = 6.0   # the digest cut — same bar the newsletter selects on
_ITEM_CAP = 40

_H2 = "## "
# a horizontal-rule-only line (---, ***, ___): the newsletter uses these as section separators;
# once sections become their own cards the rules are redundant chrome, so we drop them.
_RULE = re.compile(r"^\s*([-*_])\1{2,}\s*$")


@dataclass
class BriefSection:
    """One ``## `` top-level section of the brief: its heading + the inner markdown below it
    (``###`` subsections, bullets, paragraphs), rendered with md_view in the template."""
    title: str
    body: str


@dataclass
class ParsedBrief:
    """A brief split into its TL;DR takeaways and its remaining top-level sections.

    ``tldr`` is the inner markdown of the brief's summary section — ``## TL;DR`` OR ``## Top of
    mind`` (the current digest opens with the latter) — rendered as the hero card,
    or None. ``hero_title`` is that section's actual heading (so the card shows the right label).
    ``sections`` is every other ``## `` section in document order. ``preamble`` is any content
    before the first ``## `` (normally empty). ``structured`` is False for an odd brief with no
    ``## `` structure at all — the template then falls back to rendering the whole body.
    """
    tldr: Optional[str] = None
    hero_title: str = "Summary"
    sections: list[BriefSection] = field(default_factory=list)
    preamble: str = ""

    @property
    def structured(self) -> bool:
        return bool(self.tldr or self.sections)


def _clean(lines: list[str]) -> str:
    """Join a block, dropping horizontal-rule-only lines and trimming blank ends."""
    return "\n".join(ln for ln in lines if not _RULE.match(ln)).strip("\n")


def _is_hero(title: str) -> bool:
    """The brief's summary section — a TL;DR or a 'Top of mind' opener."""
    t = (title or "").lower().replace(" ", "").replace(";", "")
    return t.startswith("tldr") or t.startswith("topofmind")


def parse_brief(body_md: str) -> ParsedBrief:
    """Split a newsletter body into TL;DR + top-level sections. Tolerant of odd input.

    Splits on lines beginning ``## ``. The section whose heading is "TL;DR" becomes ``tldr``; the
    rest become ``sections``. With no ``## `` at all the result is unstructured (whole-body
    fallback). Pure — tested directly.
    """
    preamble: list[str] = []
    raw: list[tuple[str, list[str]]] = []
    title: Optional[str] = None
    body: list[str] = []
    for line in (body_md or "").splitlines():
        if line.startswith(_H2):
            (raw.append((title, body)) if title is not None else preamble.extend(body))
            title, body = line[len(_H2):].strip(), []
        else:
            body.append(line)
    raw.append((title, body)) if title is not None else preamble.extend(body)

    parsed = ParsedBrief(preamble=_clean(preamble))
    for sec_title, sec_body in raw:
        if parsed.tldr is None and _is_hero(sec_title):
            parsed.tldr = _clean(sec_body) or None
            parsed.hero_title = sec_title or "Summary"
        else:
            parsed.sections.append(BriefSection(sec_title, _clean(sec_body)))
    return parsed


def latest_newsletter(store, archive: Optional[list[dict]] = None) -> Optional[dict]:
    """The newest persisted newsletter WITH its body — the Today default view, reused by Home.

    Pass ``archive`` (a newest-first ``list_newsletters`` result) to avoid a second query; omit it
    and this fetches the single newest row itself.
    """
    rows = archive if archive is not None else store.list_newsletters(limit=1)
    return store.get_newsletter(rows[0]["id"]) if rows else None


def _window_items(store, created_at: str) -> list[dict[str, Any]]:
    """Items ≥ floor captured in the 24h before this brief was written, best first."""
    try:
        end = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return []
    start = end - timedelta(hours=24)
    out = []
    for it in store.list_items(limit=3000):
        rel = float(it.scores.get("relevance_to_me", 0) or 0)
        if rel < _ITEM_FLOOR or not it.captured_at:
            continue
        cap_at = it.captured_at if it.captured_at.tzinfo else it.captured_at.replace(tzinfo=timezone.utc)
        if start <= cap_at <= end:
            out.append({
                "title": it.title, "url": it.url, "kind": it.source_kind, "rel": rel,
                "condensed": (it.enrichment.get("condensed")
                              or it.provenance.get("relevance_reason") or "").strip(),
            })
    out.sort(key=lambda d: d["rel"], reverse=True)
    return out[:_ITEM_CAP]


@bp.get("/today")
def today_page():
    config = current_app.config["CENTRE"]
    selected_id: Optional[int] = request.args.get("id", type=int)
    with intel_store(config) as store:
        archive = store.list_newsletters(limit=90)
        current = store.get_newsletter(selected_id) if selected_id else None
        if current is None and archive:
            current = latest_newsletter(store, archive)
        items = _window_items(store, current["created_at"]) if current else []
    prev_id = next_id = None
    if current:
        ids = [n["id"] for n in archive]           # newest first
        idx = ids.index(current["id"]) if current["id"] in ids else -1
        if idx >= 0:
            next_id = ids[idx - 1] if idx > 0 else None
            prev_id = ids[idx + 1] if idx + 1 < len(ids) else None
    brief = parse_brief(current["body_md"]) if current else ParsedBrief()
    return render_template("today.html", current=current, archive=archive, brief=brief,
                           items=items, prev_id=prev_id, next_id=next_id)
