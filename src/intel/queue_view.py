"""Render the current Inbox result queue and reference shelf on demand.

Backs ``scripts/intel_queue.py``. Both query paths are read-only and return the current SQLite
state rather than maintaining another file that can go stale.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .schema import utcnow


@dataclass(slots=True)
class QueueRow:
    """One flattened Inbox result or reference-kept source item."""

    kind: str
    item_id: str
    title: str
    why: str
    url: str
    tag: str
    category: str
    state: str
    project: str
    when: str
    evidence: list[str] = field(default_factory=list)


def _first_line(*vals: Optional[str]) -> str:
    for value in vals:
        text = (value or "").strip().replace("\r", " ")
        if text:
            return text.split("\n", 1)[0].strip()
    return ""


def _on_or_after(when: str, since: Optional[str]) -> bool:
    if not since:
        return True
    return bool(when) and when[:len(since)] >= since


def query_results(
    store, *, scope: str = "current", review_state: Optional[str] = "new",
    tag: Optional[str] = None, destination: Optional[str] = None,
    category: Optional[str] = None, domain: Optional[str] = None,
    since: Optional[str] = None, contains: Optional[str] = None, limit: int = 50,
) -> list[QueueRow]:
    """Return filtered unified Inbox results with their linked source evidence."""
    rows: list[QueueRow] = []
    for result in store.list_inbox_results(
        scope=scope,
        review_state=review_state,
        category=category,
        domain=domain,
        destination=destination,
        query=contains or "",
        limit=1_000_000,
    ):
        when = result.get("created_at") or ""
        if not _on_or_after(when, since):
            continue
        evidence_rows = result.get("evidence") or []
        primary = next(
            (entry for entry in evidence_rows if entry.get("evidence_role") == "primary"),
            evidence_rows[0] if evidence_rows else {},
        )
        item = store.get_item(primary.get("item_id")) if primary.get("item_id") else None
        item_tag = (item.provenance.get("topic_tag") if item else "") or ""
        if tag and item_tag.lower() != tag.lower():
            continue
        evidence_urls = list(dict.fromkeys(
            entry.get("source_url") for entry in evidence_rows if entry.get("source_url")
        ))
        rows.append(QueueRow(
            kind="result",
            item_id=result["id"],
            title=result.get("title") or "(untitled)",
            why=_first_line(result.get("body")),
            url=primary.get("source_url") or "",
            tag=item_tag,
            category=result.get("category") or "",
            state=result.get("review_state") or "",
            project=result.get("suggested_destination") or "",
            when=when,
            evidence=evidence_urls,
        ))
        if len(rows) >= limit:
            break
    return rows


def query_reference(
    store, *, tag: Optional[str] = None, kind: Optional[str] = None,
    since: Optional[str] = None, contains: Optional[str] = None, limit: int = 50,
) -> list[QueueRow]:
    """Return reference-kept source items, newest first."""
    contains_l = contains.lower() if contains else None
    rows: list[QueueRow] = []
    for result in store.list_reference(tag=tag, kind=kind, limit=1_000_000):
        item, note, kept = result["item"], result["reference_note"], result["reference_at"] or ""
        if not _on_or_after(kept, since):
            continue
        if contains_l:
            haystack = " ".join([item.title or "", item.summary or "", note or "", item.text or ""]).lower()
            if contains_l not in haystack:
                continue
        rows.append(QueueRow(
            kind="reference",
            item_id=item.id,
            title=item.title or "(untitled)",
            why=_first_line(note, item.summary, item.enrichment.get("condensed")),
            url=item.url or "",
            tag=(item.provenance.get("topic_tag") or ""),
            category="",
            state="reference",
            project="",
            when=kept,
            evidence=[],
        ))
        if len(rows) >= limit:
            break
    return rows


def _age(iso: str, now: datetime) -> str:
    if not iso:
        return ""
    try:
        moment = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    seconds = int((now - moment).total_seconds())
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def render_md(rows: list[QueueRow], *, now: Optional[datetime] = None) -> str:
    if not rows:
        return "_No matching items._\n"
    now = now or utcnow()
    out = [f"_{len(rows)} item(s)_", ""]
    for row in rows:
        out.append(f"### {row.title}")
        meta = []
        if row.tag:
            meta.append(f"`{row.tag}`")
        if row.category:
            meta.append(f"category: {row.category}")
        if row.project:
            meta.append(f"→ {row.project}")
        meta.append(f"[{row.state}]")
        age = _age(row.when, now)
        if age:
            meta.append(age)
        out.append(" · ".join(meta))
        if row.why:
            out.extend(["", row.why])
        links = list(dict.fromkeys(link for link in [row.url, *row.evidence] if link))
        if links:
            out.append("")
            out.extend(f"- {link}" for link in links)
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def render_json(rows: list[QueueRow]) -> str:
    return json.dumps(
        [{
            "kind": row.kind,
            "item_id": row.item_id,
            "title": row.title,
            "why": row.why,
            "url": row.url,
            "tag": row.tag,
            "category": row.category,
            "state": row.state,
            "project": row.project,
            "when": row.when,
            "evidence": row.evidence,
        } for row in rows],
        ensure_ascii=False,
        indent=2,
    )
