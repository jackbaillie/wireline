"""Library — everything collected (the default), the Saves workspace and the Research shelf.

Research is a presentation-level projection over valid filing metadata persisted on deliberate
saves. It de-duplicates only by the established destination + page/name identity (a page id when
the filing carries one, else the name) and never becomes an action target.
Archive keeps every raw reference, brief and save separately, with its original source actions
and receipts.

These workspaces are server-rendered list/detail views. ``sel`` is stable persisted identity rather
than a row ordinal; filters resolve selection only inside their current result set.
"""

from __future__ import annotations
from collections.abc import Mapping

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)

from .. import md_view
from ..intel_bridge import _wire, active_project_targets, collection_definitions, intel_store

bp = Blueprint("library", __name__)
bp.add_app_template_filter(
    md_view.render, "md_view"
)  # briefs render as real prose here

_KINDS = ("all", "research", "saves", "kept", "brief", "save")
_ARCHIVE_KINDS = ("all", "kept", "brief", "save")


def _shelves() -> dict[str, str]:
    """Library research shelves ``{slug: title}`` from the pipeline vocabulary, in order; the first
    is the default. Callers have wired the pipeline path (``_wire``)."""
    from intel.vocabulary import VOCABULARY

    return {shelf.slug: shelf.title for shelf in VOCABULARY.library_shelves}


_REF_LIMIT = (
    500  # the kept shelf is deliberately small + curated; list it whole for facets
)
_BRIEF_LIMIT = (
    400  # persisted briefs/saves; newest-first (one row per item — briefs PK=item_id)
)
_AGES = ("", "1", "3", "7", "30")  # days; "" = all time
_SENT = re.compile(r"(?<=[.!?])\s+")
_LABEL_LEAD = re.compile(
    r"^\*\*[^*]{1,40}\*\*\s*[:—–-]?\s*"
)  # old-era "**Label** — " prefixes
_MD_LEAD = re.compile(r"^[#>\-*\s]+")  # heading/bullet/quote leads
_COLLECTION_LIMIT = (
    200  # a collection is a shelf, not an archive — newest 200 assignments
)
_TYPE_NOTE = re.compile(
    r"\btype=([^\s,;]+)"
)  # auto-assign membership note: "type=<item_type>"
_ACTOR = "operator"
_LIBRARY_ACTION_LABELS = {
    "send_candidate": "Send to project",
    "track": "Add to my to-do",
    "keep": "Keep as reference",
}
_ACTION_TONE = {"succeeded": "ok", "failed": "fail", "pending": "warn"}


def _topic_aliases(config) -> dict[str, str]:
    """Topic-tag merge map ``{alias: collection slug}`` from the collection definitions'
    ``aliases`` (``configs/collections.json``), so a raw tag the pipeline files under a collection
    shares that collection's facet."""
    return {
        alias: definition["slug"]
        for definition in collection_definitions(config)
        for alias in definition.get("aliases", ())
    }


def _topic_slug(raw: str, aliases: Mapping[str, str]) -> str:
    """Canonical facet identity for a raw topic_tag: casefold + strip + internal whitespace
    collapsed to single hyphens ("AI Chats" -> "ai-chats"), then resolved through ``aliases``."""
    slug = "-".join((raw or "").strip().casefold().split())
    return aliases.get(slug, slug)



def _safe_external_url(value: object) -> str:
    """Return an http(s) URL fit for an href, or an empty string for every other scheme."""
    if not isinstance(value, str):
        return ""
    url = value.strip()
    try:
        parsed = urlsplit(url)
    except ValueError:
        return ""
    return url if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def _text_field(values: Mapping, key: str) -> str:
    value = values.get(key)
    return value.strip() if isinstance(value, str) else ""


def _display_at(entry: Mapping, *, research: bool) -> str:
    """One ordering/display timestamp, with persisted filing dates authoritative on Research."""
    if research:
        filing = entry.get("filing") or {}
        return str(
            filing.get("filed_at")
            or filing.get("source_date")
            or entry.get("reference_at")
            or entry.get("created_at")
            or ""
        )
    return str(entry.get("reference_at") or entry.get("created_at") or "")


def _item_timestamp(item) -> str:
    stamp = getattr(item, "published_at", None) or getattr(item, "captured_at", None)
    return stamp.isoformat() if stamp else ""


def _filing_projection(raw: object, item) -> dict:
    """Shape a positive, schema-valid filing; null dispositions are not research."""
    if not isinstance(raw, Mapping) or _text_field(raw, "disposition"):
        return {}
    name = _text_field(raw, "name")
    category = _text_field(raw, "category")
    if not name or not category:
        return {}
    try:
        from intel.filing import filing_destination

        destination = filing_destination(category)
    except (ImportError, ValueError):
        return {}
    source_url = _safe_external_url(
        _text_field(raw, "source_url") or getattr(item, "url", "")
    )
    filed_at = _text_field(raw, "filed_at")
    source_date = _text_field(raw, "source_date")
    what_it_is = _text_field(raw, "what_it_is") or (
        (getattr(item, "summary", None) or "").strip()
    )
    notes = _text_field(raw, "investigation_notes")
    if not notes:
        notes = (getattr(item, "text", None) or "").strip()
    return {
        "name": name,
        "category": category,
        "type": _text_field(raw, "type") or _text_field(raw, "source_type"),
        "confidence": _text_field(raw, "confidence"),
        "what_it_is": what_it_is,
        "why_it_matters": _text_field(raw, "why_it_matters"),
        "how_to_capitalise": _text_field(raw, "how_to_capitalise"),
        "notes": notes,
        "risk_notes": _text_field(raw, "risk_notes"),
        "flag": raw.get("flag") is True,
        "flag_reason": _text_field(raw, "flag_reason"),
        "destination": destination,
        "destination_label": _shelves().get(destination, destination),
        "source_url": source_url,
        "filed_at": filed_at,
        "source_date": source_date,
        "note_date": (source_date or filed_at)[:10],
    }

def glance_bullets(brief_md: str, condensed: str = "", *, n: int = 3) -> list[str]:
    """A few compact what-is-this bullets for the entry card (glance first, deep dive on
    demand). Deterministic — the first sentences of the write-up's opening prose.
    Old-era ``**Label** —`` prefixes are stripped but their BODY text is kept (that's where the
    what-it-is prose lives); markdown leads and fences are noise. Falls back to the scorer's
    condensed one-liner."""
    text = ""
    for raw in (brief_md or "").splitlines():
        line = (
            _MD_LEAD.sub("", _LABEL_LEAD.sub("", raw.strip())).replace("**", "").strip()
        )
        if not line or line.startswith("```"):
            if text:
                break  # first paragraph collected
            continue
        text += (" " if text else "") + line
        if len(text) > 700:
            break
    source = text or (condensed or "").strip()
    if not source:
        return []
    out = []
    for sent in _SENT.split(source):
        sent = sent.strip()
        if len(sent) < 15:
            continue
        out.append(sent if len(sent) <= 180 else sent[:179].rsplit(" ", 1)[0] + "…")
        if len(out) == n:
            break
    return out


def _entry(
    kind: str,
    item,
    *,
    brief_md: str = "",
    evidence: list[str] | None = None,
    reference_at: str = "",
    reference_note: str = "",
    created_at: str = "",
    title: str | None = None,
    url: str | None = None,
    source_kind: str | None = None,
) -> dict:
    """One reading entry: an item's readable parts + optional keep stamp + a search haystack.

    ``item`` is the reconstructed :class:`IntelItem` (always present for kept + normally for briefs);
    it may be ``None`` for an orphan brief whose item row was pruned, so ``title`` / ``url`` /
    ``source_kind`` fall back to the brief row's own columns. ``brief_md`` is the reading body
    (persisted brief). ``condensed`` is the scorer's dense one-liner lede; ``summary`` the source
    summary — the graceful fallbacks. The haystack matches the FTS scope (title + summary +
    condensed + brief) plus filing text and the operator's own reference note.
    """
    provenance = (item.provenance if item else None) or {}
    enrichment = (item.enrichment if item else None) or {}
    filing = _filing_projection(enrichment.get("filing"), item) if item else {}
    if filing:
        filing["origin_label"] = "filed save"
    topic_tag = provenance.get("topic_tag") or ""
    condensed = enrichment.get("condensed") or ""
    summary = (item.summary if item else "") or ""
    title = (item.title if item else None) or title or "(untitled)"
    url = (item.url if item else None) or url or ""
    source_kind = (item.source_kind if item else None) or source_kind or ""
    canonical_url = (item.canonical_url if item else "") or ""
    # the topic tag shows as its own teal facet chip — drop it from the plain tag list
    tags = [t for t in ((item.tags if item else None) or []) if t and t != topic_tag]
    filing_text = " ".join(str(value) for value in filing.values()) if filing else ""
    haystack = " ".join(
        (title, summary, condensed, brief_md or "", filing_text, reference_note or "")
    ).lower()
    item_id = item.id if item else ""
    return {
        "kind": kind,
        "item_id": item_id,
        "native_id": (item.native_id if item else "") or "",
        "subject_kind": "item" if item else "",
        "subject_id": item_id,
        "archive_id": f"source:item:{item_id}" if item_id else "",
        "title": title,
        "url": url,
        "canonical_url": canonical_url,
        "source_kind": source_kind,
        "topic_tag": topic_tag,
        "tags": tags,
        "author": (item.author if item else "") or "",
        "brief_md": brief_md or "",
        "condensed": condensed,
        "text": (item.text if item else "") or "",
        "summary": summary,
        "evidence": [u for u in (evidence or []) if u and u != url],
        "reference_at": reference_at or "",
        "reference_note": reference_note or "",
        "created_at": created_at or "",
        "filing": filing,
        "haystack": haystack,
        "inbox_results": [],
        "actions": [],
    }


def _research_identity(entry: dict) -> str:
    """Research subject identity is persisted filing identity, never a source or row ordinal."""
    filing = entry.get("filing") or {}
    destination = str(filing.get("destination") or "")
    name = " ".join(str(filing.get("name") or "").split()).casefold()
    return f"research:{destination}:name:{name}" if name else ""


def _archive_identity(entry: dict) -> str:
    """Stable raw-record selection key; deliberately separate from research subject identity."""
    return str(entry.get("archive_id") or "")


def _dedupe_research_shelf(entries: list[dict]) -> list[dict]:
    """One card per filing subject on Research; ordinary Library shelves remain untouched."""
    unique: list[dict] = []
    by_identity: dict[str, dict] = {}
    for entry in entries:
        identity = _research_identity(entry)
        if not identity or identity not in by_identity:
            card = {
                **entry,
                "evidence": list(entry.get("evidence") or []),
                "filing": dict(entry.get("filing") or {}),
            }
            unique.append(card)
            if identity:
                by_identity[identity] = card
            continue

        card = by_identity[identity]
        extra_sources = (
            entry.get("url"),
            (entry.get("filing") or {}).get("source_url"),
        )
        card_url = card.get("url") or ""
        for source_url in extra_sources:
            safe_url = _safe_external_url(source_url)
            if safe_url and safe_url != card_url and safe_url not in card["evidence"]:
                card["evidence"].append(safe_url)
        card["haystack"] = f"{card['haystack']} {entry.get('haystack') or ''}"
        if _display_at(entry, research=True) > _display_at(card, research=True):
            card["filing"] = dict(entry.get("filing") or {})
        card["filing"]["origin_label"] = "filed saves"
    return unique


def _load_entries(store) -> tuple[list[dict], dict[str, bool]]:
    """Load the unified shelf and report which bounded source populations were truncated."""
    briefs_loaded = store.list_briefs(limit=_BRIEF_LIMIT + 1)
    briefs_capped = len(briefs_loaded) > _BRIEF_LIMIT
    briefs = briefs_loaded[:_BRIEF_LIMIT]
    brief_by_item = {b["item_id"]: b for b in briefs}
    kept_loaded = store.list_reference(limit=_REF_LIMIT + 1)
    references_capped = len(kept_loaded) > _REF_LIMIT
    kept_rows = kept_loaded[:_REF_LIMIT]
    kept_ids = {row["item"].id for row in kept_rows}
    remaining = [b for b in briefs if b["item_id"] not in kept_ids]

    source_ids = [row["item"].id for row in kept_rows] + [
        b["item_id"] for b in remaining
    ]
    results_by_item = store.get_inbox_results_for_items(source_ids)
    items_by_id = {
        it.id: it for it in store.get_items_batch(b["item_id"] for b in remaining)
    }

    entries: list[dict] = []
    for row in kept_rows:
        item = row["item"]
        linked_results = results_by_item.get(item.id, [])
        b = brief_by_item.get(item.id)
        brief_md = (b["brief_md"] if b else "") or ""
        evidence = _result_evidence_urls(linked_results, item.id)
        e = _entry(
            "kept",
            item,
            brief_md=brief_md,
            evidence=evidence,
            reference_at=row["reference_at"],
            reference_note=row["reference_note"],
        )
        _stamp_results(e, linked_results)
        entries.append(e)

    for b in remaining:
        item = items_by_id.get(b["item_id"])
        e = _entry(
            b["kind"],
            item,
            brief_md=b.get("brief_md") or "",
            created_at=b.get("created_at") or "",
            title=b.get("title"),
            url=b.get("url"),
            source_kind=b.get("source_kind"),
        )
        if not e["archive_id"]:
            e["archive_id"] = f"source:{b['kind']}:{b['item_id']}"
        _stamp_results(e, results_by_item.get(b["item_id"], []))
        entries.append(e)

    return entries, {
        "archive": briefs_capped or references_capped,
        "saves": briefs_capped,
    }


def _direct_entry(store, selection: str, *, entries: list[dict]) -> dict | None:
    """Read an exact Focus-linked record without changing the bounded, filtered shelf."""
    prefix = "source:item:"
    if not selection.startswith(prefix):
        return None
    item_id = selection[len(prefix):]
    if not item_id:
        abort(404)
    existing = next(
        (entry for entry in entries if entry["archive_id"] == selection),
        None,
    )
    if existing is not None:
        return existing
    item = store.get_item(item_id)
    if item is None:
        abort(404)
    reference = store.get_reference(item_id) or {}
    brief_md = store.get_brief(item_id) or ""
    results = store.get_inbox_results_for_items([item_id]).get(item_id, [])
    entry = _entry(
        "kept" if reference else "item",
        item,
        brief_md=brief_md,
        evidence=_result_evidence_urls(results, item_id),
        reference_at=reference.get("reference_at") or "",
        reference_note=reference.get("reference_note") or "",
        created_at=item.first_seen_at.isoformat() if item.first_seen_at else _item_timestamp(item),
    )
    _stamp_results(entry, results)
    return entry


def _result_evidence_urls(results: list[dict], own_item_id: str) -> list[str]:
    """Other source URLs attached to the same result, for the Library's evidence expander."""
    return list(
        dict.fromkeys(
            evidence.get("source_url") or ""
            for result in results
            for evidence in result.get("evidence", [])
            if evidence.get("item_id") != own_item_id and evidence.get("source_url")
        )
    )


def _stamp_results(entry: dict, results: list[dict]) -> None:
    """Attach persisted result state; the store alone decides active/archive membership."""
    entry["inbox_results"] = [
        {
            "id": result["id"],
            "title": result["title"],
            "category": result["category"],
            "review_state": result["review_state"],
            "suggested_destination": result.get("suggested_destination") or "",
            "is_active": result["is_active"],
            "archived_at": result.get("archived_at"),
        }
        for result in results
    ]


def _library_action_label(action: dict) -> str:
    if (
        action.get("action_kind") == "queue"
        and action.get("destination") == "project-ideas"
    ):
        return "Park as project idea"
    kind = action.get("action_kind") or ""
    return _LIBRARY_ACTION_LABELS.get(kind, kind)


def _stamp_library_actions(store, entries: list[dict]) -> None:
    """Attach every source action with one batched ledger read."""
    subjects = list(
        dict.fromkeys(
            (entry["subject_kind"], entry["subject_id"])
            for entry in entries
            if entry.get("subject_kind") and entry.get("subject_id")
        )
    )
    rows_by_subject = store.list_library_actions_for_subjects(subjects)
    for entry in entries:
        subject = (entry.get("subject_kind", ""), entry.get("subject_id", ""))
        entry["actions"] = [
            {
                **row,
                "label": _library_action_label(row),
                "tone": _ACTION_TONE.get(row.get("delivery_state", ""), ""),
            }
            for row in rows_by_subject.get(subject, [])
        ]


def _project_options(targets) -> list[dict[str, str]]:
    return [
        {
            "key": target.key,
            "name": target.name,
            "label": (
                target.name
                if not target.ssh_target  # this host's own checkout
                else f"{target.name} ({target.host})"
            ),
        }
        for target in targets
    ]


def _collection_rail(store, config) -> list[dict]:
    """Every thematic collection as a shelf chip: slug, display title, description, member count.

    The definitions file (``configs/collections.json``) is the ordering and the naming authority —
    a defined collection shows even at zero members, so the operator can open it and read what it
    is meant to hold. Slugs the store knows but the file no longer defines (a renamed or retired
    collection with live members) are appended under their bare slug rather than hidden.
    """
    counted = {row["slug"]: row for row in store.list_collections()}
    rail: list[dict] = []
    for d in collection_definitions(config):
        slug = d.get("slug") or ""
        if not slug:
            continue
        row = counted.pop(slug, None)
        rail.append(
            {
                "slug": slug,
                "title": d.get("title") or slug,
                "description": d.get("description") or "",
                "count": int((row or {}).get("count") or 0),
            }
        )
    for slug, row in counted.items():
        rail.append(
            {
                "slug": slug,
                "title": slug,
                "description": "",
                "count": int(row.get("count") or 0),
            }
        )
    return rail


def _type_note(note: str) -> str:
    """The classifier's item-type from a membership note (``type=case-study`` -> case-study)."""
    m = _TYPE_NOTE.search(note or "")
    return m.group(1) if m else ""


def _collection_entries(
    store, collection: str, shelf: dict[str, dict]
) -> tuple[list[dict], list[dict], bool]:
    """Load one collection newest-first, including unshelved members, and disclose truncation."""
    loaded = store.list_collection_entries(collection, limit=_COLLECTION_LIMIT + 1)
    capped = len(loaded) > _COLLECTION_LIMIT
    rows = loaded[:_COLLECTION_LIMIT]
    missing = [r["item"] for r in rows if r["item"].id not in shelf]
    results_by_item = store.get_inbox_results_for_items(it.id for it in missing)

    entries: list[dict] = []
    fresh: list[dict] = []
    for row in rows:
        item = row["item"]
        e = shelf.get(item.id)
        if e is None:
            brief_md = store.get_brief(item.id) or ""
            results = results_by_item.get(item.id, [])
            e = _entry(
                "item",
                item,
                brief_md=brief_md,
                evidence=_result_evidence_urls(results, item.id),
                created_at=item.first_seen_at.isoformat()
                if item.first_seen_at
                else (row.get("assigned_at") or ""),
            )
            _stamp_results(e, results)
            fresh.append(e)
        e["collection_note"] = row.get("note") or ""
        e["collection_type"] = _type_note(row.get("note") or "")
        e["collection_at"] = row.get("assigned_at") or ""
        entries.append(e)
    # kept items float to the top of a collection (operator's own picks lead the shelf); the
    # store's newest-assigned-first order survives inside each group — sorted() is stable.
    entries.sort(key=lambda e: 0 if e["reference_at"] else 1)
    return entries, fresh, capped


@bp.get("/library")
def library_page():
    config = current_app.config["CENTRE"]
    collection = (request.args.get("collection") or "").strip()
    requested_kind = request.args.get("kind")
    kind = (requested_kind or "all").strip()
    if kind not in _KINDS:
        kind = "all"
    is_research = kind == "research"
    is_saved = kind == "saves"
    if is_research or is_saved:
        collection = ""

    _wire(config.intel_src)
    shelves = _shelves()
    default_destination = next(iter(shelves))
    destination = (request.args.get("destination") or "").strip()
    if is_research:
        if destination not in (*shelves, "all"):
            destination = default_destination
    else:
        destination = ""

    topic_aliases = _topic_aliases(config)
    tags_selected = {
        _topic_slug(t, topic_aliases) for t in request.args.getlist("tag") if (t or "").strip()
    }
    source_kind = (request.args.get("source") or "").strip()
    age = (request.args.get("age") or "").strip()
    if is_research:
        tags_selected = set()
        source_kind = ""
        age = ""
    elif is_saved:
        source_kind = ""
        age = ""
    elif age not in _AGES:
        age = ""
    filed = (request.args.get("filed") or "").strip()
    if not is_saved or filed not in {"filed", "unfiled"}:
        filed = ""
    query = (request.args.get("q") or "").strip()
    sort = (request.args.get("sort") or "newest").strip()
    if sort not in ("newest", "oldest"):
        sort = "newest"

    members: list[dict] = []
    fresh: list[dict] = []
    projects: list[dict[str, str]] = []
    project_errors: dict[str, str] = {}
    collection_capped = False
    requested_selection = (request.args.get("sel") or "").strip()
    direct = None
    with intel_store(config) as store:
        from intel.brief_engine import SAVE_KINDS
        from intel.filing import FILING_TYPES

        save_kinds = frozenset(SAVE_KINDS)
        filing_types = tuple(FILING_TYPES)
        filing_type = (request.args.get("type") or "").strip()
        if not is_research or filing_type not in filing_types:
            filing_type = ""

        entries, load_caps = _load_entries(store)
        collections = (
            _collection_rail(store, config) if not is_research and not is_saved else []
        )
        if collection:
            shelf = {e["item_id"]: e for e in entries if e["item_id"]}
            members, fresh, collection_capped = _collection_entries(
                store, collection, shelf
            )
        if request.args.get("view") == "detail" and not is_research and not is_saved:
            direct = _direct_entry(store, requested_selection, entries=entries + fresh)
        detail_entries = [direct] if direct is not None else []
        if not is_research and not is_saved:
            analysis_state = store.inbox_analysis_state()
            for entry in entries + fresh + detail_entries:
                entry["no_result_reason"] = (
                    analysis_state.get(entry.get("item_id") or "", {}).get(
                        "no_result_reason", ""
                    )
                    or ""
                )
            _stamp_library_actions(store, entries + fresh + detail_entries)
            # The picker reuses a recent discovery like the Inbox does: a fresh one is an SSH round
            # trip (~0.7–1 s) on every page load. Sends still re-discover before writing.
            discovery = active_project_targets(config, max_age=300.0)
            projects = _project_options(discovery.targets)
            project_errors = discovery.errors

    for entry in entries + fresh + detail_entries:
        entry.setdefault("no_result_reason", "")
        if entry["topic_tag"]:
            entry["topic_tag"] = _topic_slug(entry["topic_tag"], topic_aliases)

    research_entries = _dedupe_research_shelf(
        [entry for entry in entries if entry["filing"]]
    )
    saves_entries = [
        entry
        for entry in entries
        if entry["source_kind"] in save_kinds and entry["brief_md"]
    ]
    facet_entries = saves_entries if is_saved else entries + fresh
    tags = sorted({e["topic_tag"] for e in facet_entries if e["topic_tag"]})
    topic_counts = {
        tag: sum(1 for entry in saves_entries if entry["topic_tag"] == tag)
        for tag in tags
    }
    source_kinds = sorted(
        {e["source_kind"] for e in entries + fresh if e["source_kind"]}
    )
    for entry in research_entries:
        entry["display_at"] = _display_at(entry, research=True)
    for entry in entries + fresh:
        entry["display_at"] = _display_at(entry, research=False)

    destination_counts = {
        value: sum(
            1
            for entry in research_entries
            if (entry.get("filing") or {}).get("destination") == value
        )
        for value in shelves
    }
    destination_counts["all"] = len(research_entries)

    counts = {
        "all": len(entries),
        "research": len(research_entries),
        "saves": len(saves_entries),
    }
    for archive_kind in _ARCHIVE_KINDS[1:]:
        counts[archive_kind] = sum(
            1 for entry in entries if entry["kind"] == archive_kind
        )
    collection_meta = next(
        (row for row in collections if row["slug"] == collection), None
    )
    if collection:
        total = int((collection_meta or {}).get("count") or len(members))
        cap_disclosure = len(members) if collection_capped else None
    elif is_research:
        total = len(research_entries)
        cap_disclosure = total if load_caps["archive"] else None
    elif is_saved:
        total = len(saves_entries)
        cap_disclosure = total if load_caps["saves"] else None
    else:
        total = len(entries)
        cap_disclosure = total if load_caps["archive"] else None

    if collection:
        shown = [entry for entry in members if kind == "all" or entry["kind"] == kind]
    elif is_research:
        shown = research_entries
    elif is_saved:
        shown = saves_entries
    elif kind == "all":
        shown = entries
    else:
        shown = [entry for entry in entries if entry["kind"] == kind]
    if destination in shelves:
        shown = [
            entry
            for entry in shown
            if (entry.get("filing") or {}).get("destination") == destination
        ]
    if filing_type:
        shown = [
            entry
            for entry in shown
            if (entry.get("filing") or {}).get("type") == filing_type
        ]
    if filed:
        shown = [
            entry
            for entry in shown
            if bool(entry.get("filing")) == (filed == "filed")
        ]
    if tags_selected:
        shown = [entry for entry in shown if entry["topic_tag"] in tags_selected]
    if source_kind:
        shown = [entry for entry in shown if entry["source_kind"] == source_kind]
    if query:
        needle = query.lower()
        shown = [entry for entry in shown if needle in entry["haystack"]]
    if age:
        floor = (datetime.now(timezone.utc) - timedelta(days=int(age))).isoformat()
        shown = [entry for entry in shown if entry["display_at"] >= floor]
    if not collection:
        shown = sorted(
            shown,
            key=lambda entry: entry["display_at"],
            reverse=(sort == "newest"),
        )
    for entry in shown:
        entry["bullets"] = glance_bullets(entry["brief_md"], entry["condensed"])
        entry["selection_id"] = (
            _research_identity(entry) if is_research else _archive_identity(entry)
        )

    if direct is not None:
        direct["display_at"] = _display_at(direct, research=False)
        direct["bullets"] = glance_bullets(direct["brief_md"], direct["condensed"])
        direct["selection_id"] = requested_selection
    matched_selection = next(
        (
            entry
            for entry in shown
            if requested_selection and entry["selection_id"] == requested_selection
        ),
        None,
    )
    selected = direct or matched_selection or (shown[0] if shown else None)
    detail_mode = request.args.get("view") == "detail" and (
        direct is not None or matched_selection is not None
    )

    return render_template(
        "library.html",
        entries=shown,
        selected=selected,
        total=total,
        counts=counts,
        tags=tags,
        source_kinds=source_kinds,
        filing_types=filing_types,
        collections=collections,
        collection_meta=collection_meta,
        projects=projects,
        project_errors=project_errors,
        destination_counts=destination_counts,
        topic_counts=topic_counts,
        filed_counts={
            "all": len(saves_entries),
            "filed": sum(1 for entry in saves_entries if entry.get("filing")),
            "unfiled": sum(1 for entry in saves_entries if not entry.get("filing")),
        },
        destination_labels=shelves,
        default_destination=default_destination,
        cap_disclosure=cap_disclosure,
        active={
            "kind": kind,
            "is_research": is_research,
            "is_saved": is_saved,
            "tags": sorted(tags_selected),
            "source": source_kind,
            "q": query,
            "age": age,
            "sort": sort,
            "collection": collection,
            "destination": destination,
            "type": filing_type,
            "filed": filed,
            "view": "detail" if detail_mode else "",
        },
    )


@bp.post("/library/action/<action>")
def library_action(action: str):
    """Run one durable action against a real Library item."""
    if action != "send":
        abort(404)
    subject_kind = (request.form.get("subject_kind") or "").strip()
    subject_id = (request.form.get("subject_id") or "").strip()
    if subject_kind != "item" or not subject_id:
        flash("That Library source is unavailable.", "warn")
        return _back_to_library()

    config = current_app.config["CENTRE"]
    with intel_store(config, write=True) as store:
        from intel import result_actions

        destination = (request.form.get("destination") or "").strip()
        if not destination:
            flash("Choose which project this should go to.", "warn")
            return _back_to_library()
        from intel.project_delivery import target_by_key

        discovery = active_project_targets(config)
        target = target_by_key(discovery.targets, destination)
        if target is None:
            detail = next(iter(discovery.errors.values()), "")
            suffix = f" {detail}" if detail else ""
            flash(f"That project target is unavailable.{suffix}", "warn")
            return _back_to_library()
        # An operator send: the repo's own docs/TODO.md, never WIRELINE.md.
        outcome = result_actions.send_library_project_todo(
            store,
            subject_kind=subject_kind,
            subject_id=subject_id,
            target=target,
            actor=_ACTOR,
            note=(request.form.get("note") or "").strip()[:500],
        )

    current_app.config["CENTRE_DB"].record_audit(
        f"library.{action}",
        f"{subject_kind}:{subject_id}",
    )
    flash(outcome.message, "ok" if outcome.ok else "warn")
    return _back_to_library()


@bp.post("/library/<item_id>/keep")
def library_keep(item_id: str):
    """Add one Library source to Reference and retain a durable source-level receipt."""
    config = current_app.config["CENTRE"]
    with intel_store(config, write=True) as store:
        from intel import result_actions

        outcome = result_actions.keep_library_item(
            store,
            item_id=item_id,
            note=(request.form.get("note") or "").strip(),
            actor=_ACTOR,
        )
    current_app.config["CENTRE_DB"].record_audit("reference.keep", item_id)
    flash(outcome.message, "ok" if outcome.ok else "warn")
    return _back_to_library()


@bp.post("/library/<item_id>/unkeep")
def library_unkeep(item_id: str):
    """Clear one source's Reference stamp without changing any linked Inbox result."""
    config = current_app.config["CENTRE"]
    with intel_store(config, write=True) as store:
        store.unmark_reference(item_id)
    current_app.config["CENTRE_DB"].record_audit("reference.unkeep", item_id)
    return _back_to_library()


@bp.post("/library/<item_id>/note")
def library_reference_note(item_id: str):
    """Edit or clear a kept source's reference note; the item stays kept either way.

    The note is stored on the item and searched by the Library and MCP.
    """
    config = current_app.config["CENTRE"]
    note = "" if request.form.get("clear") else (request.form.get("note") or "").strip()
    with intel_store(config, write=True) as store:
        saved = store.set_reference_note(item_id, note)
    current_app.config["CENTRE_DB"].record_audit("reference.note", item_id)
    if not saved:
        flash("Only a kept reference can have a note.", "warn")
    else:
        flash("Saved the reference note." if note else "Cleared the reference note.", "ok")
    return _back_to_library()


def _back_to_library():
    return redirect(
        url_for(
            "library.library_page",
            kind=request.form.get("kind") or None,
            tag=request.form.getlist("tag") or None,
            source=request.form.get("source") or None,
            collection=request.form.get("collection") or None,
            q=request.form.get("q") or None,
            age=request.form.get("age") or None,
            sort=request.form.get("sort") or None,
            destination=request.form.get("research_destination") or None,
            type=request.form.get("research_type") or None,
            sel=request.form.get("sel") or None,
            view=request.form.get("view") or None,
        )
    )


@bp.post("/library/<item_id>/collection/<slug>/remove")
def library_collection_remove(item_id: str, slug: str):
    """Pull one item off a collection shelf. The store tombstones the pair (the row stays with
    ``removed_at`` set), so the auto-classifier never puts it back — an operator removal is a
    standing decision, not a one-off. Idempotent: removing an already-removed pair is a no-op."""
    config = current_app.config["CENTRE"]
    with intel_store(config, write=True) as store:
        store.remove_collection(item_id, slug)
    current_app.config["CENTRE_DB"].record_audit(
        "collection.remove", f"{slug}:{item_id}"
    )
    return redirect(
        url_for(
            "library.library_page",
            collection=slug or None,
            kind=request.form.get("kind") or None,
            tag=request.form.getlist("tag") or None,
            source=request.form.get("source") or None,
            q=request.form.get("q") or None,
            destination=request.form.get("research_destination") or None,
            age=request.form.get("age") or None,
            sort=request.form.get("sort") or None,
            sel=request.form.get("sel") or None,
            view=request.form.get("view") or None,
        )
    )


@bp.get("/reference")
def reference_redirect():
    """The Reference shelf merged into Library; 301 so old links/bookmarks survive."""
    return redirect(url_for("library.library_page", kind="kept"), code=301)
