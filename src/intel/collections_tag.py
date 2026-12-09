"""Deterministically assign worthwhile items to one subject collection.

Collection definitions live in ``configs/collections.json`` (loaded by ``intel.vocabulary``).
Assignment uses source metadata already stored or configured by the pipeline. A curated X-list
label wins when it names a collection (its slug or one of its ``aliases``); otherwise the item's
scorer ``topic_tag`` is matched the same way. Unknown values are left unassigned. No content is
sent to a model and no guessed category is produced.

Operator removals remain tombstones in ``collection_members``. ``ItemStore.assign_collection``
therefore continues to prevent automatic assignment from resurrecting a rejected membership.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from typing import Any, Callable, Mapping, Optional

from .brief_engine import SAVE_KINDS
from .schema import IntelItem, model_input_allowed, utcnow
from .store import ItemStore
from .vocabulary import COLLECTIONS, normalise_key as _normalise_key

MIN_RELEVANCE = 6.0

# Slug or alias -> collection slug, from the loaded definitions. Anything else is unassigned.
SUBJECT_KEYS: Mapping[str, str] = {
    key: definition["slug"]
    for definition in COLLECTIONS
    for key in (definition["slug"], *definition["aliases"])
}
# A verdict is current only under the same mapping: editing the definitions re-evaluates items.
COLLECTIONS_CHECK_VERSION = "subjects-v3-" + hashlib.sha256(
    json.dumps(SUBJECT_KEYS, sort_keys=True).encode()
).hexdigest()[:12]


def source_labels_from_x_list_specs(value: str) -> dict[str, str]:
    """Return ``x-list:<id> -> label`` from the collector's ``id[:label[:weight]]`` setting."""
    labels: dict[str, str] = {}
    for raw in (value or "").split(","):
        parts = [part.strip() for part in raw.split(":")]
        if not parts or not parts[0] or len(parts) < 2 or not parts[1]:
            continue
        labels[f"x-list:{parts[0]}"] = parts[1]
    return labels


def _source_label(
    item: IntelItem, source_labels: Optional[Mapping[str, str]] = None
) -> str:
    if item.source_kind != "x_list":
        return ""
    configured = (source_labels or {}).get(item.source)
    stored = item.provenance.get("list_label") or item.provenance.get("x_list_label")
    return _normalise_key(configured or stored)


def subject_decision(
    item: IntelItem, source_labels: Optional[Mapping[str, str]] = None
) -> tuple[Optional[str], str]:
    if item.source_kind == "x_list":
        label = _source_label(item, source_labels)
        subject = SUBJECT_KEYS.get(label)
        if subject:
            return subject, f"curated-x-list:{label}"

    subject = subject_for_topic_tag(item.provenance.get("topic_tag"))
    if subject:
        topic_tag = _normalise_key(item.provenance.get("topic_tag"))
        return subject, f"topic-tag:{topic_tag}"
    return None, "unassigned"


def subject_for_topic_tag(value: object) -> Optional[str]:
    """Map a topic tag to a collection by slug or alias, without consulting source metadata."""
    return SUBJECT_KEYS.get(_normalise_key(value))


def subject_for_item(
    item: IntelItem, *, source_labels: Optional[Mapping[str, str]] = None
) -> Optional[str]:
    """Return exactly one controlled subject, or ``None``. This function never calls a model."""
    return subject_decision(item, source_labels)[0]


def is_current_verdict(
    value: object,
    *,
    item: Optional[IntelItem] = None,
    source_labels: Optional[Mapping[str, str]] = None,
) -> bool:
    """Whether the verdict version and deterministic inputs still match."""
    if not isinstance(value, dict) or value.get("version") != COLLECTIONS_CHECK_VERSION:
        return False
    if item is None:
        return True
    return (
        value.get("source_label", "") == _source_label(item, source_labels)
        and value.get("topic_tag", "")
        == _normalise_key(item.provenance.get("topic_tag"))
    )


def is_eligible(item: IntelItem, *, reference_at: Optional[str] = None) -> bool:
    """Apply the value floor before deterministic subject evaluation."""
    if not model_input_allowed(item.source, item.source_kind):
        return False
    if reference_at:
        return True
    if item.source_kind in SAVE_KINDS:
        return True
    try:
        return float(item.scores.get("relevance_to_me", 0) or 0) >= MIN_RELEVANCE
    except (TypeError, ValueError):
        return False


def select_candidates(
    store: ItemStore,
    *,
    window_days: int = 30,
    limit: Optional[int] = None,
    scan_limit: int = 5000,
    source_labels: Optional[Mapping[str, str]] = None,
) -> list[IntelItem]:
    """Eligible items with no live subject and no current-version evaluation, newest first."""
    since = None if window_days <= 0 else (utcnow() - timedelta(days=window_days)).isoformat()
    rows = store.list_collection_candidates(since_iso=since, limit=scan_limit)
    picked = [
        row["item"]
        for row in rows
        if not is_current_verdict(
            row["item"].provenance.get("collections_checked"),
            item=row["item"],
            source_labels=source_labels,
        )
        and is_eligible(row["item"], reference_at=row["reference_at"])
    ]
    return picked[:limit] if limit else picked


def run_assignment(
    store: ItemStore,
    *,
    window_days: int = 30,
    limit: Optional[int] = None,
    dry_run: bool = False,
    source_labels: Optional[Mapping[str, str]] = None,
    progress: Callable[[str], Any] = print,
) -> dict[str, Any]:
    """Evaluate each candidate once and assign at most one subject without any model call."""
    items = select_candidates(
        store,
        window_days=window_days,
        limit=limit,
        source_labels=source_labels,
    )
    decisions = [(item, *subject_decision(item, source_labels)) for item in items]
    summary: dict[str, Any] = {
        "selected": len(items),
        "evaluated": 0,
        "assigned": 0,
        "unassigned": 0,
        "skipped_existing": 0,
        "by_collection": {},
    }

    if dry_run:
        would_assign = sum(subject is not None for _item, subject, _basis in decisions)
        summary["would_assign"] = would_assign
        summary["would_unassigned"] = len(decisions) - would_assign
        summary["sample"] = [
            {
                "id": item.id,
                "source_kind": item.source_kind,
                "title": (item.title or "")[:80],
                "subject": subject,
                "basis": basis,
            }
            for item, subject, basis in decisions[:5]
        ]
        progress(
            f"[collections] DRY RUN: would evaluate {len(items)} item(s); "
            f"assign={would_assign} unassigned={len(items) - would_assign}"
        )
        return summary

    for item, subject, basis in decisions:
        wrote = False
        if subject is None:
            summary["unassigned"] += 1
        else:
            wrote = store.assign_collection(item.id, subject, source="auto", note=f"rule={basis}")
            if wrote:
                summary["assigned"] += 1
                summary["by_collection"][subject] = summary["by_collection"].get(subject, 0) + 1
            else:
                summary["skipped_existing"] += 1

        verdict = {
            "version": COLLECTIONS_CHECK_VERSION,
            "checked_at": utcnow().isoformat(),
            "source_label": _source_label(item, source_labels),
            "topic_tag": _normalise_key(item.provenance.get("topic_tag")),
            "subject": subject,
            "basis": basis,
            "membership_written": wrote,
        }
        if not store.set_collections_checked(item.id, verdict):
            raise RuntimeError(
                f"collection verdict could not be stored for missing item {item.id!r}"
            )
        summary["evaluated"] += 1

    progress(
        f"[collections] evaluated={summary['evaluated']} assigned={summary['assigned']} "
        f"unassigned={summary['unassigned']} skipped={summary['skipped_existing']}"
    )
    return summary
