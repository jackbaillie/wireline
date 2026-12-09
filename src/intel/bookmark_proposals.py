"""Daily bookmark actions enter the existing manual Focus -> Inbox path, never delivery.

Source evidence, not model-written titles or grouping, owns deduplication. Existing cards
(including dismissed, archived and historically automatic cards) are read, never refreshed.
"""
from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from .schema import utcnow
from .stories import x_story_anchor

if TYPE_CHECKING:
    from .store import ItemStore


DEFERRED_REASON = "Bookmark proposals are considered by the daily bookmark briefing."


def defer_bookmark_proposals(source_kind: str) -> bool:
    """The per-item reader and batch triage must leave X bookmark decisions to the daily brief.

    This gates proposal admission only: source analysis and urgent security alerts remain live.
    """
    return source_kind == "x_bookmark"


def _card_marker(card: dict[str, Any], *, created: bool = False) -> str:
    if card.get("archived_at"):
        return "Existing archived proposal in Wireline — not reopened"
    if card["review_state"] == "dismissed":
        return "Existing dismissed proposal in Wireline — not reopened"
    if card["route_mode"] == "auto_candidate":
        return "Existing proposal in Wireline (automatic routing)"
    if created:
        return "Manual proposal ready in Wireline"
    return "Existing manual proposal in Wireline"


def _listed(marker: str, card: dict[str, Any] | None) -> str:
    """``marker`` plus where the card is already listed (its repo's to-do or queue)."""
    from .result_actions import list_status  # lazy: triage and the store import this module

    status = list_status(card)
    return f"{marker} — {status}" if status else marker


def admit_groups(
    store: ItemStore, groups: list[dict[str, Any]], bookmarks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one truthful receipt per actionable group; callers persist before transport.

    Receipts retain the group's complete ``source_ids`` for rendering. ``result_id`` names
    the new card, or the first existing card; ``result_ids`` includes every reused card.
    ``status`` is ``admitted``, ``existing`` or ``failed``. Regrouping may combine existing
    cards: only previously uncovered sources enter a new manual card. A later reply also
    reuses a daily-bookmark card when its thread root, action kind, project and whitespace/
    case-normalized proposal all match. Different actions in one thread remain distinct.
    No existing content, routing mode or human disposition changes. Preview must not call here.
    """
    sources = {row["id"]: row for row in bookmarks}
    receipts: list[dict[str, Any]] = []
    for group in groups:
        action = group.get("action")
        if not action or action.get("kind") not in {"implement", "try", "investigate"}:
            continue
        source_ids = list(dict.fromkeys(group["source_ids"]))
        receipt: dict[str, Any] = {"source_ids": source_ids, "status": "failed"}
        run_id = None
        markers: list[str] = []
        result_ids: list[str] = []
        try:
            if not source_ids or any(source_id not in sources for source_id in source_ids):
                raise ValueError("action sources are missing from the bookmark input")
            existing = store.bookmark_proposal_cards(source_ids)
            covered = {source_id for card in existing for source_id in card["source_item_ids"]}
            roots: dict[str, str] = {}
            for source_id in sorted(set(source_ids) - covered):
                item = store.get_item(source_id)
                if item is None or not defer_bookmark_proposals(item.source_kind):
                    raise ValueError(f"not a stored X bookmark: {source_id}")
                roots[source_id] = x_story_anchor(item.native_id, item.enrichment.get("thread"))
            if roots:
                action_text = " ".join(action["proposal"].casefold().split())
                for card in store.bookmark_action_cards(action["kind"], action.get("project") or ""):
                    if " ".join(card["proposal"].casefold().split()) != action_text:
                        continue
                    card_roots = set()
                    for source_id in card["source_item_ids"]:
                        item = store.get_item(source_id)
                        if item is not None:
                            card_roots.add(x_story_anchor(
                                item.native_id, item.enrichment.get("thread"),
                            ))
                    matched = {source_id for source_id, root in roots.items() if root in card_roots}
                    if matched:
                        covered.update(matched)
                        if not any(existing_card["id"] == card["id"] for existing_card in existing):
                            existing.append(card)
            novel = sorted(set(source_ids) - covered)
            result_ids = [card["id"] for card in existing]
            markers = [_listed(_card_marker(card), store.get_inbox_result(card["id"]))
                       for card in existing]
            if novel:
                identity = "bookmark:" + hashlib.sha256(
                    json.dumps(novel, ensure_ascii=False, separators=(",", ":")).encode()
                ).hexdigest()
                now = utcnow().isoformat()
                run_id = store.start_focus_review_run(
                    "", "live", window_start=now, window_end=now,
                )
                proposal = {
                    "identity_key": identity, "kind": action["kind"],
                    "title": group["title"],
                    "what_it_is": (
                        f"{group['summary']}\n\nInferred save intent: {group['likely_intent']}"
                    ),
                    "proposal": action["proposal"], "project": action.get("project") or "",
                    "decision_question": f"Should we {action['kind']} {group['title']}?",
                    "evidence": "Saved bookmark sources; claims have not been independently verified.",
                    "evidence_status": "claimed", "source_item_ids": novel,
                    "source_urls": list(dict.fromkeys(
                        sources[source_id]["url"] for source_id in novel
                        if sources[source_id].get("url")
                    )),
                }
                proposal_id, added = store.upsert_focus_proposal(
                    proposal, run_id=run_id, area="", mode="live",
                )
                result_id = store.admit_focus_proposal(
                    proposal_id, new_source_ids=added, route_mode="manual", show_me=True,
                )
                receipt["result_id"] = result_id
                result_ids.append(result_id)
                card = store.get_inbox_result(result_id)
                if card is None:
                    raise RuntimeError("admission returned a missing Inbox card")
                markers.append(_listed(_card_marker(card, created=True), card))
                store.finish_focus_review_run(run_id, status="ok", lead_ids=novel)
                receipt["status"] = "admitted"
            else:
                receipt["status"] = "existing"
            if result_ids:
                receipt.setdefault("result_id", result_ids[0])
            receipt["marker"] = "; ".join(markers)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            receipt["error"] = error
            receipt["marker"] = "; ".join([*markers, "Proposal admission failed"])
            if run_id is not None:
                try:
                    store.finish_focus_review_run(run_id, status="failed", error=error)
                except Exception:
                    # The failure receipt must survive a store that cannot record its run either.
                    pass
        receipt["result_ids"] = result_ids
        receipts.append(receipt)
    return receipts
