"""Durable Inbox-result actions with idempotent project candidate delivery."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import code_check
from .focus import load_focus_registry
from .project_delivery import (
    ProjectDeliveryError,
    ProjectTarget,
    append_project_todo,
    target_by_key,
    withdraw_project_todo_entry,
)
from .schema import automatic_project_route_eligible
from .store import ItemStore

_RESERVED_MARKER = re.compile(
    r"<!--\s*(?:inbox-result|library-subject|wireline-todo)\s*:",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ActionOutcome:
    ok: bool
    action_id: int
    message: str
    receipt: str = ""


def _safe_text(value: object) -> str:
    """Keep stored source text from impersonating an Wireline idempotency marker."""
    text = str(value or "")
    return _RESERVED_MARKER.sub(
        lambda match: "&lt;" + match.group(0)[1:],
        text,
    )


def _evidence_urls(result: dict) -> list[str]:
    return list(
        dict.fromkeys(
            _safe_text(url)
            for evidence in result.get("evidence", [])
            if (url := str(evidence.get("source_url") or "").strip())
        )
    )


# Deliberate operator saves outrank list-derived leads; repo agents weigh notes by this line.
_SAVE_PROVENANCE = {
    "x_bookmark": "bookmarked on X",
    "youtube_save": "saved to a YouTube playlist",
}


def _provenance(store: ItemStore, result: dict) -> str:
    """Name where a result came from: any operator save wins, else the primary feed source."""
    evidence = result.get("evidence") or []
    for row in evidence:
        label = _SAVE_PROVENANCE.get(str(row.get("source_kind") or ""))
        if label:
            return label
    if not evidence:
        return ""
    primary = evidence[0]
    kind = _compact(primary.get("source_kind")) or "unknown"
    if kind == "x_list":
        item = store.get_item(str(primary.get("item_id") or ""))
        if item is not None:
            lane = _compact(
                item.provenance.get("list_label")
                or item.provenance.get("list_id")
                or item.source.partition(":")[2]
            )
            if lane:
                return f"feed: {kind} ({lane})"
    return f"feed: {kind}"


def _type_label(store: ItemStore, result_id: str) -> str:
    """The card's type: the label of its first Focus area that has one (``SEO``, ``X``), else "".
    A missing or invalid registry is no type, never an error."""
    keys = store.result_focus_areas(result_id)
    if not keys:
        return ""
    try:
        areas = load_focus_registry().by_key
    except ValueError:
        return ""
    return next((areas[key].label for key in keys if key in areas and areas[key].label), "")


def _typed_title(result: dict, label: str) -> str:
    title = _compact(result["title"])
    return f"{_compact(label)} · {title}" if label else title


def _candidate_entry(result: dict, provenance: str, label: str = "") -> str:
    evidence = _evidence_urls(result)
    title = _typed_title(result, label)
    body = _compact(result["body"])
    lines = [f"- [ ] **{title}** — {body}"]
    if provenance:
        lines.append(f"  Source: {provenance}")
    if evidence:
        lines.append("  Evidence: " + " · ".join(evidence))
    return "\n".join(lines)


def _compact(value: object) -> str:
    return re.sub(r"\s+", " ", _safe_text(value)).strip()


_LIBRARY_BODY_LIMIT = 1_200


def _first_excerpt(*values: object, limit: int = _LIBRARY_BODY_LIMIT) -> str:
    for value in values:
        text = _compact(value)
        if not text:
            continue
        if len(text) <= limit:
            return text
        cut = text.rfind(" ", 0, limit)
        return text[: cut if cut > limit // 2 else limit].rstrip() + " …"
    return ""


def _active_result(
    store: ItemStore, result_id: str
) -> tuple[Optional[dict], Optional[ActionOutcome]]:
    result = store.get_inbox_result(result_id)
    if result is None:
        return None, ActionOutcome(False, 0, f"Unknown result: {result_id}")
    if not result["is_active"]:
        return None, ActionOutcome(False, 0, "Result is not in the Active Inbox")
    return result, None



def send_project_candidate(
    store: ItemStore,
    result_id: str,
    *,
    target: ProjectTarget,
    actor: str = "classifier",
    refresh_automatic: bool = False,
) -> ActionOutcome:
    """Automatically route a review candidate into one discovered project's ``docs/WIRELINE.md``
    without executing the proposed work. Only automatic routing writes the Wireline list; every
    operator send goes to the repo's own ``docs/TODO.md`` (``send_project_todo``).

    Uses the Active Inbox scope plus the schema eligibility gate (including the SOC exclusion)
    and leaves the result New so the operator still sees it.
    ``refresh_automatic`` rewrites an automatic note that a later card refresh superseded,
    preserving checkbox, notes and review lines (see ``list_refreshed_automatic_routes``).
    An entry ``withdraw_result_deliveries`` removed is never re-filed or refreshed.
    """
    result = store.get_inbox_result(result_id)
    if result is None:
        return ActionOutcome(False, 0, f"Unknown result: {result_id}")
    if not (
        store.is_active_inbox_result(result_id)
        and result["review_state"] == "new"
        and result["route_mode"] == "auto_candidate"
        and result["suggested_destination"] == target.name
        and automatic_project_route_eligible(
            result["category"], result["suggested_destination"]
        )
    ):
        return ActionOutcome(False, 0, "Result is not eligible for automatic project routing")

    # Queue is the older spelling of an operator project send; reuse either spelling
    # so an automatic delivery reuses that action and is not receipted twice.
    prior = next(
        (
            existing
            for existing in result.get("actions", [])
            if existing["destination"] == target.key
            and existing["action_kind"] in {"queue", "send_candidate"}
        ),
        None,
    )
    requested_kind = prior["action_kind"] if prior is not None else "send_candidate"
    # The operator dismissed the card or moved it to another project and its entry was withdrawn.
    if prior is not None and prior.get("withdrawn_at") is not None:
        return ActionOutcome(False, 0, "Withdrawn entry is not re-filed automatically")
    # A card refresh superseded the earlier delivery: rewrite that entry with the new decision
    # (the flag survives a failed attempt and clears on the next success).
    if refresh_automatic and not (prior is not None and prior["superseded"]):
        return ActionOutcome(False, 0, "No superseded automatic note to refresh")
    action = store.request_inbox_action(
        result_id,
        requested_kind,
        destination=target.key,
        actor=actor,
    )
    if action.id is None:
        raise RuntimeError("persisted action has no id")
    action_id = action.id
    already_delivered = action.delivery_state == "succeeded"
    if already_delivered:
        if not action.receipt or action.error:
            return ActionOutcome(
                False, action_id, "Existing candidate receipt conflicts with this delivery"
            )
        if not refresh_automatic:
            return ActionOutcome(
                True, action_id, "Candidate was already delivered", action.receipt
            )

    marker = f"<!-- inbox-result:{result_id} -->"
    entry = _candidate_entry(result, _provenance(store, result), _type_label(store, result_id))
    # A high-importance card may carry a read-only code check (off by default; never blocks).
    check = code_check.entry_line(store, result, target, allow_run=not already_delivered)
    if check:
        entry += f"\n  {_compact(check)}"
    try:
        write_result = append_project_todo(
            target, f"{entry}\n  {marker}", marker,
            require_existing=already_delivered,
            refresh=refresh_automatic,
            importance=str(result.get("importance") or "medium"),
        )
        settled = store.transition_inbox_action(
            action_id,
            state="succeeded",
            actor=actor,
            receipt=write_result.receipt,
        )
        if not settled:
            return ActionOutcome(
                False, action_id, "Candidate was written but receipt did not settle"
            )
        if already_delivered and not write_result.wrote:
            return ActionOutcome(
                True, action_id, "Candidate was already delivered", write_result.receipt
            )
        verb = "Added" if write_result.wrote else "Recovered"
        return ActionOutcome(
            True,
            action_id,
            f"{verb} review candidate in {target.key}",
            write_result.receipt,
        )
    except (OSError, ProjectDeliveryError) as exc:
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
        if not already_delivered:
            store.transition_inbox_action(
                action_id,
                state="failed",
                actor=actor,
                error=error,
            )
        return ActionOutcome(
            False, action_id, f"Could not write {target.key}/docs/WIRELINE.md: {exc}",
            action.receipt if already_delivered else "",
        )


TODO_PREFIX = "todo:"  # action destination of a card put in a repo's own docs/TODO.md


def todo_destination(target: ProjectTarget) -> str:
    return TODO_PREFIX + target.key


def in_todo(result: Optional[dict], project: str) -> bool:
    """The card already has an entry in ``project``'s own ``docs/TODO.md``."""
    return any(
        str(action["destination"]).startswith(TODO_PREFIX)
        and str(action["destination"]).rpartition(":")[2] == project
        and action["action_kind"] == "send_candidate" and action["delivery_state"] == "succeeded"
        for action in (result or {}).get("actions") or []
    )


_SENTENCE = re.compile(r"(?<=[.!?])\s")
_PROPOSAL_LINE = re.compile(r"^\s*Proposal(?: → [^:]+)?:\s*(.+)$", re.MULTILINE)
_GENERIC_QUESTION = re.compile(r"^Should we (?:investigate|look at|consider)\b", re.IGNORECASE)
_BODY_LABEL = re.compile(
    r"^\s*(?:Inferred save intent|Proposal(?: → [^:]+)?|Already have|Source|Evidence)\s*:", re.I)


def _one_line(value: object, limit: int) -> str:
    """Whitespace-collapsed ``value`` within ``limit`` characters, cut at a word boundary."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:—-") + "…"


def _first_sentence(text: object) -> str:
    compact = " ".join(str(text or "").split())
    return _SENTENCE.split(compact, maxsplit=1)[0] if compact else ""


def summary_line(card: dict, limit: int = 300) -> str:
    """What to do, in one line: the proposal sentence from the card body, else a specific decision
    question, else the first sentence of the body (what the thing is)."""
    body = str(card.get("body") or "")
    proposal = _PROPOSAL_LINE.search(body)
    if proposal:
        return _one_line(_first_sentence(proposal.group(1)), limit)
    question = str(card.get("decision_question") or "").strip()
    if question and not _GENERIC_QUESTION.match(question):
        return _one_line(question, limit)
    return _one_line(_first_sentence(body) or question, limit)


def what_it_is(card: dict, limit: int = 280) -> str:
    """The first one or two sentences of the card body's description (before its labelled lines)."""
    lines = []
    for line in str(card.get("body") or "").splitlines():
        if _BODY_LABEL.match(line):
            break
        lines.append(line)
    parts = [part for part in _SENTENCE.split(" ".join(" ".join(lines).split())) if part][:2]
    kept = ""
    for part in parts:
        candidate = f"{kept} {part}".strip()
        if len(candidate) > limit:
            break
        kept = candidate
    return kept or (_one_line(parts[0], limit) if parts else "")


def todo_entry(result: dict, *, label: str = "") -> tuple[str, list[str]]:
    """The card's ``docs/TODO.md`` entry line and its indented lines (without the indent).
    ``label`` is the card's type (``_type_label``), shown before the title."""
    from .project_list_text import todo_marker

    what = _compact(what_it_is(result, 280))
    evidence = _evidence_urls(result)
    head = f"- [ ] **{_typed_title(result, label)}** — {what or 'see the Wireline card'}"
    if evidence:
        head += f" ({evidence[0]})"
    lines = []
    proposal = _compact(summary_line(result, 400))
    if proposal:
        lines.append("Proposal: " + proposal)
    return f"{head} {todo_marker(result['id'])}", lines


def utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def send_project_todo(
    store: ItemStore,
    result_id: str,
    *,
    target: ProjectTarget,
    targets: tuple[ProjectTarget, ...] = (),
    note: str = "",
    extra_lines: tuple[str, ...] = (),
    today: str = "",
    actor: str = "operator",
    upsert=None,
    mark_done=None,
) -> ActionOutcome:
    """Every operator Inbox send (web UI Send): put the card in the repo's own ``docs/TODO.md``
    (append-only, see ``project_delivery.upsert_project_todo``) — the operator looked at it and
    wants to do or plan it in a session (not an approval).
    Only automatic routing (``send_project_candidate``) writes ``docs/WIRELINE.md``.

    Re-sending only adds new lines; ``note`` becomes an ``Operator note <today>:`` line. Recorded
    as an operator ``send_candidate`` to ``todo:<host>:<project>`` (operator-filed in the Inbox,
    delivered for the router, never withdrawn). Afterwards the card's open WIRELINE.md entry in
    that repo is marked done ("moved to docs/TODO.md") and its filings in other projects (from
    ``targets``) are withdrawn; a failed tidy-up is named in the message, the to-do entry stands.
    """
    from .project_delivery import mark_project_entry_done, upsert_project_todo

    result, refused = _active_result(store, result_id)
    if refused is not None or result is None:
        return refused or ActionOutcome(False, 0, "Result is not in the Active Inbox")
    today = today or utc_today()
    entry, lines = todo_entry(result, label=_type_label(store, result_id))
    if note := _compact(note)[:500].rstrip():
        lines.append(f"Operator note {today}: {note}")
    lines += [line for line in extra_lines if line]
    action = store.request_inbox_action(
        result_id, "send_candidate", destination=todo_destination(target), actor=actor,
    )
    if action.id is None:
        raise RuntimeError("persisted action has no id")
    receipt = (action.receipt if action.delivery_state == "succeeded"
               else f"{target.key}/docs/TODO.md#wireline-todo:{result_id}")
    try:
        wrote = (upsert or upsert_project_todo)(target, result_id, entry, lines)
    except (OSError, ProjectDeliveryError) as exc:
        if action.delivery_state != "succeeded":
            store.transition_inbox_action(
                action.id, state="failed", actor=actor, error=f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        return ActionOutcome(False, action.id, f"Could not write {target.key}/docs/TODO.md: {exc}")
    if not store.transition_inbox_action(
        action.id, state="succeeded", actor=actor, receipt=receipt, mark_seen=True,
    ):
        return ActionOutcome(False, action.id, "To-do entry was written but receipt did not settle")
    message = f"Added to {target.name}'s to-do" if wrote else f"Already in {target.name}'s to-do"
    problems = []
    queued_here = any(a["destination"] == target.key for a in withdrawable_deliveries(result))
    try:
        if result.get("auto_filed") or queued_here:
            moved = (mark_done or mark_project_entry_done)(
                target, result_id, "moved to docs/TODO.md", today)
            if wrote and queued_here and moved:
                message = f"Moved from {target.name}'s queue to its to-do"
    except (OSError, ProjectDeliveryError) as exc:
        problems.append(f"its WIRELINE.md entry was not marked done: {exc}")
    try:
        for withdrawn in withdraw_result_deliveries(
            store, result_id, targets=targets, keep_destination=target.key, actor=actor,
        ):
            if not withdrawn.ok:
                problems.append(withdrawn.message)
    except Exception as exc:  # noqa: BLE001 - the to-do entry stands; say what was left
        problems.append(f"earlier project entries not withdrawn: {type(exc).__name__}: {exc}")
    if problems:
        message += " (" + "; ".join(problems) + ")"
    return ActionOutcome(True, action.id, message, receipt)


def _project_destination(destination: str) -> bool:
    """A host-qualified project key (``server:wireline``), not ``unresolved:``, an older queue or a
    ``todo:`` entry (the repo's own TODO.md is append-only: never withdrawn)."""
    host, sep, name = destination.partition(":")
    return bool(sep and host and name) and host not in ("unresolved", "todo")


def withdrawable_deliveries(
    result: dict, *, keep_destination: Optional[str] = None
) -> list[dict]:
    """The result's project sends whose list entry may still be filed, except one destination.

    A succeeded send landed an entry; so did a superseded one whose refresh then failed. A
    withdrawn send has nothing left to withdraw.
    """
    return [
        action
        for action in result.get("actions") or []
        if action["action_kind"] in {"queue", "send_candidate"}
        and action["destination"] != keep_destination
        and _project_destination(str(action["destination"]))
        and action.get("withdrawn_at") is None
        and (
            action["delivery_state"] == "succeeded"
            or (action["delivery_state"] == "failed" and bool(action.get("superseded")))
        )
    ]


def list_status(result: Optional[dict], *, skip_queue: str = "") -> str:
    """Where the card already has a list entry, for Telegram: ``"Already in: foundry to-do ·
    orchard queue"`` or ''. A to-do is the repo's ``docs/TODO.md``; a queue is its
    ``docs/WIRELINE.md``. ``<project> (same story)`` means another card of the same story holds
    the note there (its queue or, once moved, its to-do). A queue entry the card moved into that
    repo's to-do is not repeated; ``skip_queue`` (a project name) leaves out the project whose
    queue the message itself lists."""
    if not result:
        return ""
    todos = [
        str(action["destination"]).rpartition(":")[2]
        for action in result.get("actions") or []
        if str(action["destination"]).startswith(TODO_PREFIX)
        and action["action_kind"] == "send_candidate" and action["delivery_state"] == "succeeded"
    ]
    queues = [str(action["destination"]).partition(":")[2] for action in withdrawable_deliveries(result)]
    story = result.get("story_filing")
    story_name = str((story or {}).get("destination") or "").partition(":")[2]
    labels = [f"{name} to-do" for name in dict.fromkeys(todos)]
    labels += [f"{name} queue" for name in dict.fromkeys(queues)
               if name and name not in todos and name != skip_queue]
    if story_name and story_name not in (*todos, *queues, skip_queue):
        labels.append(f"{story_name} (same story)")
    return "Already in: " + " · ".join(labels) if labels else ""


def withdraw_result_deliveries(
    store: ItemStore,
    result_id: str,
    *,
    targets: list[ProjectTarget] | tuple[ProjectTarget, ...],
    keep_destination: Optional[str] = None,
    actor: str = "operator",
) -> list[ActionOutcome]:
    """Withdraw the Wireline list entries this result's sends filed, except ``keep_destination``.

    Dismissing a card withdraws them all; an operator send to one project withdraws the others.
    Each send resolves its target by key in ``targets`` and records the outcome on its own
    action: withdrawn (also when the entry was already gone) or the error. A ticked entry is
    the repo's own record: it stays, reported as kept, and the action is unchanged. Failures
    never raise; one outcome per send, in action order.
    """
    result = store.get_inbox_result(result_id)
    if result is None:
        return []
    marker = f"<!-- inbox-result:{result_id} -->"
    outcomes: list[ActionOutcome] = []
    for action in withdrawable_deliveries(result, keep_destination=keep_destination):
        action_id = int(action["id"])
        destination = str(action["destination"])
        target = target_by_key(targets, destination)
        try:
            if target is None:
                raise ProjectDeliveryError("that project target is unavailable")
            withdrawal = withdraw_project_todo_entry(target, marker)
        except (OSError, ProjectDeliveryError) as exc:
            store.record_inbox_action_withdrawal(
                action_id, actor=actor,
                error=f"Withdrawal failed: {type(exc).__name__}: {str(exc)[:300]}",
            )
            outcomes.append(ActionOutcome(
                False, action_id, f"Could not withdraw the entry from {destination}: {exc}"
            ))
            continue
        if withdrawal.outcome == "ticked":
            outcomes.append(ActionOutcome(
                True, action_id, f"Kept the ticked entry in {destination}", withdrawal.receipt
            ))
            continue
        store.record_inbox_action_withdrawal(action_id, actor=actor, receipt=withdrawal.receipt)
        message = (
            f"Withdrew the entry from {destination}" if withdrawal.wrote
            else f"The entry in {destination} was already gone"
        )
        outcomes.append(ActionOutcome(True, action_id, message, withdrawal.receipt))
    return outcomes


def keep_result(
    store: ItemStore, result_id: str, *, note: str = "", actor: str = "operator"
) -> ActionOutcome:
    """Keep a result's primary source; a non-empty ``note`` becomes its reference note."""
    result, refused = _active_result(store, result_id)
    if refused is not None or result is None:
        return refused or ActionOutcome(False, 0, "Result is not in the Active Inbox")
    if not any(e["evidence_role"] == "primary" for e in result["evidence"]):
        # A research-only Focus proposal has no source item to file; Send still works.
        return ActionOutcome(False, 0, "This result has no source item to keep")
    action = store.request_inbox_action(result_id, "keep", actor=actor)
    if action.id is None:
        raise RuntimeError("persisted action has no id")
    action_id = action.id
    if not store.complete_inbox_keep(action_id, actor=actor, note=note):
        return ActionOutcome(False, action_id, "Keep action did not settle")
    settled = store.get_inbox_result(result_id)
    current = next(
        (
            row
            for row in (settled or {}).get("actions", [])
            if int(row["id"]) == action_id
        ),
        None,
    )
    receipt = current.get("receipt", "") if current else ""
    if action.delivery_state != "succeeded":
        message = "Kept primary source in Library"
    elif note.strip():
        message = "Result was already kept; saved the reference note"
    else:
        message = "Result was already kept"
    return ActionOutcome(True, action_id, message, receipt)


def _library_subject(
    store: ItemStore, subject_kind: str, subject_id: str
) -> dict[str, object]:
    """Load action text only from the addressed stored item."""
    subject_kind = subject_kind.strip()
    subject_id = subject_id.strip()
    if subject_kind == "item":
        item = store.get_item(subject_id)
        if item is None:
            raise KeyError(f"Unknown Library item: {subject_id}")
        brief = store.get_brief(subject_id)
        body = _first_excerpt(
            (item.enrichment or {}).get("condensed"),
            item.summary,
            brief,
            item.text,
        )
        evidence = [
            url
            for url in (item.canonical_url or item.url,)
            if isinstance(url, str) and url.strip()
        ]
        return {
            "title": item.title,
            "body": body,
            "evidence": evidence,
        }
    raise ValueError(f"Invalid Library subject kind: {subject_kind}")


def _library_subject_error(
    store: ItemStore, subject_kind: str, subject_id: str
) -> tuple[Optional[dict[str, object]], Optional[ActionOutcome]]:
    try:
        return _library_subject(store, subject_kind, subject_id), None
    except (KeyError, PermissionError, ValueError) as exc:
        message = exc.args[0] if exc.args else str(exc)
        return None, ActionOutcome(False, 0, str(message))


def keep_library_item(
    store: ItemStore,
    *,
    item_id: str,
    note: str = "",
    actor: str = "operator",
) -> ActionOutcome:
    """Reference one real Library item and retain the action beside its other receipts."""
    subject, refused = _library_subject_error(store, "item", item_id)
    if refused is not None or subject is None:
        return refused or ActionOutcome(False, 0, "Library item is unavailable")
    try:
        action = store.request_library_action(
            "item",
            item_id,
            "keep",
            actor=actor,
        )
    except (KeyError, ValueError) as exc:
        return ActionOutcome(False, 0, str(exc.args[0] if exc.args else exc))
    if action.id is None:
        raise RuntimeError("persisted Library action has no id")
    action_id = action.id
    if not store.mark_reference(item_id, note=note):
        error = f"Unknown Library item: {item_id}"
        if action.delivery_state != "succeeded":
            store.transition_library_action(
                action_id,
                state="failed",
                actor=actor,
                error=error,
            )
        return ActionOutcome(False, action_id, error)
    if action.delivery_state == "succeeded":
        return ActionOutcome(
            True,
            action_id,
            "Library item was already kept as a reference",
            action.receipt,
        )

    receipt = f"reference:{item_id}"
    if not store.transition_library_action(
        action_id,
        state="succeeded",
        actor=actor,
        receipt=receipt,
    ):
        return ActionOutcome(
            False,
            action_id,
            "Reference was kept but its Library receipt did not settle",
        )
    return ActionOutcome(
        True,
        action_id,
        "Kept Library item as a reference",
        receipt,
    )


def _library_todo_key(subject_kind: str, subject_id: str) -> str:
    """The Library subject's ``docs/TODO.md`` entry key (its ``wireline-todo`` marker)."""
    material = f"{subject_kind.strip()}\0{subject_id.strip()}".encode("utf-8")
    return "library:" + hashlib.sha256(material).hexdigest()


def send_library_project_todo(
    store: ItemStore,
    *,
    subject_kind: str,
    subject_id: str,
    target: ProjectTarget,
    note: str = "",
    today: str = "",
    actor: str = "operator",
) -> ActionOutcome:
    """The Library page's Send is an operator send: like ``send_project_todo`` it puts one real
    Library subject in the repo's own ``docs/TODO.md`` (``## From Wireline``, append-only; a
    re-send only adds new lines, ``note`` an ``Operator note <today>:`` line), without creating
    an Inbox result. Recorded as a Library ``send_candidate`` to ``todo:<host>:<project>``."""
    from .project_delivery import upsert_project_todo
    from .project_list_text import todo_marker

    subject, refused = _library_subject_error(store, subject_kind, subject_id)
    if refused is not None or subject is None:
        return refused or ActionOutcome(False, 0, "Library subject is unavailable")
    key = _library_todo_key(subject_kind, subject_id)
    evidence = [compact for value in subject.get("evidence") or [] if (compact := _compact(value))]
    what = _compact(subject["body"]) or "see the Wireline Library"
    entry = f"- [ ] **{_compact(subject['title'])}** — {what}"
    if evidence:
        entry += f" ({evidence[0]})"
    entry += f" {todo_marker(key)}"
    lines = []
    if note := _compact(note)[:500].rstrip():
        lines.append(f"Operator note {today or utc_today()}: {note}")
    try:
        action = store.request_library_action(
            subject_kind, subject_id, "send_candidate",
            destination=todo_destination(target), actor=actor,
        )
    except (KeyError, ValueError) as exc:
        return ActionOutcome(False, 0, str(exc.args[0] if exc.args else exc))
    if action.id is None:
        raise RuntimeError("persisted Library action has no id")
    receipt = (action.receipt if action.delivery_state == "succeeded"
               else f"{target.key}/docs/TODO.md#wireline-todo:{key}")
    try:
        wrote = upsert_project_todo(target, key, entry, lines)
    except (OSError, ProjectDeliveryError) as exc:
        if action.delivery_state != "succeeded":
            store.transition_library_action(
                action.id, state="failed", actor=actor,
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        return ActionOutcome(False, action.id, f"Could not write {target.key}/docs/TODO.md: {exc}")
    if not store.transition_library_action(
        action.id, state="succeeded", actor=actor, receipt=receipt,
    ):
        return ActionOutcome(False, action.id, "To-do entry was written but receipt did not settle")
    message = f"Added to {target.name}'s to-do" if wrote else f"Already in {target.name}'s to-do"
    return ActionOutcome(True, action.id, message, receipt)


def acknowledge_result(
    store: ItemStore, result_id: str, *, actor: str = "operator"
) -> ActionOutcome:
    """Record an explicit acknowledgement and mark the result seen."""
    _, refused = _active_result(store, result_id)
    if refused is not None:
        return refused
    action = store.request_inbox_action(result_id, "acknowledge", actor=actor)
    if action.id is None:
        raise RuntimeError("persisted action has no id")
    action_id = action.id
    receipt = f"inbox-result:{result_id}:acknowledged"
    if action.delivery_state == "succeeded":
        if action.receipt == receipt and action.error == "":
            return ActionOutcome(
                True, action_id, "Result was already acknowledged", receipt
            )
        return ActionOutcome(
            False, action_id, "Existing acknowledgement receipt conflicts"
        )
    if not store.transition_inbox_action(
        action_id,
        state="succeeded",
        actor=actor,
        receipt=receipt,
        mark_seen=True,
    ):
        return ActionOutcome(False, action_id, "Acknowledge action did not settle")
    return ActionOutcome(True, action_id, "Acknowledged result", receipt)
