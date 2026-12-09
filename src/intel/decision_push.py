"""Retry-safe Telegram (or, with Telegram off, Discord) alerts for new high-impact Inbox Decisions."""

from __future__ import annotations

import fcntl
import html
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Optional, TypedDict

from . import delivery, paths
from .telegram_delivery import ARROW, TelegramConfig, header, send_message

STATE_FILE = "high_impact_decisions.json"  # in the state directory


class DecisionPushResult(TypedDict):
    seeded: int
    sent: list[dict]


def _load_ledger(path: Path) -> Optional[tuple[list[str], list[str]]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise ValueError(f"decision push ledger has an invalid schema: {path}")
    seen_ids = payload.get("seen_ids")
    attempting_ids = payload.get("attempting_ids", [])
    if (
        not isinstance(seen_ids, list)
        or any(not isinstance(result_id, str) or not result_id for result_id in seen_ids)
        or not isinstance(attempting_ids, list)
        or any(
            not isinstance(result_id, str) or not result_id
            for result_id in attempting_ids
        )
    ):
        raise ValueError(f"decision push ledger has invalid collections: {path}")
    return list(dict.fromkeys(seen_ids)), list(dict.fromkeys(attempting_ids))


def _write_ledger(
    path: Path,
    seen_ids: list[str],
    attempting_ids: Optional[list[str]] = None,
) -> None:
    """Fsync and atomically replace the cutover, in-flight, and successful-send ledger."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            json.dump(
                {
                    "schema_version": 2,
                    "seen_ids": seen_ids,
                    "attempting_ids": attempting_ids or [],
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
        temporary = None
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _decision_record(row: dict) -> dict:
    fields = (
        "id",
        "title",
        "body",
        "decision_question",
        "admission_reason",
        "category",
        "subject_identity",
        "importance",
        "result_kind",
        "suggested_destination",
        "created_at",
    )
    return {field: row.get(field) for field in fields}


def _escaped(value: object, limit: int) -> str:
    escaped = html.escape(str(value or ""), quote=False)
    if len(escaped) <= limit:
        return escaped
    cut = escaped[: limit - 1]
    if cut.rfind("&") > cut.rfind(";"):
        cut = cut[: cut.rfind("&")]
    return cut.rstrip() + "…"


def _cut(value: object, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _evidence_url(row: dict) -> str:
    for evidence in row.get("evidence") or []:
        url = str(evidence.get("source_url") or "").strip()
        if url:
            return url
    return ""


def format_decision_message(row: dict) -> str:
    """Render one bounded high-impact Decision as a single Telegram-safe HTML message."""
    title = _escaped(row.get("title") or "High-impact decision", 500)
    question = _escaped(row.get("decision_question"), 1000)
    reason = _escaped(row.get("admission_reason"), 700)
    body = _escaped(row.get("body"), 1400)
    destination = _escaped(row.get("suggested_destination"), 200)
    parts = [header("decision")]
    if question:
        parts.append(f"<b>{question}</b>")
    parts.append(title)
    if body:
        parts.append(body)
    if reason:
        parts.append(f"<b>Why now:</b> {reason}")
    if destination:
        parts.append(f"<b>Project:</b> {destination}")
    url = _evidence_url(row)
    if url:
        parts.append(f'<a href="{html.escape(url, quote=True)}">{ARROW}</a>')
    return "\n\n".join(parts)


def format_decision_markdown(row: dict) -> str:
    """The same Decision as Discord markdown, without the header line ``delivery.post_alert`` adds."""
    question = _cut(row.get("decision_question"), 1000)
    parts = [f"**{question}**"] if question else []
    parts.append(_cut(row.get("title") or "High-impact decision", 500))
    body = _cut(row.get("body"), 1400)
    if body:
        parts.append(body)
    reason = _cut(row.get("admission_reason"), 700)
    if reason:
        parts.append(f"**Why now:** {reason}")
    destination = _cut(row.get("suggested_destination"), 200)
    if destination:
        parts.append(f"**Project:** {destination}")
    url = _evidence_url(row)
    if url:
        parts.append(f"[{ARROW}]({url})")
    return "\n\n".join(parts)


def push_high_impact_decisions(
    store,
    *,
    config: Optional[TelegramConfig] = None,
    state_path: Optional[Path] = None,
    limit: int = 1000,
    send: bool = True,
    sender: Callable[..., list[int]] = send_message,
) -> DecisionPushResult:
    """Send each current/new/high Decision once to the Telegram push chat or, with Telegram off,
    to the Discord alert webhook (``delivery.alert_webhook``).

    No destination is deliberately inert. On first activation, all eligible ids
    are recorded without sending so historical unread Decisions cannot produce a backlog blast.
    Later failed sends stay unseen and retry; successful sends are persisted one at a time.
    ``send=False`` (the push is muted) keeps marking new Decisions seen without sending, so
    unmuting later alerts only on Decisions created after that point.
    """
    config = config or TelegramConfig.from_env()
    webhook = delivery.alert_webhook() if config is None else ""
    if config is not None and config.chat_push:
        def deliver(row: dict) -> bool:
            return bool(sender(config.chat_push, format_decision_message(row),
                               bot_token=config.bot_token))
    elif webhook:
        def deliver(row: dict) -> bool:
            return bool(delivery.post_alert(webhook, "decision", format_decision_markdown(row)))
    else:
        return {"seeded": 0, "sent": []}

    state_path = paths.state_dir() / STATE_FILE if state_path is None else Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_name(f".{state_path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Automatic project routes are marked seen as they settle; review_state=None is required so
        # those newly-created high Decisions still receive the one-time operator alert.
        rows = store.list_inbox_results(
            scope="current", review_state=None, limit=limit
        )
        eligible = [
            row
            for row in rows
            if str(row.get("id") or "").strip()
            and row.get("importance") == "high"
        ]
        loaded = _load_ledger(state_path)
        if loaded is None:
            seen_ids = list(
                dict.fromkeys(str(row["id"]).strip() for row in eligible)
            )
            _write_ledger(state_path, seen_ids, [])
            return {"seeded": len(seen_ids), "sent": []}

        seen_ids, attempting_ids = loaded
        seen = set(seen_ids)
        attempting = set(attempting_ids)
        if not send:
            known = seen | attempting
            fresh = list(dict.fromkeys(str(row["id"]).strip() for row in eligible
                                       if str(row["id"]).strip() not in known))
            if fresh:
                _write_ledger(state_path, seen_ids + fresh, attempting_ids)
            return {"seeded": len(fresh), "sent": []}
        newly_sent: list[dict] = []
        for row in eligible:
            result_id = str(row["id"]).strip()
            if result_id in seen or result_id in attempting:
                continue
            # Write-ahead receipt: a crash after the chat accepts the message leaves this id in
            # attempting_ids, so the next run fails closed instead of duplicating the alert.
            attempting_ids.append(result_id)
            attempting.add(result_id)
            _write_ledger(state_path, seen_ids, attempting_ids)
            try:
                delivered = deliver(row)
            except Exception:
                attempting_ids.remove(result_id)
                attempting.remove(result_id)
                _write_ledger(state_path, seen_ids, attempting_ids)
                continue
            if not delivered:
                attempting_ids.remove(result_id)
                attempting.remove(result_id)
                _write_ledger(state_path, seen_ids, attempting_ids)
                continue
            seen_ids.append(result_id)
            seen.add(result_id)
            attempting_ids.remove(result_id)
            attempting.remove(result_id)
            newly_sent.append(_decision_record(row))
            _write_ledger(state_path, seen_ids, attempting_ids)
        return {"seeded": 0, "sent": newly_sent}
