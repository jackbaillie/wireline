"""Structured filings: the knowledge record the brief engine attaches to a deliberate save. It is
stored on the item itself (the Library shelves read it); a flagged filing also raises one
at-most-once Telegram alert."""

from __future__ import annotations

import fcntl
import hashlib
import html
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import paths
from .telegram_delivery import TelegramConfig, send_message
from .vocabulary import VOCABULARY

_STATE_FILE = "filing_alerts.json"  # in the state directory

# Categories a NEW filing may choose, each mapped to its Library shelf (intel.vocabulary).
FILING_CATEGORIES: tuple[str, ...] = tuple(c.name for c in VOCABULARY.filing_categories)
_CATEGORY_SHELF = {c.name: c.shelf for c in VOCABULARY.filing_categories}
FILING_TYPES: tuple[str, ...] = (
    "Strategy",
    "Opportunity",
    "Product / venue",
    "Tool",
    "Insight",
    "Signal",
    "Reference",
)
FILING_CONFIDENCE: tuple[str, ...] = ("Observed", "Claimed", "Speculative")


@dataclass(frozen=True)
class Filing:
    name: str
    category: str
    type: str
    what_it_is: str
    why_it_matters: str
    how_to_capitalise: str
    investigation_notes: str
    confidence: str
    flag: bool
    flag_reason: str


@dataclass
class FilingOutcome:
    ok: bool
    notification_error: str = ""
    telegram_sent: bool = False
    error: str = ""


def _enum(value: str, options: tuple[str, ...], key: str) -> str:
    canonical = {option.casefold(): option for option in options}
    try:
        return canonical[value.casefold()]
    except KeyError as exc:
        raise ValueError(f"filing.{key} must be one of: {', '.join(options)}") from exc


def filing_destination(category: str) -> str:
    """The Library shelf slug of a filing category."""
    return _CATEGORY_SHELF[_enum(str(category).strip(), FILING_CATEGORIES, "category")]


def _required_string(obj: dict, key: str) -> str:
    if key not in obj or not isinstance(obj[key], str):
        raise ValueError(f"filing.{key} is required and must be a string")
    value = obj[key].strip()
    if not value and key in {"name", "what_it_is", "how_to_capitalise"}:
        raise ValueError(f"filing.{key} must not be empty")
    return value


def parse_filing(obj: object) -> Filing:
    """Validate and canonicalise one filing object returned in the brief's JSON.

    Unknown keys are ignored, so turns staged before a field was retired still replay.
    """
    if not isinstance(obj, dict):
        raise ValueError("filing must be an object")
    strings = {
        key: _required_string(obj, key)
        for key in (
            "name", "category", "type", "what_it_is", "why_it_matters",
            "how_to_capitalise", "investigation_notes", "confidence", "flag_reason",
        )
    }
    if "flag" not in obj or type(obj["flag"]) is not bool:
        raise ValueError("filing.flag is required and must be a boolean")
    return Filing(
        name=strings["name"],
        category=_enum(strings["category"], FILING_CATEGORIES, "category"),
        type=_enum(strings["type"], FILING_TYPES, "type"),
        what_it_is=strings["what_it_is"],
        why_it_matters=strings["why_it_matters"],
        how_to_capitalise=strings["how_to_capitalise"],
        investigation_notes=strings["investigation_notes"],
        confidence=_enum(strings["confidence"], FILING_CONFIDENCE, "confidence"),
        flag=obj["flag"],
        flag_reason=strings["flag_reason"],
    )


def _failure_detail(exc: object) -> str:
    text = str(exc).replace("\n", " ").strip()
    return text[:300] or exc.__class__.__name__


def _now(now: object) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    if isinstance(now, str):
        parsed = datetime.fromisoformat(now.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    raise ValueError("now must be a datetime, ISO timestamp, or None")


def _state_path() -> Path:
    raw = os.getenv("FILING_ALERTS_STATE", "").strip()
    return paths.checkout_path(raw) if raw else paths.state_dir() / _STATE_FILE


def _load_ledger(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_ledger(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _telegram_message(filing: Filing, item_url: str) -> str:
    def esc(value: object) -> str:
        return html.escape(str(value), quote=False)

    return (
        f"<b>Flagged save</b>: {esc(filing.name)}\n"
        f"{esc(filing.category)} · {esc(filing.confidence)}\n"
        f"{esc(filing.flag_reason)}\n{esc(item_url)}"
    )


def _receipt_notification_error(receipt: dict) -> str:
    if receipt.get("telegram_sent"):
        return ""
    error = str(receipt.get("notification_error") or "").strip()
    if error:
        return error
    if receipt.get("telegram_attempted"):
        return "Telegram notification was attempted but no successful send was recorded"
    return ""


def _file(item, filing: Filing, *, persist, log, now, notify: bool) -> FilingOutcome:
    try:
        stamp = _now(now)
        validated = parse_filing(asdict(filing))
        destination = filing_destination(validated.category)
    except (TypeError, ValueError) as exc:
        return FilingOutcome(ok=False, error=f"invalid filing: {_failure_detail(exc)}")

    filed = asdict(validated)
    filed["filed_at"] = stamp.isoformat(timespec="seconds")
    filed["destination"] = destination

    def persist_local(notification_error: str = "") -> None:
        item.enrichment["filing"] = {**filed, "notification_error": notification_error}
        persist(item)

    if not validated.flag:
        persist_local()
        return FilingOutcome(ok=True)

    filing_digest = hashlib.sha256(
        json.dumps(
            {"filing": asdict(validated), "source_url": str(item.url)},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    state_path = _state_path()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_name(f".{state_path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ledger = _load_ledger(state_path)
        item_id = str(item.id)
        prior = ledger.get(item_id)
        if isinstance(prior, dict) and prior.get("telegram_attempted"):
            # At most once per save: a prior unsent attempt stays loud instead of being retried.
            carried = _receipt_notification_error(prior)
            persist_local(carried)
            return FilingOutcome(ok=True, notification_error=carried)
        if not notify:
            persist_local()
            return FilingOutcome(ok=True)

        telegram_enabled = os.getenv("TELEGRAM_ENABLED", "0") == "1"
        config = TelegramConfig.from_env()
        telegram_sent = False
        notification_error = ""
        if telegram_enabled and config is None:
            notification_error = "Telegram notification requested but TELEGRAM_BOT_TOKEN is not configured"
        elif telegram_enabled and config is not None and not config.chat_push:
            notification_error = "Telegram notification requested but TELEGRAM_CHAT_ID_PUSH is not configured"
        elif config is not None and config.chat_push:
            # Persist the attempt before crossing the network boundary: a crash after Telegram
            # accepts the message must never duplicate the operator alert on the next run.
            receipt = {
                "filing_sha256": filing_digest,
                "destination": destination,
                "at": stamp.isoformat(timespec="seconds"),
                "telegram_attempted": True,
                "telegram_sent": False,
                "notification_error": "",
            }
            ledger[item_id] = receipt
            _write_ledger(state_path, ledger)
            try:
                telegram_sent = bool(send_message(
                    config.chat_push,
                    _telegram_message(validated, str(item.url)),
                    bot_token=config.bot_token,
                ))
                if not telegram_sent:
                    notification_error = "Telegram notification was attempted but no message was sent"
            except Exception as exc:  # noqa: BLE001 — the filing itself remains stored
                notification_error = "Telegram notification failed: " + _failure_detail(exc)
            receipt["telegram_sent"] = telegram_sent
            receipt["notification_error"] = notification_error
            _write_ledger(state_path, ledger)
        persist_local(notification_error)
        if notification_error:
            log(f"filing alert failed for {item_id}: {notification_error}")
        return FilingOutcome(ok=True, telegram_sent=telegram_sent, notification_error=notification_error)


def file_save(store, item, filing: Filing, *, log=print, now=None, notify: bool = True) -> FilingOutcome:
    """Persist a deliberate-save filing on its existing normal item record."""
    return _file(item, filing, persist=store.upsert_item,
                 log=log, now=now, notify=notify)
