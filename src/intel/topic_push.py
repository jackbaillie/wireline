"""Topic pushes from batch triage: validation, prior-push context and at-most-once delivery.

With ``TRIAGE_GENERAL_PUSHES=1``, batch triage (`triage`) stages its topic pushes in the
`topic_pushes` table and delivers them here, into the user's Telegram forum topics. There is no
daily digest on these topics: only pushes that clear THE BAR are sent.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

from . import telegram_delivery
from .store import ItemStore
from .vocabulary import GENERAL_TOPIC, VOCABULARY

ENABLED_KNOB = "TOPIC_PUSH_ENABLED"
# 0 (default) = batch triage only records its topic pushes on the run (shadow);
# 1 = it stages and sends them.
TRIAGE_GENERAL_KNOB = "TRIAGE_GENERAL_PUSHES"
MAX_PUSHES = 5          # per triage call; the bar makes zero or one the normal day
PUSH_CHAR_LIMIT = 1200  # the prompt targets 900; necessary security context may use the full cap
RECENT_DAYS = 7
# The configured home topics (intel.vocabulary, telegram_topics): an urgent push's classification.
HOME_TOPICS = tuple(topic.slug for topic in VOCABULARY.telegram_topics)
# Homes that receive a mirror of an urgent story; the others keep it in Urgent only.
MIRROR_TOPICS = tuple(topic.slug for topic in VOCABULARY.telegram_topics if topic.mirror_urgent)
# Topics triage's daily pushes may use.
PUSH_TOPICS = tuple(topic.slug for topic in VOCABULARY.telegram_topics if topic.pushes)
DEFAULT_HOME = GENERAL_TOPIC

# The attention bar for every push. The user's own threshold lives in ABOUT ME ("What deserves
# an interruption"); this block only states the shared rules.
BAR = """THE BAR
- A push interrupts the reader on their phone. Push only what clears the bar. Zero pushes is a
  normal day; most days have none or one.
- Worth a push: something time-sensitive the reader would act on within days: a platform, API,
  fee or rule change on something they use; an incident or vulnerability affecting what they
  run; a new tool they could adopt now, with a concrete result.
- Not a push: retrospectives and year-in-review tallies, counts of past findings or CVEs, vendor
  case studies, benchmark or leaderboard results, launches with nothing for the reader to do,
  and anything whose value is as a reference for later. Methods relevant to their projects
  already reach them through a separate review; pushing them too duplicates it.
- urgent is only for what ABOUT ME names as deserving an interruption, at the scale of a major
  breach, a supply-chain compromise, or a breaking change or outage in something the reader runs
  (reader_projects shows what they run). Never manufacture urgency. An urgent story is pushed
  once, as an urgent push; the system mirrors it into its home topic when that topic takes
  mirrors. Never push it again under another topic.
- recent_pushes lists what was already pushed in the past week. Never push the same story again
  unless the evidence carries a material development; then the headline says what changed.

PUSH TEXT (text_md)
- Line 1: a plain headline under 12 words saying what happened, leading with a name, number or
  date. No markup on it.
- Then one to four bullets ("- "), one fact per bullet, each under 30 words. Explain an unfamiliar
  subject before its result. Mark unverified claims "(unverified)" or "(claimed)".
- One or two links from the evidence as [Name](url).
- Aim for at most 900 characters. Necessary security qualifiers and the first check take priority
  over line, bullet and word targets; keep the hard 1200-character delivery cap.
  No headings, tables, emoji or first person.
"""


def enabled() -> bool:
    """Read at call time, after the entrypoint has loaded `.env`."""
    return os.getenv(ENABLED_KNOB, "0") == "1"


def triage_general_live() -> bool:
    """Whether batch triage sends its General/Content pushes."""
    return os.getenv(TRIAGE_GENERAL_KNOB, "0").strip() == "1"


def validate_pushes(raw: Any, *, topics: Iterable[str], known_ids: set[str],
                    ids_key: str) -> list[dict[str, Any]]:
    """Strictly validate a triage call's ``pushes``; raises ValueError on any violation."""
    allowed = tuple(topics)
    if not isinstance(raw, list):
        raise ValueError("pushes must be an array")
    if len(raw) > MAX_PUSHES:
        raise ValueError(f"pushes holds {len(raw)} items; at most {MAX_PUSHES} per call")
    pushes = []
    for push in raw:
        if not isinstance(push, dict) or set(push) != {"topic", "text_md", ids_key}:
            raise ValueError(f"each push has exactly topic, text_md and {ids_key}")
        if push["topic"] not in allowed:
            raise ValueError(f"push topic {push['topic']!r} is not one of {', '.join(allowed)}")
        text = push["text_md"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("push text_md must be a non-empty string")
        text = text.strip()
        if len(text) > PUSH_CHAR_LIMIT:
            raise ValueError(f"push text_md is {len(text)} characters; the cap is {PUSH_CHAR_LIMIT}")
        ids = push[ids_key]
        if (not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids)
                or len(ids) != len(set(ids)) or set(ids) - known_ids):
            raise ValueError(f"push {ids_key} must be a non-empty array of distinct supplied ids")
        pushes.append({"topic": push["topic"], "text_md": text, ids_key: ids})
    return pushes


def recent_pushes(store: ItemStore, target_date: date) -> list[dict[str, str]]:
    """Sent topic pushes and at-most-once batch-urgent attempts from the past week.

    Batch claims/failed attempts may already have reached Telegram, so every claimed batch
    urgent is repetition context. The urgent table may not exist on an older read-only DB.
    An urgent push and its home-topic mirror are one row, listed once as urgent.
    """
    start = (target_date - timedelta(days=RECENT_DAYS)).isoformat()
    end = target_date.isoformat()
    pushes = [{"date": row["push_date"], "topic": row["topic"], "text": row["text_md"]}
              for row in store.list_topic_pushes(start, end) if row["state"] == "sent"]
    if store._conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='triage_urgent_pushes'"
    ).fetchone():
        pushes.extend(
            {"date": row["created_at"][:10], "topic": "urgent", "text": row["text"]}
            for row in store.recent_triage_urgents(since=start)
            if row["created_at"][:10] <= end
        )
    return sorted(pushes, key=lambda row: row["date"])


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _send(topic: str, text_md: str, config: telegram_delivery.TelegramConfig) -> tuple[bool, str]:
    try:
        sent = bool(telegram_delivery.send_topic(
            topic, telegram_delivery.render_topic_push(text_md), config=config))
        return sent, "" if sent else "Telegram returned no send"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:240]}"


def deliver(store: ItemStore, day: str, source: str, *,
            no_deliver: bool) -> tuple[dict[str, Any], list[str]]:
    """Send this date's pending pushes of one source, each at most once.

    Held (left pending) under ``--no-deliver``, with the knob off, for any date but today (UTC),
    so turning the knob on later never flushes an older day's held pushes, or without a Telegram
    forum group: topic pushes go only to forum topics, and their absence is not an error.
    """
    rows = store.list_topic_pushes(day, day, source=source)
    pending = [row for row in rows if row["state"] == "pending"]
    result: dict[str, Any] = {"enabled": enabled(), "staged": len(rows), "sent": 0, "failed": 0,
                              "held": [], "held_reason": ""}
    errors: list[str] = []
    reason = ("--no-deliver" if no_deliver else f"{ENABLED_KNOB}!=1" if not result["enabled"]
              else "not today's date" if day != _today().isoformat() else "")
    if not pending:
        return result, errors
    config = None if reason else telegram_delivery.TelegramConfig.from_env()
    if not reason and config is None:
        reason = "Telegram is off or has no bot token"
    elif not reason and not config.forum_chat:
        reason = "no Telegram forum group (TELEGRAM_FORUM_CHAT_ID)"
    if reason or config is None:
        result["held_reason"] = reason
        result["held"] = [{"ordinal": row["ordinal"], "topic": row["topic"],
                           "text_md": row["text_md"]} for row in pending]
        return result, errors
    for row in pending:
        ordinal = row["ordinal"]
        if not store.claim_topic_push(day, source, ordinal):
            continue
        sent, error = _send(row["topic"], row["text_md"], config)
        store.finish_topic_push(day, source, ordinal, sent=sent, error=error)
        if sent:
            result["sent"] += 1
        else:
            result["failed"] += 1
            errors.append(f"{row['topic']} push {source}/{ordinal} failed: {error}")
    return result, errors
