"""Personalized digest delivery to Discord.

Our own digest: items ranked + filtered by
`relevance_to_me` (the personalized score), compactly formatted, posted to a Discord webhook.

Pure builder (``build_digest``) is unit-tested without network; ``post_to_discord`` /
``deliver_digest`` do the HTTP via stdlib urllib (no extra deps).

Discord webhook accepts JSON ``{"content": "<=2000 chars>"}`` and returns 204. Long digests
are split into multiple messages at item boundaries.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Iterable, Optional

from .schema import IntelItem
from .telegram_delivery import split_text

_DISCORD_LIMIT = 2000
_SAFE_LIMIT = 1900  # leave headroom under the hard 2000-char cap


def _rel_me(item: IntelItem) -> Optional[float]:
    """The personalized score, or None if not yet scored (used by the curated digest)."""
    v = item.scores.get("relevance_to_me")
    return float(v) if v is not None else None


def _rel_any(item: IntelItem) -> float:
    """The personalized score, or 0 when the item is not scored yet (used by raw feeds)."""
    return float(item.scores.get("relevance_to_me", 0.0))


def _format_item(item: IntelItem, *, compact: bool = False) -> str:
    rel = _rel_any(item)
    title = item.title.replace("\n", " ").strip() or "(untitled)"
    head = f"**{rel:.1f}** [{title}]({item.url}) · `{item.source_kind}`"
    if compact:  # raw feeds: scannable one-liners, no reason
        return head
    marker = "🔴 " if rel >= 8.5 else ""
    head = f"**{rel:.1f}** {marker}[{title}]({item.url}) · `{item.source_kind}`"
    reason = (item.provenance.get("relevance_reason") or item.summary or "").strip()
    if len(reason) > 180:
        reason = reason[:180] + "…"
    return f"{head}\n{reason}" if reason else head


# Deliberate saves — the operator hand-picked these (X bookmarks, YouTube playlist saves), so the
# relevance filter must never hide them: they appear in every feed (their lane, #raw, daily-digest)
# regardless of score, like a bookmark. Subscriptions/feeds (x_following) are NOT here — those are
# still score-gated in the curated digest.
ALWAYS_SHOW_KINDS = frozenset({"x_bookmark", "youtube_save"})


def select_for_digest(
    items: Iterable[IntelItem], *, threshold: float, max_items: int, personalized: bool
) -> list[IntelItem]:
    """Rank + filter items for one feed.

    ``personalized``: curated digest — require a personalized ``relevance_to_me`` >= threshold.
    Otherwise (raw/per-lane feeds): rank by best-available score, threshold < 0 means "no filter".
    Items whose ``source_kind`` is in ``ALWAYS_SHOW_KINDS`` bypass the threshold in either mode.
    """
    if personalized:
        keep = [
            it for it in items
            if it.source_kind in ALWAYS_SHOW_KINDS
            or (_rel_me(it) is not None and _rel_me(it) >= threshold)
        ]
        keep.sort(key=lambda it: _rel_me(it) if _rel_me(it) is not None else -1.0, reverse=True)
        return keep[:max_items]
    keep = [it for it in items if it.source_kind in ALWAYS_SHOW_KINDS or _rel_any(it) >= threshold]
    keep.sort(key=_rel_any, reverse=True)
    return keep[:max_items]


def build_digest(
    items: Iterable[IntelItem],
    *,
    title: str,
    threshold: float = 6.0,
    max_items: int = 30,
    label: str = "🛰 Daily Digest",
    compact: bool = False,
    personalized: bool = True,
) -> list[str]:
    """Rank + filter items, format, chunk to <=2000 chars per Discord message.

    ``label`` sets the header; ``compact`` = scannable one-liners (raw feeds); ``personalized`` =
    curated digest keyed on relevance_to_me (else raw, best-available score, threshold<0 = no filter).
    Returns a list of message strings (empty if nothing qualifies).
    """
    ranked = select_for_digest(
        items, threshold=threshold, max_items=max_items, personalized=personalized
    )
    if not ranked:
        return []

    bar = f" (≥{threshold:g})" if threshold > 0 else ""
    header = f"**{label} — {title}**  ·  {len(ranked)} items{bar}"
    blocks = [_format_item(it, compact=compact) for it in ranked]

    chunks: list[str] = []
    current = header
    for block in blocks:
        candidate = f"{current}\n\n{block}"
        if len(candidate) > _SAFE_LIMIT:
            chunks.append(current)
            current = block  # start a fresh message with this item
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


# --- rich embeds (per-lane channels + curated digest) ----------------------------------------
# One Discord embed per item: title links to the source, the actual content is the description (so
# you can read what it says without clicking), color + footer carry the score. Bare URLs inside an
# embed don't auto-unfurl (only bare URLs in message `content` do), so this also kills the jumbled
# preview-card problem. Discord caps: <=10 embeds/message AND <=6000 chars summed across a message.
_EMBED_TITLE_LIMIT = 240
_EMBED_DESC_LIMIT = 320      # ~a whole tweet; keeps each message well under the 6000-char ceiling
_MSG_EMBED_CAP = 10
_MSG_CHAR_BUDGET = 5800


def _color_for(rel: float) -> int:
    if rel >= 8.5:
        return 0xE03131  # red — hot
    if rel >= 6.0:
        return 0xF08C00  # orange — relevant
    return 0x868E96      # grey — low


def _embed_chars(e: dict) -> int:
    return (len(e.get("title", "")) + len(e.get("description", ""))
            + len(e.get("footer", {}).get("text", "")) + len(e.get("author", {}).get("name", "")))


def _build_embed(item: IntelItem, *, personalized: bool) -> dict:
    """One item -> one Discord embed (title->link, content as description, score in color/footer)."""
    rel = _rel_any(item)
    title = (item.title or "").replace("\n", " ").strip()[:_EMBED_TITLE_LIMIT] or "(untitled)"
    body = (item.text or item.summary or "").replace("\r", "").strip()
    reason = (item.provenance.get("relevance_reason") or "").strip()
    parts: list[str] = []
    if body:
        parts.append(body[:_EMBED_DESC_LIMIT] + ("…" if len(body) > _EMBED_DESC_LIMIT else ""))
    if personalized and reason and reason[:40].lower() not in body[:_EMBED_DESC_LIMIT].lower():
        parts.append(f"_why: {reason[:160]}_")
    embed: dict = {
        "title": title,
        "url": item.url,
        "color": _color_for(rel),
        "footer": {"text": f"⭐ {rel:.1f} · {item.source_kind}"},
    }
    desc = "\n\n".join(parts).strip()
    if desc:
        embed["description"] = desc[:_EMBED_DESC_LIMIT + 180]
    if item.author:
        embed["author"] = {"name": str(item.author).replace("\n", " ").strip()[:240]}
    return embed


def build_embed_messages(
    items: Iterable[IntelItem],
    *,
    title: str,
    threshold: float = 6.0,
    max_items: int = 30,
    label: str = "🛰 Daily Digest",
    personalized: bool = True,
) -> list[dict]:
    """Rank + filter (same as build_digest), then render rich embeds chunked to Discord's per-message
    limits. Returns a list of webhook payloads ``{"content": <header on msg 0>, "embeds": [...]}``."""
    ranked = select_for_digest(items, threshold=threshold, max_items=max_items, personalized=personalized)
    if not ranked:
        return []
    bar = f" (≥{threshold:g})" if threshold > 0 else ""
    header = f"**{label} — {title}**  ·  {len(ranked)} items{bar}"

    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0
    for it in ranked:
        e = _build_embed(it, personalized=personalized)
        ec = _embed_chars(e)
        if cur and (len(cur) >= _MSG_EMBED_CAP or cur_chars + ec > _MSG_CHAR_BUDGET):
            batches.append(cur)
            cur, cur_chars = [], 0
        cur.append(e)
        cur_chars += ec
    if cur:
        batches.append(cur)
    return [{"content": header if i == 0 else "", "embeds": embs} for i, embs in enumerate(batches)]


# --- scrollable embed-documents (#daily-digest, #raw, #briefs) --------------------------------
# Instead of one card per item (which reads as 20 separate messages), render a whole channel as a
# single scrollable embed-document: a markdown list of `title · score · brief`. Far more readable.
_DIGEST_COLOR = 0x4C6EF5
_BRIEF_DOC_COLOR = 0x4C6EF5
_DOC_CHUNK = 3900            # per-embed description headroom under Discord's 4096 cap
_DOC_BRIEF_LIMIT = 500       # per-item brief cap so one verbose item can't eat the document


def _doc_line(item: IntelItem, brief: str = "") -> str:
    """One markdown line for an embed-document: `title · score · source`, then a (truncated) brief."""
    rel = _rel_any(item)
    title = (item.title or "(untitled)").replace("\n", " ").strip()[:200]
    b = (brief or "").replace("\r", " ").strip()
    if len(b) > _DOC_BRIEF_LIMIT:
        b = b[:_DOC_BRIEF_LIMIT].rsplit(" ", 1)[0] + "…"
    marker = "🔴 " if rel >= 8.5 else ""
    head = f"{marker}**[{title}]({item.url})** · ⭐{rel:.0f} · `{item.source_kind}`"
    return f"{head}\n{b}" if b else head


def build_embed_document(lines: list[str], *, header: str = "", color: int = _DIGEST_COLOR) -> list[dict]:
    """Pack pre-rendered markdown ``lines`` into a scrollable embed-document. Returns webhook payloads:
    1+ messages, each <=10 embeds and <=6000 chars, each embed description <=4096. The first embed
    carries ``header`` as its title. Empty ``lines`` -> no messages."""
    if not lines:
        return []
    chunks: list[str] = []
    cur = ""
    for ln in lines:
        cand = f"{cur}\n\n{ln}" if cur else ln
        if len(cand) > _DOC_CHUNK and cur:
            chunks.append(cur)
            cur = ln
        else:
            cur = cand
    if cur:
        chunks.append(cur)

    embeds: list[dict] = []
    for i, ch in enumerate(chunks):
        e: dict = {"description": ch[:4096], "color": color}   # 4096 = Discord embed desc cap
        if i == 0 and header:
            e["title"] = header[:240]
        embeds.append(e)

    messages: list[dict] = []
    cur_e, cur_c = [], 0
    for e in embeds:
        ec = len(e.get("title", "")) + len(e.get("description", ""))
        if cur_e and (len(cur_e) >= _MSG_EMBED_CAP or cur_c + ec > _MSG_CHAR_BUDGET):
            messages.append({"content": "", "embeds": cur_e})
            cur_e, cur_c = [], 0
        cur_e.append(e)
        cur_c += ec
    if cur_e:
        messages.append({"content": "", "embeds": cur_e})
    return messages


def build_digest_document(
    items: Iterable[IntelItem],
    *,
    title: str,
    threshold: float = 6.0,
    max_items: int = 30,
    label: str = "🛰 Daily Digest",
    personalized: bool = True,
) -> list[dict]:
    """Render the curated digest (or #raw) as ONE scrollable document, not a card per item."""
    ranked = select_for_digest(items, threshold=threshold, max_items=max_items, personalized=personalized)
    if not ranked:
        return []
    bar = f" (≥{threshold:g})" if threshold > 0 else ""
    header = f"{label} — {title} · {len(ranked)} items{bar}"
    lines = [_doc_line(it, it.provenance.get("relevance_reason") or it.summary or "") for it in ranked]
    return build_embed_document(lines, header=header, color=_DIGEST_COLOR)


def build_brief_document(entries, *, label: str = "📌 Briefs", title: str = "") -> list[dict]:
    """Render deep source briefs as one scrollable document.

    ``entries`` is a list of ``(IntelItem, brief_text)`` — one document instead of a message per brief.
    """
    entries = list(entries)
    if not entries:
        return []
    head = f"{label}{(' — ' + title) if title else ''} · {len(entries)} briefs"
    lines = [_doc_line(it, brief) for it, brief in entries]
    return build_embed_document(lines, header=head, color=_BRIEF_DOC_COLOR)


def _retry_after_seconds(exc: urllib.error.HTTPError, default: float = 2.0) -> float:
    """Seconds to wait after a 429, from Discord's ``Retry-After`` header (seconds). Capped so a
    bad value can't wedge a run; the body's ``retry_after`` is skipped (ambiguous ms/s across versions)."""
    hdr = exc.headers.get("Retry-After") if exc.headers else None
    try:
        if hdr is not None:
            return min(float(hdr) + 0.25, 10.0)
    except (TypeError, ValueError):
        pass
    return default


def post_to_discord(webhook_url: str, content: str = "", *, embeds: Optional[list] = None,
                    timeout: int = 20, max_retries: int = 3) -> int:
    """POST one message (``content`` text and/or rich ``embeds``) to a Discord webhook. Returns HTTP
    status (204 on success). Raises ``ValueError`` without sending if there is no non-blank
    content and no embeds.

    Honors Discord rate limits (30 msg/min per webhook): on a 429 it waits the server-provided
    ``Retry-After`` and retries (up to ``max_retries``), so a burst self-heals instead of dropping a
    message mid-channel (which would otherwise leave it unmarked and re-posted next run).
    """
    payload: dict = {}
    if content.strip():
        payload["content"] = content
    if embeds:
        payload["embeds"] = embeds
    if not payload:
        raise ValueError("Discord webhook requires non-blank content or embeds")
    # Text comes from untrusted items: an "@everyone" in a title must never ping anyone.
    payload["allowed_mentions"] = {"parse": []}
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        # Discord (Cloudflare) 403s the default "Python-urllib" UA; send a real one.
        "User-Agent": "wireline/0.1 (+https://github.com)",
    }
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(webhook_url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries:
                time.sleep(_retry_after_seconds(exc))
                continue
            raise


def alert_webhook() -> str:
    """The Discord webhook that takes urgent, decision and error alerts when Telegram is off: the
    daily digest's ``DIGEST_WEBHOOK_URL``, so a Discord-only setup needs one URL. '' when unset."""
    return os.getenv("DIGEST_WEBHOOK_URL", "").strip()


def post_alert(webhook_url: str, kind: str, markdown: str) -> int:
    """Post one alert as plain Discord markdown under a bold ``kind`` line (URGENT, DECISION,
    ERROR), split under the 2,000-character cap. Returns the messages sent; raises on a failed
    post, so the caller leaves the alert unsent."""
    chunks = split_text(f"**{kind.upper()}**\n{markdown.strip()}", _SAFE_LIMIT)
    for chunk in chunks:
        post_to_discord(webhook_url, chunk)
    return len(chunks)


def deliver_digest(
    items: Iterable[IntelItem],
    webhook_url: str,
    *,
    title: str,
    threshold: float = 6.0,
    max_items: int = 30,
    label: str = "🛰 Daily Digest",
    compact: bool = False,
    personalized: bool = True,
    document: bool = False,
) -> int:
    """Build + post the digest. Returns number of messages sent (0 if nothing qualified).

    ``compact=True`` posts scannable text one-liners (#raw firehose); ``document=True`` posts the whole
    digest as one scrollable embed-document (the curated #daily-digest); otherwise rich embeds, one card
    per item (per-lane channels).
    """
    if compact:
        chunks = build_digest(
            items, title=title, threshold=threshold, max_items=max_items,
            label=label, compact=True, personalized=personalized,
        )
        for i, chunk in enumerate(chunks):
            post_to_discord(webhook_url, chunk)
            if i < len(chunks) - 1:
                time.sleep(0.6)  # stay under Discord webhook rate limits
        return len(chunks)

    builder = build_digest_document if document else build_embed_messages
    messages = builder(
        items, title=title, threshold=threshold, max_items=max_items,
        label=label, personalized=personalized,
    )
    for i, msg in enumerate(messages):
        post_to_discord(webhook_url, msg["content"], embeds=msg["embeds"])
        if i < len(messages) - 1:
            time.sleep(0.6)
    return len(messages)
