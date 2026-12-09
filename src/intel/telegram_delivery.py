"""Telegram delivery — glanceable push + saves·analysed (+ optional firehose), PARALLEL to Discord.

Send-side only, via the Telegram Bot API over stdlib ``urllib`` (mirrors ``delivery.post_to_discord``).
This is SEPARATE from the Telegram-as-a-SOURCE lane (public-channel scraping, no bot). Uses
HTML parse mode to sidestep MarkdownV2 escaping, and chunks to Telegram's 4096-char message limit.

Inert until ``TELEGRAM_ENABLED=1`` + ``TELEGRAM_BOT_TOKEN`` are set — ``from_env`` returns None.
Run ``PYTHONPATH=src python -m intel.telegram_delivery`` (with ``TELEGRAM_BOT_TOKEN`` set) to print
chat IDs after you've messaged the bot or added it to a channel.
"""
from __future__ import annotations

import html as _html
import http.client
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from .vocabulary import GENERAL_TOPIC, RESERVED_TELEGRAM_TOPICS, VOCABULARY

_API = "https://api.telegram.org/bot{token}/sendMessage"
_METHOD = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 4096


# --- IPv4-only transport --------------------------------------------------------------------------
# IPv6 connects to api.telegram.org can black-hole intermittently on some hosts: each one costs a
# full connect timeout before urllib falls back to
# IPv4, so a button tap could wait ~30 s. Every Bot API request connects over IPv4 only; TLS and
# hostname verification are unchanged.


def _connect_ipv4(address: tuple[str, int], timeout: object = None,
                  source_address: Optional[tuple[str, int]] = None, **_kwargs) -> socket.socket:
    """``socket.create_connection`` restricted to AF_INET addresses."""
    host, port = address
    error: Optional[OSError] = None
    for family, socktype, proto, _name, sockaddr in socket.getaddrinfo(
        host, port, socket.AF_INET, socket.SOCK_STREAM
    ):
        sock = socket.socket(family, socktype, proto)
        try:
            if isinstance(timeout, (int, float)):
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            error = exc
            sock.close()
    raise error or OSError(f"no IPv4 address for {host}")


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_ipv4


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_IPv4HTTPSConnection, req, context=self._context)


_OPENER = urllib.request.build_opener(_IPv4HTTPSHandler(context=ssl.create_default_context()))


def urlopen_ipv4(request, timeout: float):
    """``urllib.request.urlopen`` for the Bot API, over IPv4 only (see above)."""
    return _OPENER.open(request, timeout=timeout)


_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
# A link whose label is a generic noun carries no information — the arrow reads cleaner on a
# phone than a line ending in the word "Source".
_GENERIC_LABELS = frozenset({
    "source", "sources", "src", "link", "links", "post", "posts", "tweet", "thread", "x",
    "article", "report", "recap", "review", "docs", "doc", "blog", "paper", "announcement",
    "press release", "pr", "github", "repo", "site", "here", "url", "evidence", "ref",
})
ARROW = "↗"
# Forum topics of the Telegram group: the reserved `urgent` and `errors` (operational alerts only,
# intel.alerts.alert_error) plus the configured home topics (intel.vocabulary, telegram_topics).
# `general` is the forum's General topic: the chat itself with no thread id, so it stays last.
TOPICS = (
    *RESERVED_TELEGRAM_TOPICS,
    *(t.slug for t in VOCABULARY.telegram_topics if t.slug != GENERAL_TOPIC),
    GENERAL_TOPIC,
)


def topic_env_var(topic: str) -> str:
    """``TELEGRAM_TOPIC_<SLUG>``: the env var holding one topic's forum thread id."""
    return "TELEGRAM_TOPIC_" + topic.upper()


@dataclass
class TelegramConfig:
    bot_token: str
    chat_push: str = ""
    chat_saves: str = ""
    chat_firehose: str = ""
    forum_chat: str = ""
    topic_threads: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Optional["TelegramConfig"]:
        if os.getenv("TELEGRAM_ENABLED", "0") != "1":
            return None
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            return None
        threads: dict[str, int] = {}
        for topic in TOPICS[:-1]:  # general never has a thread id
            raw = os.getenv(topic_env_var(topic), "").strip()
            if raw.isdigit():  # a malformed id is skipped here and refused by send_topic
                threads[topic] = int(raw)
        return cls(
            bot_token=token,
            chat_push=os.getenv("TELEGRAM_CHAT_ID_PUSH", "").strip(),
            chat_saves=os.getenv("TELEGRAM_CHAT_ID_SAVES", "").strip(),
            chat_firehose=os.getenv("TELEGRAM_CHAT_ID_FIREHOSE", "").strip(),
            forum_chat=os.getenv("TELEGRAM_FORUM_CHAT_ID", "").strip(),
            topic_threads=threads,
        )


# --- rendering (markdown subset -> Telegram-safe HTML: only b/i/a/code/pre are allowed) ------------
def _link_html(match: "re.Match[str]") -> str:
    label, url = match.group(1).strip(), match.group(2)
    shown = ARROW if label.strip(" .:;'\"").casefold() in _GENERIC_LABELS else label
    return f'<a href="{_html.escape(url, quote=True)}">{shown}</a>'


def inline_html(text: str) -> str:
    esc = _html.escape(text, quote=False)          # []() and ** survive escaping (only &<> change)
    esc = _LINK.sub(_link_html, esc)
    esc = _BOLD.sub(r"<b>\1</b>", esc)
    return esc


def _line(line: str) -> str:
    s = line.strip()
    if not s:
        return ""
    if s.startswith("### "):
        return f"<b>{inline_html(s[4:])}</b>"
    if s.startswith("## "):
        return f"<b>{inline_html(s[3:])}</b>"
    if s.startswith("# "):
        return f"<b>{inline_html(s[2:])}</b>"
    if s.startswith(("- ", "* ")):
        return f"• {inline_html(s[2:])}"
    return inline_html(s)


def md_to_tg_html(blocks: list[str]) -> str:
    """Render markdown blocks into Telegram HTML (headings/bullets/bold/links → b/•/a)."""
    rendered = []
    for b in blocks:
        lines = [_line(ln) for ln in b.split("\n")]
        joined = "\n".join(l for l in lines if l)
        if joined:
            rendered.append(joined)
    return "\n\n".join(rendered)


def split_text(text: str, limit: int = LIMIT) -> list[str]:
    """Split ``text`` into <=limit pieces on paragraph/line boundaries; hard-slice a giant paragraph."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur = ""
    for para in text.split("\n\n"):
        candidate = f"{cur}\n\n{para}" if cur else para
        if len(candidate) <= limit:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if len(para) <= limit:
            cur = para
        else:  # a single paragraph longer than the limit -> hard-slice it
            start = 0
            while len(para) - start > limit:
                chunks.append(para[start:start + limit])
                start += limit
            cur = para[start:]
    if cur:
        chunks.append(cur)
    return chunks


def _retry_after(exc) -> float:
    try:
        return min(float(exc.headers.get("Retry-After", 1)), 30.0)
    except (TypeError, ValueError, AttributeError):
        return 1.0


def send_message(
    chat_id: str, text: str, *, bot_token: str, parse_mode: str = "HTML",
    timeout: int = 20, max_retries: int = 3, thread_id: int | None = None,
    reply_markup: Optional[dict] = None, reply_to_message_id: int | None = None,
    _urlopen=urlopen_ipv4, _sleep=time.sleep,
) -> list[int]:
    """POST a (chunked) message to a Telegram chat. Retries on 429. Returns the sent message ids,
    one per chunk the Bot API confirmed (``[]`` if ``chat_id`` or ``text`` is empty), so callers
    that only need "sent anything?" test it for truthiness. Raises on non-429 HTTP errors —
    callers wrap the call. ``thread_id`` posts into that forum topic (``message_thread_id``).
    ``reply_markup`` (e.g. an ``inline_keyboard``) is attached to the final chunk only, so buttons
    sit under the whole text; ``reply_to_message_id`` makes the first chunk a reply."""
    if not chat_id or not text.strip():
        return []
    url = _API.format(token=bot_token)
    sent: list[int] = []
    chunks = split_text(text)
    for index, chunk in enumerate(chunks):
        body: dict[str, object] = {
            "chat_id": chat_id, "text": chunk, "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        if thread_id is not None:
            body["message_thread_id"] = thread_id
        if reply_to_message_id is not None and index == 0:
            body["reply_to_message_id"] = reply_to_message_id
            body["allow_sending_without_reply"] = True
        if reply_markup is not None and index == len(chunks) - 1:
            body["reply_markup"] = reply_markup
        payload = json.dumps(body).encode("utf-8")
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            try:
                with _urlopen(req, timeout=timeout) as resp:
                    raw = getattr(resp, "read", lambda: b"")()
                message_id = _sent_message_id(raw)
                if message_id is not None:
                    sent.append(message_id)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < max_retries:
                    _sleep(_retry_after(exc))
                    continue
                raise
    return sent


def _sent_message_id(raw: object) -> Optional[int]:
    """``result.message_id`` of a sendMessage reply; None when the reply does not carry one."""
    try:
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw or ""))
    except (ValueError, UnicodeDecodeError):
        return None
    result = payload.get("result") if isinstance(payload, dict) else None
    message_id = result.get("message_id") if isinstance(result, dict) else None
    return message_id if type(message_id) is int else None


def last_chunk(text: str) -> str:
    """The final piece ``send_message`` sends ``text`` as: the one that carries any keyboard."""
    pieces = split_text(text)
    return pieces[-1] if pieces else ""


def _call(
    method: str, body: dict, *, bot_token: str, timeout: float, _urlopen=urlopen_ipv4,
):
    """POST one Bot API method and return its ``result``. Raises ``HTTPError``/``URLError`` like
    ``send_message`` and ``RuntimeError`` on an ``ok: false`` reply. The request URL embeds the
    token: callers log the exception class/status only, never ``str(exc)`` of a URL error."""
    req = urllib.request.Request(
        _METHOD.format(token=bot_token, method=method),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8") or "{}")
    if not isinstance(payload, dict) or not payload.get("ok"):
        description = payload.get("description", "") if isinstance(payload, dict) else ""
        raise RuntimeError(f"Telegram {method} failed: {str(description)[:200]}")
    return payload.get("result")


def send_topic(topic: str, html: str, *, config: TelegramConfig, **kw) -> list[int]:
    """Post ``html`` into one forum topic of ``config.forum_chat`` (General = no thread id).

    Without a forum group, the reserved ``urgent`` and ``errors`` topics go to the push chat as
    ordinary messages under a one-word header. Raises on an unknown topic, no destination, or a
    forum topic without a configured thread id, so a misconfigured push fails loudly instead of
    landing in the wrong place."""
    if topic not in TOPICS:
        raise ValueError(f"unknown Telegram topic: {topic!r}")
    if not config.forum_chat:
        if topic in RESERVED_TELEGRAM_TOPICS and config.chat_push:
            label = header("error" if topic == "errors" else topic)
            return send_message(config.chat_push, f"{label}\n{html}", bot_token=config.bot_token, **kw)
        raise ValueError("TELEGRAM_FORUM_CHAT_ID is not configured")
    thread_id = None
    if topic != GENERAL_TOPIC:
        thread_id = config.topic_threads.get(topic)
        if thread_id is None or thread_id <= 0:
            raise ValueError(f"{topic_env_var(topic)} must be a positive thread id")
    return send_message(config.forum_chat, html, bot_token=config.bot_token, thread_id=thread_id, **kw)


def render_topic_push(text_md: str) -> str:
    """One topic push as Telegram HTML: the first line is the bold headline, the rest bullets/prose
    with links (generic labels become ↗)."""
    lines = [line for line in text_md.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    headline = lines[0].strip().lstrip("#").strip()
    if headline.startswith("**") and headline.endswith("**") and len(headline) > 4:
        headline = headline[2:-2]
    rest = md_to_tg_html(["\n".join(lines[1:])])
    head = f"<b>{inline_html(headline)}</b>"
    return f"{head}\n{rest}" if rest else head


# --- surfaces ------------------------------------------------------------------------------------
_STORY_HEAD = re.compile(r"^\s*(?:\d+\.\s*)?\*\*(.+?)\*\*", re.MULTILINE)
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def _editorial_sections(md: str) -> dict[str, str]:
    """Split the newsletter into {lowercased section title: body}. {} when it has no sections."""
    sections: dict[str, str] = {}
    title, buf = None, []
    for line in md.splitlines():
        if line.startswith("## "):
            if title is not None:
                sections[title] = "\n".join(buf)
            title, buf = line[3:].strip().lower(), []
        elif title is not None:
            buf.append(line)
    if title is not None:
        sections[title] = "\n".join(buf)
    return sections


def _story_lines(body: str) -> list[str]:
    """One `• <a>headline</a>` HTML line per story: bold headline + that story's first link."""
    lines = []
    chunks = re.split(r"\n(?=\s*(?:\d+\.\s*)?\*\*)", body)
    for chunk in chunks:
        m = _STORY_HEAD.search(chunk)
        if not m:
            continue
        head = _html.escape(_MD_LINK.sub(r"\1", m.group(1)).strip().rstrip(":"), quote=False)
        link = _MD_LINK.search(chunk)
        if link:
            lines.append(f'• <a href="{_html.escape(link.group(2), quote=True)}">{head}</a>')
        else:
            lines.append(f"• {head}")
    return lines


def _editorial_push_parts(blocks: list[str]) -> list[str]:
    """Glanceable parts from the newsletter's sections; [] when none of them has content."""
    md = "\n\n".join(blocks)
    sections = _editorial_sections(md)
    parts: list[str] = []
    for title, label in (("new in the past 24 hours", "🆕 <b>New</b>"),
                         ("still relevant", "🔁 <b>Still relevant</b>")):
        body = sections.get(title)
        if not body:
            continue
        stories = _story_lines(body)
        if stories:
            parts.append(label + "\n" + "\n".join(stories))
    actions = sections.get("worth acting on today", "")
    bullets = [ln.strip().lstrip("-•* ").strip() for ln in actions.splitlines()
               if ln.strip().startswith(("-", "•", "*"))]
    if bullets:
        parts.append("⚡ <b>Do today</b>\n" + "\n".join(f"• {inline_html(b)}" for b in bullets))
    return parts



def header(title: str, stamp: str = "") -> str:
    """One consistent push header: bold caps label, plain date. No decorative emoji."""
    label = f"<b>{_html.escape(title.upper(), quote=False)}</b>"
    return f"{label}  {_html.escape(stamp, quote=False)}" if stamp else label


# --- card lists: one heading line + one short line per item --------------------------------------
LEVEL_MARKS = {"high": "🔴", "medium": "🟡", "low": "⚪"}
LINE_LIMIT = 140


def short_line(text: object, limit: int = LINE_LIMIT) -> str:
    """Whitespace-collapsed ``text``; longer than ``limit`` → cut at a word boundary with …"""
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    cut = compact[: limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:—-") + "…"


def item_heading(number: int, title: str, *, url: str = "", importance: str = "",
                 project: str = "") -> str:
    """``N. <b><a href=url>Title</a></b> 🔴 · project`` (plain bold without a URL); the button
    poller finds an item's line by its ``N. `` prefix to mark it."""
    name = _html.escape(short_line(title, 150) or "Untitled card", quote=False)
    if url:
        name = f'<a href="{_html.escape(url, quote=True)}">{name}</a>'
    line = f"{number}. <b>{name}</b>"
    if importance in LEVEL_MARKS:
        line += f" {LEVEL_MARKS[importance]}"
    if project:
        line += f" · {_html.escape(project, quote=False)}"
    return line



def send_push(blocks: list[str], *, config: TelegramConfig, **kw) -> list[int]:
    """Glanceable newsletter push: per-section headlines (linked) + do-today actions. Depth lives
    in the email; a newsletter without any of those sections sends nothing."""
    if not config.chat_push:
        return []
    parts = _editorial_push_parts(blocks)
    if not parts:
        return []
    text = "\n\n".join([header("newsletter"), *parts])
    return send_message(config.chat_push, text, bot_token=config.bot_token, **kw)


def send_saves(entries, *, config: TelegramConfig, **kw) -> list[int]:
    """saves·analysed: one message per deliberate save with its brief. entries=[(item, brief)]."""
    if not config.chat_saves or not entries:
        return []
    sent: list[int] = []
    for item, brief in entries:
        title = (getattr(item, "title", "") or "(untitled)")
        url = getattr(item, "url", "") or ""
        header_text = f"🔖 <b>{_html.escape(title)}</b>"
        if url:
            header_text += f' <a href="{_html.escape(url, quote=True)}">{ARROW}</a>'
        text = header_text + "\n\n" + md_to_tg_html((brief or "").split("\n\n"))
        sent += send_message(config.chat_saves, text, bot_token=config.bot_token, **kw)
    return sent


def send_firehose(lines: list[str], *, config: TelegramConfig, **kw) -> list[int]:
    """Optional raw firehose: compact one-liners. No-op unless a firehose chat is configured."""
    if not config.chat_firehose or not lines:
        return []
    text = "🌊 <b>Firehose</b>\n" + "\n".join(inline_html(l) for l in lines)
    return send_message(config.chat_firehose, text, bot_token=config.bot_token, **kw)


def _print_chat_ids() -> None:  # pragma: no cover - operator utility
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("set TELEGRAM_BOT_TOKEN first (export it, then re-run)")
        return
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    with urlopen_ipv4(url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    seen = set()
    for upd in data.get("result", []):
        message = upd.get("message") or upd.get("channel_post") or upd.get("my_chat_member") or {}
        chat = message.get("chat", {})
        cid = chat.get("id")
        # A message posted inside a forum topic carries that topic's thread id.
        thread = message.get("message_thread_id") if message.get("is_topic_message") else None
        if cid and (cid, thread) not in seen:
            seen.add((cid, thread))
            where = f"  topic {thread}" if thread else ""
            print(f"{chat.get('type')}: {cid}{where}  {chat.get('title') or chat.get('username') or ''}")
    if not seen:
        print("no chats found — message the bot (or add it to a channel) first, then re-run")


if __name__ == "__main__":  # pragma: no cover
    _print_chat_ids()
