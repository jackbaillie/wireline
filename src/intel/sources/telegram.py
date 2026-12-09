"""Telegram public channels lane (the t.me/s/<channel> web preview, no bot, no login).

Parsed with the standard library's ``html.parser``. A message's ``url`` is its t.me permalink; its
``canonical_url`` is the first external link in the text (the article the post is about), so a
post and the feed item for the same article share a dedupe key.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any, Iterable, Optional

from ..schema import IntelItem
from .common import LaneAdapter, Unit, make_item, parse_date

PREVIEW = "https://t.me/s/{channel}"
_TITLE_LIMIT = 100
_SENTENCE_END = re.compile(r"[。！？]|[.!?](?=\s)")


class _ChannelParser(HTMLParser):
    """Collects ``div.tgme_widget_message[data-post]`` blocks: post id, first ``time[datetime]``,
    the message text (``<br>`` as newlines, quoted replies excluded) and the links in it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.messages: list[dict[str, Any]] = []
        self._div = 0
        self._msg: Optional[dict[str, Any]] = None
        self._msg_depth = 0
        self._text_depth = 0
        self._in_reply = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        a = {k: v or "" for k, v in attrs}
        classes = a.get("class", "").split()
        if tag == "div":
            self._div += 1
            if self._msg is None:
                if "tgme_widget_message" in classes and a.get("data-post"):
                    self._msg = {"post": a["data-post"], "parts": [], "links": [],
                                 "datetime": None, "has_text": False}
                    self._msg_depth = self._div
            elif (
                "tgme_widget_message_text" in classes
                and not self._in_reply
                and not self._text_depth
                and not self._msg["has_text"]
            ):
                self._msg["has_text"] = True
                self._text_depth = self._div
            return
        if self._msg is None:
            return
        if tag == "a" and "tgme_widget_message_reply" in classes:
            self._in_reply = True
        elif tag == "br" and self._text_depth:
            self._msg["parts"].append("\n")
        elif tag == "a" and self._text_depth and a.get("href"):
            self._msg["links"].append(a["href"])
        elif tag == "time" and a.get("datetime") and self._msg["datetime"] is None:
            self._msg["datetime"] = a["datetime"]

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._in_reply = False
            return
        if tag != "div":
            return
        if self._text_depth == self._div:
            self._text_depth = 0
        if self._msg is not None and self._msg_depth == self._div:
            self.messages.append(self._msg)
            self._msg = None
        self._div = max(0, self._div - 1)

    def handle_data(self, data: str) -> None:
        if self._msg is not None and self._text_depth:
            self._msg["parts"].append(data)


def make_title(text: str) -> str:
    """First paragraph. A long one ends at its last full sentence inside the limit, or failing
    that at a word break with an ellipsis."""
    first = text.split("\n\n")[0].replace("\n", " ").strip()
    if len(first) <= _TITLE_LIMIT:
        return first
    head = first[:_TITLE_LIMIT]
    ends = [m.end() for m in _SENTENCE_END.finditer(head)]
    if ends and ends[-1] >= _TITLE_LIMIT // 3:
        return head[: ends[-1]]
    cut = head[: _TITLE_LIMIT - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + "…"


def parse_channel(html: str) -> list[dict[str, Any]]:
    """Preview HTML -> messages: post, msg_id, published, text, links. Text-less posts dropped."""
    parser = _ChannelParser()
    parser.feed(html)
    parser.close()
    out = []
    for m in parser.messages:
        text = "".join(m["parts"]).strip()
        post = m["post"]
        msg_id = post.rsplit("/", 1)[-1]
        published = parse_date(m["datetime"])
        if not text or not msg_id or published is None:
            continue
        out.append({"post": post, "msg_id": msg_id, "published": published,
                    "text": text, "links": m["links"]})
    return out


class TelegramAdapter(LaneAdapter):
    name = "telegram"

    def units(self) -> list[Unit]:
        return [
            (f"@{ch['channel']}", lambda ch=ch: self._channel(ch))
            for ch in self.config["channels"]
            if ch.get("enabled", True)
        ]

    def _channel(self, ch: dict[str, Any]) -> Iterable[IntelItem]:
        channel = ch["channel"]
        url = PREVIEW.format(channel=channel)
        resp = self.client.get(url, accept="text/html", conditional_key=url)
        if resp.not_modified:
            return []
        messages = parse_channel(resp.text())[-int(ch.get("max_items", 20)):]
        items = []
        for m in messages:
            if m["published"] < self.since:
                continue
            permalink = f"https://t.me/{m['post']}"
            external = next(
                (h for h in m["links"]
                 if h.startswith(("http://", "https://"))
                 and not re.match(r"https?://(www\.)?(t\.me|telegram\.me)/", h)),
                None,
            )
            items.append(make_item(
                self.name,
                native_id=m["post"],
                title=make_title(m["text"]),
                url=permalink,
                canonical=external or permalink,
                captured_at=self.now,
                author=channel,
                published_at=m["published"],
                text=m["text"],
                metadata={"channel": channel, "msg_url": permalink},
                markup=False,
            ))
        self.client.remember(url, resp)
        return items
