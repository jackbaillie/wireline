"""RSS 2.0 / RSS 1.0 (RDF) / Atom lane.

Parsed with the standard library's ``xml.etree``, no feed library. Common feed quirks are
repaired before giving up: a BOM or whitespace before the XML declaration, HTML named entities
(``&nbsp;``) that XML does not define, bare ``&`` and control characters. A body that declares
entities (``<!ENTITY``) is refused, so entity expansion cannot blow up memory. Each feed is
fetched with conditional GET, and one broken feed never stops the others.

A feed URL may carry a private token as ``${FEED_...}``: only variables whose names start with
``FEED_`` are substituted from the environment, so a feed URL can never carry the pipeline's
other keys to a feed host. Any other ``${...}`` stays literal.
"""

from __future__ import annotations

import html.entities
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Iterable, Optional
from urllib.parse import quote, quote_plus, urljoin

from ..schema import IntelItem
from .common import LaneAdapter, Unit, http_url, make_item, parse_date
from .http import FetchError, Response


class FeedParseError(ValueError):
    pass


_XML_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_NAMED_ENTITY_RE = re.compile(rb"&([A-Za-z][A-Za-z0-9]*);")
_BARE_AMP_RE = re.compile(rb"&(?!#[0-9]+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)")
_CONTROL_RE = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ENV_RE = re.compile(r"\$\{(\w+)\}")
FEED_ENV_PREFIX = "FEED_"


def _local(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def _named_entity(match: re.Match[bytes]) -> bytes:
    name = match.group(1).decode("ascii")
    if name in _XML_ENTITIES or name not in html.entities.name2codepoint:
        return match.group(0)
    return b"&#%d;" % html.entities.name2codepoint[name]


def _repair(data: bytes) -> bytes:
    data = _CONTROL_RE.sub(b"", data)
    data = _NAMED_ENTITY_RE.sub(_named_entity, data)
    return _BARE_AMP_RE.sub(b"&amp;", data)


def _root(body: bytes) -> ET.Element:
    data = body.lstrip(b"\xef\xbb\xbf").lstrip()
    if b"<!ENTITY" in data:
        raise FeedParseError("feed declares XML entities; refused")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        try:
            root = ET.fromstring(_repair(data))
        except ET.ParseError as exc:
            raise FeedParseError(f"not parseable XML: {exc}") from None
    if _local(root.tag) not in ("rss", "rdf", "feed"):
        raise FeedParseError(f"not a feed (root element <{_local(root.tag)}>)")
    return root


def _text(el: Optional[ET.Element]) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _first(children: list[ET.Element], *names: str) -> Optional[ET.Element]:
    for name in names:
        for child in children:
            if _local(child.tag) == name and _text(child):
                return child
    return None


def _link(children: list[ET.Element]) -> str:
    for child in children:
        if _local(child.tag) != "link":
            continue
        if _text(child):  # RSS: <link>url</link>
            return _text(child)
        rel = child.get("rel", "alternate")
        if child.get("href") and rel == "alternate":  # Atom: <link rel="alternate" href=...>
            return child.get("href", "")
    return ""


def _author(children: list[ET.Element]) -> str:
    for child in children:
        name = _local(child.tag)
        if name == "author":
            nested = [c for c in child if _local(c.tag) == "name"]
            return _text(nested[0]) if nested else _text(child)
        if name == "creator":
            return _text(child)
    return ""


def parse_feed(body: bytes, feed_url: str) -> list[dict[str, Any]]:
    """Feed bytes -> entry dicts (id, title, link, author, published, text, tags)."""
    root = _root(body)
    entries = []
    for el in root.iter():
        if _local(el.tag) not in ("item", "entry"):
            continue
        children = list(el)
        link = _link(children)
        guid = _text(_first(children, "guid", "id"))
        if not link and guid.startswith(("http://", "https://")):
            link = guid
        if not link and not guid:
            continue
        date_el = _first(children, "pubdate", "published", "issued", "date", "updated", "modified")
        entries.append({
            "id": guid or link,
            "title": _text(_first(children, "title")),
            "link": urljoin(feed_url, link) if link else "",
            "author": _author(children),
            "published": parse_date(_text(date_el)) if date_el is not None else None,
            "text": _text(_first(children, "encoded", "content", "description", "summary")),
            "tags": [
                _text(c) or c.get("term", "")
                for c in children
                if _local(c.tag) == "category" and (_text(c) or c.get("term"))
            ],
        })
    return entries


class RSSAdapter(LaneAdapter):
    name = "rss"

    def units(self) -> list[Unit]:
        return [
            (feed.get("name") or feed["url"], lambda feed=feed: self._feed(feed))
            for feed in self.config["feeds"]
            if feed.get("enabled", True)
        ]

    def _feed(self, feed: dict[str, Any]) -> Iterable[IntelItem]:
        key = feed["url"]  # Only the request uses the expanded URL.
        secrets: set[str] = set()

        def expand(match: re.Match[str]) -> str:
            if not match.group(1).startswith(FEED_ENV_PREFIX):
                return match.group(0)
            value = os.environ.get(match.group(1))
            if value is None:
                return match.group(0)
            value = value.strip()
            if value:
                secrets.update((value, quote(value, safe=""), quote_plus(value)))
            return value

        url = _ENV_RE.sub(expand, key)
        pattern = (
            re.compile("|".join(re.escape(s) for s in sorted(secrets, key=len, reverse=True)))
            if secrets else None
        )

        def redact(value: str) -> str:
            return pattern.sub("REDACTED", value) if pattern else value

        try:
            resp = self.client.get(
                url,
                accept="application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.5",
                conditional_key=key,
            )
        except Exception as exc:
            if pattern is None:
                raise
            # Transport exceptions may quote the requested URL, including in a traceback.
            raise FetchError(redact(str(exc))) from None
        if resp.not_modified:
            return []
        name = feed.get("name") or key
        items = []
        for entry in parse_feed(resp.body, key):
            published = entry["published"]
            if published is None or published < self.since:
                continue  # undated entries would re-enter every run
            items.append(make_item(
                self.name,
                native_id=f"{key}|{redact(entry['id'])}",
                title=redact(entry["title"]),
                url=http_url(redact(entry["link"])) or key,
                captured_at=self.now,
                author=redact(entry["author"]) or name,
                published_at=published,
                text=redact(entry["text"]),
                metadata={
                    "feed_name": name,
                    "category": feed.get("category", ""),
                    "tags": [redact(tag) for tag in entry["tags"]],
                },
            ))
        if pattern is not None:
            # Never retain an echoed token as a validator, nor send a redacted one next run.
            resp = Response(resp.status, headers={
                name: value for name, value in resp.headers.items()
                if not pattern.search(value)
            })
        self.client.remember(key, resp)
        return items
