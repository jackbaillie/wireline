"""Shared pieces of the built-in source lanes: URL canonicalisation, dates, item building, and
the lane base class that isolates per-feed failures."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..adapters.base import SourceAdapter
from ..schema import IntelItem, plain_text
from ..store import ItemStore
from .http import HttpClient

logger = logging.getLogger(__name__)

# Query parameters that only track the click, never select the content.
_TRACKING_PARAMS = frozenset({
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "igshid", "mc_cid", "mc_eid",
    "_hsenc", "_hsmi", "ref_src", "ref_url",
})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_TITLE_LIMIT = 300


def canonical_url(url: Optional[str]) -> Optional[str]:
    """A cleaned URL that still opens the same page, used as ``canonical_url`` and so as the
    store's soft cross-source ``dedupe_key``: lower-case scheme and host, no default port, no
    credentials, no fragment, no tracking parameters (``utm_*``, ``fbclid``...), ``/`` for an
    empty path. Paths keep their case and trailing slash: both can change what a server returns.
    Non-HTTP values come back stripped and otherwise unchanged.
    """
    if not url or not url.strip():
        return None
    url = url.strip()
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return url
    host = parts.hostname.lower()
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = host if port in (None, _DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        ],
        doseq=True,
    )
    return urlunsplit((scheme, netloc, parts.path or "/", query, ""))


def parse_date(value: Any) -> Optional[datetime]:
    """RFC 822 (RSS) or ISO 8601 (Atom, APIs) -> aware UTC datetime; None if unparsable."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    parsed: Optional[datetime] = None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00").replace("z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def clean_title(raw: Optional[str], *, markup: bool = True) -> str:
    text = (plain_text(raw or "") if markup else raw) or ""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > _TITLE_LIMIT:
        text = text[: _TITLE_LIMIT - 1].rstrip() + "…"
    return text or "(untitled)"


def http_url(value: Optional[str]) -> str:
    """``value`` stripped when it is an absolute http(s) URL, else "": a feed can supply any
    string as a link, and only web links are ever stored or rendered."""
    url = (value or "").strip()
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return url if parts.scheme.lower() in ("http", "https") and parts.netloc else ""


def make_item(
    lane: str,
    *,
    native_id: str,
    title: Optional[str],
    url: str,
    captured_at: datetime,
    canonical: Optional[str] = None,
    author: Optional[str] = None,
    published_at: Optional[datetime] = None,
    text: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    markup: bool = True,
) -> IntelItem:
    """One feed ``IntelItem``: ``source`` and ``source_kind`` are both the lane name.

    ``markup=False`` for sources that already hand over plain text (Telegram's parsed preview),
    so a literal ``<div>`` in a post is kept, not stripped. A ``url`` that is not http(s) is
    stored as "" (no link)."""
    url = http_url(url)
    return IntelItem(
        source=lane,
        source_kind=lane,
        native_id=native_id,
        title=clean_title(title, markup=markup),
        url=url,
        canonical_url=canonical_url(http_url(canonical) or url),
        author=author or None,
        published_at=published_at,
        captured_at=captured_at,
        text=(plain_text(text) if markup else text) or None,
        enrichment={"metadata": metadata or {}},
        provenance={"fetch_method": lane},
        route=["feed"],
        status="raw",
    )


class LaneFailed(Exception):
    """Every unit of a lane failed; the lane counts as failed for this run."""


Unit = tuple[str, Callable[[], Iterable[IntelItem]]]


class LaneAdapter(SourceAdapter):
    """A lane made of independent units (feeds, repos, channels). One unit failing is recorded
    in ``errors`` and the rest still run; the lane fails only when every unit failed.
    Items are de-duplicated by id within the run."""

    def __init__(
        self,
        store: ItemStore,
        config: dict[str, Any],
        client: HttpClient,
        *,
        since: datetime,
        now: datetime,
    ) -> None:
        super().__init__(store)
        self.config = config
        self.client = client
        self.since = since
        self.now = now
        self.errors: list[str] = []
        self.seen = 0

    def units(self) -> list[Unit]:
        raise NotImplementedError

    def fetch(self) -> list[IntelItem]:
        self.errors = []
        units = self.units()
        items: dict[str, IntelItem] = {}
        for label, run in units:
            try:
                for item in run():
                    items.setdefault(item.id, item)
            except Exception as exc:  # noqa: BLE001 - one feed must not sink the lane
                logger.warning("lane=%s unit=%s failed: %r", self.name, label, exc)
                self.errors.append(f"{label}: {exc}")
        if units and len(self.errors) == len(units):
            raise LaneFailed("; ".join(self.errors))
        self.seen = len(items)
        return list(items.values())
