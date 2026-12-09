"""Stdlib HTTP for the built-in source lanes.

``guarded_fetch`` does exactly one request (following redirects) through ``public_fetch`` and
never raises for an HTTP status: the caller sees every response, including 304 and 5xx. Lane URLs
and the links they lead to are content, so private and loopback hosts are refused. ``HttpClient`` adds what every lane needs on top: a
User-Agent, a timeout, a response size limit, retries with exponential backoff on 429/5xx and
network errors (honouring ``Retry-After`` up to a cap), and conditional GET (ETag /
Last-Modified) whose validators are only remembered once the caller has used the body.

The fetch function, the sleep function and the validator store are injected, so tests run with
no network and no real waiting.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol

from .. import public_fetch
from ..public_fetch import ResponseTooLarge

DEFAULT_USER_AGENT = "Wireline/1.0 (+self-hosted feed reader; Python urllib)"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
#: Wall-clock cap on one fetch, redirects included, so a slow-drip server cannot stall a run.
FETCH_DEADLINE_SECONDS = 60.0


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes = b""
    #: header names lower-cased
    headers: Mapping[str, str] = field(default_factory=dict)

    @property
    def not_modified(self) -> bool:
        return self.status == 304

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class Fetch(Protocol):
    def __call__(
        self, url: str, *, headers: Mapping[str, str], timeout: float, max_bytes: int
    ) -> Response: ...


class HttpError(Exception):
    """A final non-success HTTP status (after any retries)."""

    def __init__(self, status: int, detail: str = "") -> None:
        self.status = status
        super().__init__(f"HTTP {status}" + (f" ({detail})" if detail else ""))


class FetchError(Exception):
    """The request never produced a response (DNS, refused, timeout), after retries."""


def guarded_fetch(
    url: str, *, headers: Mapping[str, str], timeout: float, max_bytes: int
) -> Response:
    """One GET through ``public_fetch``: public hosts only, every redirect re-checked, a
    wall-clock deadline. HTTP error statuses come back as a ``Response``, not an exception."""
    got = public_fetch.fetch(url, headers=headers, timeout=timeout, max_bytes=max_bytes,
                             deadline=max(timeout, FETCH_DEADLINE_SECONDS))
    return Response(got.status, got.body, got.headers)


def retry_after_seconds(value: Optional[str], now: datetime) -> Optional[float]:
    """``Retry-After`` as seconds: delta-seconds or an HTTP date. None when absent or unparsable."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - now).total_seconds())


class ValidatorStore:
    """Conditional-GET validators per feed key, persisted as one JSON file.

    ``stage`` holds new validators in memory; ``commit`` writes them. The collector commits a
    lane only after its items are in the item store, so a crash between fetch and upsert can
    never turn into a 304 that hides entries that were never stored.
    """

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self._saved: dict[str, dict[str, Any]] = {}
        self._staged: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self._saved = dict(data.get("validators") or {})

    def get(self, key: str) -> dict[str, Any]:
        return self._saved.get(key, {})

    def stage(self, key: str, validators: dict[str, Any]) -> None:
        self._staged[key] = validators

    def discard(self) -> None:
        self._staged.clear()

    def commit(self) -> None:
        if not self._staged:
            return
        self._saved.update(self._staged)
        self._staged.clear()
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps({"version": 1, "validators": self._saved}, indent=1, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)


@dataclass
class HttpSettings:
    user_agent: str = DEFAULT_USER_AGENT
    timeout_seconds: float = 20.0
    max_bytes: int = 5_000_000
    retries: int = 3
    backoff_seconds: float = 2.0
    max_retry_wait_seconds: float = 60.0


class HttpClient:
    def __init__(
        self,
        settings: HttpSettings,
        *,
        fetch: Fetch = guarded_fetch,
        sleep: Callable[[float], None],
        now: Callable[[], datetime],
        validators: ValidatorStore,
        since: datetime,
    ) -> None:
        self.settings = settings
        self._fetch = fetch
        self._sleep = sleep
        self._now = now
        self.validators = validators
        self._cutoff = since.timestamp()

    def get(
        self,
        url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        accept: str = "*/*",
        conditional_key: Optional[str] = None,
    ) -> Response:
        """GET with retries. Returns a 2xx or 304 response; raises otherwise.

        ``conditional_key`` turns on conditional GET under that key (never include secrets).
        Validators apply only when the last stored body covered the requested cutoff.
        """
        s = self.settings
        hdrs = {"User-Agent": s.user_agent, "Accept": accept, **(headers or {})}
        if conditional_key is not None:
            saved = self.validators.get(conditional_key)
            covered_since = saved.get("covered_since")
            if covered_since is not None and covered_since <= self._cutoff:
                if saved.get("etag"):
                    hdrs["If-None-Match"] = saved["etag"]
                if saved.get("last_modified"):
                    hdrs["If-Modified-Since"] = saved["last_modified"]

        attempt = 0
        while True:
            try:
                resp = self._fetch(
                    url, headers=hdrs, timeout=s.timeout_seconds, max_bytes=s.max_bytes
                )
            except OSError as exc:  # URLError, timeouts, resets: all OSError
                if attempt >= s.retries:
                    raise FetchError(f"{type(exc).__name__}: {exc}") from exc
                wait = s.backoff_seconds * (2**attempt)
            else:
                if 200 <= resp.status < 300 or resp.status == 304:
                    return resp
                if resp.status not in RETRY_STATUSES or attempt >= s.retries:
                    raise HttpError(resp.status, _rate_limit_detail(resp))
                advised = retry_after_seconds(resp.headers.get("retry-after"), self._now())
                wait = advised if advised is not None else s.backoff_seconds * (2**attempt)
                if wait > s.max_retry_wait_seconds:
                    raise HttpError(resp.status, f"retry-after {wait:.0f}s exceeds the cap")
            self._sleep(wait)
            attempt += 1

    def remember(self, key: str, resp: Response) -> None:
        """Stage validators and coverage after ingesting a full body, never after a 304."""
        validators = {}
        if resp.headers.get("etag"):
            validators["etag"] = resp.headers["etag"]
        if resp.headers.get("last-modified"):
            validators["last_modified"] = resp.headers["last-modified"]
        # A response without validators invalidates the previous ones for this key.
        self.validators.stage(key, {"covered_since": self._cutoff, **validators})


def _rate_limit_detail(resp: Response) -> str:
    if resp.headers.get("x-ratelimit-remaining") == "0":
        return "rate limit exhausted"
    return ""
