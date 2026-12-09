"""GET a URL that came from content (a feed, a tweet, an item) without reaching private networks.

Links in collected material are attacker-chosen, so a fetch of one must not become a request to
this machine, the LAN or a cloud metadata endpoint. ``fetch``:

* accepts only ``http``/``https`` URLs;
* resolves the host and refuses it unless every address is publicly routable
  (``ipaddress.is_global``), then connects to that vetted address, so a second DNS answer cannot
  swap in a private one (DNS rebinding);
* follows at most ``max_redirects`` redirects itself, applying the same checks to every hop and
  dropping credentials when a hop changes origin;
* caps the body at ``max_bytes`` and the whole exchange, redirects included, at ``deadline``
  seconds of wall-clock time, so a slow-drip server cannot stall a run.

Endpoints the operator configures (model API base, webhooks) are trusted and do not go
through this module; they may legitimately live on loopback or a private network.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional
from urllib.parse import urljoin, urlsplit

MAX_REDIRECTS = 3
DEFAULT_DEADLINE_SECONDS = 60.0
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CREDENTIAL_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization", "x-api-key"})
_CHUNK = 65536

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int], list[str]]


class BlockedURL(ValueError):
    """The URL is not an http(s) URL on a publicly routable host, or redirects too often."""


class ResponseTooLarge(Exception):
    """The body exceeded the configured size limit. Never retried."""


@dataclass(frozen=True)
class Fetched:
    status: int
    body: bytes = b""
    #: header names lower-cased
    headers: Mapping[str, str] = field(default_factory=dict)
    #: the URL that produced this response, after redirects
    url: str = ""


def resolve(host: str, port: int) -> list[str]:
    """Every address ``host`` resolves to for a TCP connection."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(info[4][0] for info in infos))


def is_public(address: Address) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_global


class Unresolvable(BlockedURL):
    """The host has no usable address (lookup failed, empty or malformed answer)."""


def vet_host(host: str, port: int, resolver: Resolver = resolve,
             allow: Callable[[Address], bool] = is_public) -> list[str]:
    """Every address ``host`` resolves to, when ``allow`` accepts all of them; else raises
    ``Unresolvable`` or ``BlockedURL``. Connect only to a returned address, never re-resolve.
    A canonical IP literal is its own address; legacy IPv4 forms (``127.1``, ``0x7f.0.0.1``) go
    to the resolver like any name, which expands them."""
    try:
        resolved = [str(ipaddress.ip_address(host.strip("[]").split("%", 1)[0]))]
    except ValueError:  # a name, or a legacy IPv4 form only the resolver understands
        try:
            resolved = resolver(host, port)
        except (OSError, UnicodeError) as exc:
            raise Unresolvable(f"cannot resolve {host}: {exc}") from None
    try:
        addresses = [ipaddress.ip_address(a.split("%", 1)[0]) for a in resolved]
    except ValueError:
        raise Unresolvable(f"{host} resolved to a malformed address") from None
    if not addresses:
        raise Unresolvable(f"{host} has no address")
    refused = [a for a in addresses if not allow(a)]
    if refused:
        raise BlockedURL(f"{host} resolves to a non-public address ({refused[0]})")
    return [str(a) for a in addresses]


def _vet(url: str, resolver: Resolver, allow: Callable[[Address], bool]) -> tuple[str, str, int, str]:
    """``url`` → (scheme, host, port, vetted address); raises ``BlockedURL``."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise BlockedURL(f"malformed URL: {exc}") from None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise BlockedURL(f"only http(s) URLs are fetched, not {scheme or 'a relative URL'}")
    host = parts.hostname or ""
    if not host:
        raise BlockedURL("URL has no host")
    port = port or (443 if scheme == "https" else 80)
    return scheme, host, port, vet_host(host, port, resolver, allow)[0]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self._address = address

    def connect(self) -> None:
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._address = address

    def connect(self) -> None:
        sock = socket.create_connection((self._address, self.port), self.timeout)
        # Certificate and SNI use the URL's hostname, not the address connected to.
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _remaining(deadline_at: float) -> float:
    left = deadline_at - time.monotonic()
    if left <= 0:
        raise TimeoutError("fetch deadline exceeded")
    return left


def fetch(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 20.0,
    max_bytes: int = 5_000_000,
    deadline: float = DEFAULT_DEADLINE_SECONDS,
    max_redirects: int = MAX_REDIRECTS,
    truncate: bool = False,
    resolver: Resolver = resolve,
    allow: Callable[[Address], bool] = is_public,
) -> Fetched:
    """One GET of a content-supplied URL. HTTP error statuses are returned, not raised.

    ``truncate`` keeps the first ``max_bytes`` of a longer body instead of raising.
    Raises ``BlockedURL`` for a refused URL or hop, ``ResponseTooLarge`` past ``max_bytes``,
    ``TimeoutError`` past ``deadline``, and ``OSError`` for transport failures.
    """
    deadline_at = time.monotonic() + deadline
    hdrs = dict(headers or {})
    origin: Optional[tuple[str, str, int]] = None
    for _hop in range(max_redirects + 1):
        scheme, host, port, address = _vet(url, resolver, allow)
        if origin is not None and origin != (scheme, host, port):
            hdrs = {k: v for k, v in hdrs.items() if k.lower() not in _CREDENTIAL_HEADERS}
        origin = (scheme, host, port)
        conn_cls = _PinnedHTTPSConnection if scheme == "https" else _PinnedHTTPConnection
        conn = conn_cls(host, port, address, min(timeout, _remaining(deadline_at)))
        try:
            parts = urlsplit(url)
            target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            conn.request("GET", target, headers=hdrs)
            # Held before getresponse(), which drops conn.sock when the server closes after.
            sock = conn.sock
            resp = conn.getresponse()
            got = {k.lower(): v for k, v in resp.getheaders()}
            location = got.get("location", "")
            if resp.status in _REDIRECT_STATUSES and location:
                url = urljoin(url, location)
                continue
            declared = got.get("content-length", "")
            if not truncate and declared.isdigit() and int(declared) > max_bytes:
                raise ResponseTooLarge(f"{declared} bytes > limit {max_bytes}")
            chunks: list[bytes] = []
            size = 0
            while True:
                left = min(timeout, _remaining(deadline_at))
                if sock.fileno() >= 0:  # closed once the server's whole reply is buffered
                    sock.settimeout(left)
                chunk = resp.read1(_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    if not truncate:
                        raise ResponseTooLarge(f"body > limit {max_bytes} bytes")
                    chunks.append(chunk[: len(chunk) - (size - max_bytes)])
                    break
                chunks.append(chunk)
            return Fetched(resp.status, b"".join(chunks), got, url)
        finally:
            conn.close()
    raise BlockedURL(f"more than {max_redirects} redirects")
