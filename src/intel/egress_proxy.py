"""A loopback forward proxy that lets an agent CLI reach public hosts only.

Agent turns run a model that reads attacker-chosen pages, so every connection the CLI makes is
sent through this proxy. For each request (``CONNECT host:port`` or an absolute-URI ``http://``
request) the proxy resolves the host with ``public_fetch.resolve`` and refuses it with 403 unless
every address passes ``public_fetch.is_public``; it then connects to a vetted address, never
resolving the name a second time, so a DNS answer cannot swap in a private address between check
and connect. Every request is recorded, allowed or not, in arrival order.

The proxy only sees clients that honour the proxy variables from ``child_env()``; a client that
ignores them connects directly and is caught by comparing its tool log against ``records``.
"""

from __future__ import annotations

import selectors
import socket
import socketserver
import threading
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlsplit

from intel import public_fetch

MAX_HEAD_BYTES = 65536
MAX_HEADERS = 100
IDLE_TIMEOUT_SECONDS = 60.0
CONNECT_TIMEOUT_SECONDS = 15.0
_CHUNK = 65536
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authorization", "proxy-authenticate", "proxy-connection",
    "te", "trailer", "upgrade",
})

Allow = Callable[[public_fetch.Address], bool]


@dataclass(frozen=True)
class ProxyRecord:
    method: str
    host: str
    port: int
    #: ``host:port`` for CONNECT, the absolute URI otherwise, the raw request line when malformed
    target: str
    allowed: bool
    reason: str = ""


class _Refused(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _split_authority(authority: str) -> tuple[str, int]:
    """``host:port`` / ``[v6]:port`` → (host, port); raises ``_Refused``."""
    try:
        parts = urlsplit(f"//{authority}")
        port = parts.port
    except ValueError as exc:
        raise _Refused(400, f"malformed target: {exc}") from None
    host = parts.hostname or ""
    if not host or parts.username is not None or parts.path or parts.query or parts.fragment:
        raise _Refused(400, "malformed target")
    if port is None or port == 0:
        raise _Refused(400, "target has no port")
    return host, port


def _read_head(rfile) -> tuple[str, list[tuple[str, str]]]:
    """Request line and headers, bounded; raises ``_Refused``."""
    total = 0
    lines: list[str] = []
    while True:
        raw = rfile.readline(MAX_HEAD_BYTES - total + 1)
        total += len(raw)
        if total > MAX_HEAD_BYTES:
            raise _Refused(431, "request head too large")
        if not raw:
            raise _Refused(400, "connection closed inside the request head")
        line = raw.rstrip(b"\r\n")
        if not line:
            if not lines:
                continue  # tolerate a stray CRLF before the request line
            break
        try:
            lines.append(line.decode("latin-1"))
        except UnicodeDecodeError:  # pragma: no cover - latin-1 decodes every byte
            raise _Refused(400, "undecodable request head") from None
        if len(lines) > MAX_HEADERS + 1:
            raise _Refused(431, "too many headers")
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if not sep or not name or name != name.strip():
            raise _Refused(400, "malformed header")
        headers.append((name, value.strip()))
    return lines[0], headers


class _Handler(socketserver.StreamRequestHandler):
    server: "_Server"
    timeout = IDLE_TIMEOUT_SECONDS
    # Unbuffered, so nothing past the request head is read before the target is vetted.
    rbufsize = 0

    def handle(self) -> None:
        method, host, port, target = "", "", 0, ""
        try:
            line, headers = _read_head(self.rfile)
            target = line
            parts = line.split(" ")
            if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
                raise _Refused(400, "malformed request line")
            method, uri, _version = parts
            if method == "CONNECT":
                target = uri
                host, port = _split_authority(uri)
                head = b""
            else:
                head, host, port, target = self._absolute(method, uri, headers)
            addresses = self.server.vet(host, port)
        except _Refused as exc:
            self.server.record(ProxyRecord(method, host.lower(), port, target, False, exc.reason))
            self._reply(exc.status, exc.reason)
            return
        except OSError:
            return  # the client went away or stalled inside its request head
        self.server.record(ProxyRecord(method, host.lower(), port, target, True))
        upstream = self._connect(addresses, port)
        if upstream is None:
            self._reply(502, "upstream connection failed")
            return
        try:
            if method == "CONNECT":
                self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            else:
                upstream.sendall(head)
            self._relay(upstream)
        except OSError:
            pass
        finally:
            self.server.forget(upstream)
            upstream.close()

    def _absolute(
        self, method: str, uri: str, headers: list[tuple[str, str]],
    ) -> tuple[bytes, str, int, str]:
        try:
            parts = urlsplit(uri)
            port = parts.port
        except ValueError as exc:
            raise _Refused(400, f"malformed URL: {exc}") from None
        scheme = parts.scheme.lower()
        if scheme == "https":
            raise _Refused(400, "https goes through CONNECT")
        if scheme != "http":
            raise _Refused(400, f"only http(s) is proxied, not {scheme or 'a relative URI'}")
        host = parts.hostname or ""
        if not host:
            raise _Refused(400, "URL has no host")
        if parts.username is not None:
            raise _Refused(400, "URL carries credentials")
        port = port or 80
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        lines = [f"{method} {path} HTTP/1.1"]
        if not any(name.lower() == "host" for name, _ in headers):
            lines.append(f"Host: {parts.netloc}")
        lines += [f"{name}: {value}" for name, value in headers if name.lower() not in _HOP_BY_HOP]
        lines.append("Connection: close")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        return head, host, port, uri

    def _connect(self, addresses: list[str], port: int) -> Optional[socket.socket]:
        for address in addresses:
            try:
                upstream = socket.create_connection((address, port), CONNECT_TIMEOUT_SECONDS)
            except OSError:
                continue
            upstream.settimeout(IDLE_TIMEOUT_SECONDS)
            if not self.server.track(upstream):
                upstream.close()
                return None
            return upstream
        return None

    def _relay(self, upstream: socket.socket) -> None:
        """Copy bytes both ways until either side closes or both stay idle too long."""
        client = self.connection
        peers = {client: upstream, upstream: client}
        with selectors.DefaultSelector() as selector:
            selector.register(client, selectors.EVENT_READ)
            selector.register(upstream, selectors.EVENT_READ)
            while True:
                ready = selector.select(IDLE_TIMEOUT_SECONDS)
                if not ready:
                    return
                for key, _ in ready:
                    source = key.fileobj
                    data = source.recv(_CHUNK)
                    if not data:
                        return
                    peers[source].sendall(data)

    def _reply(self, status: int, reason: str) -> None:
        body = (reason + "\n").encode("utf-8", "replace")
        head = (
            f"HTTP/1.1 {status} Refused\r\nContent-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode("latin-1")
        try:
            self.wfile.write(head + body)
        except OSError:
            pass


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True

    def __init__(self, resolver: public_fetch.Resolver, allow: Allow) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self._resolver = resolver
        self._allow = allow
        self._lock = threading.Lock()
        self._open: set[socket.socket] = set()
        self._closed = False
        self.records: list[ProxyRecord] = []

    def vet(self, host: str, port: int) -> list[str]:
        """Every address of ``host``, all allowed; raises ``_Refused``."""
        try:
            return public_fetch.vet_host(host, port, self._resolver, self._allow)
        except public_fetch.Unresolvable as exc:
            raise _Refused(502, str(exc)) from None
        except public_fetch.BlockedURL as exc:
            raise _Refused(403, str(exc)) from None

    def record(self, record: ProxyRecord) -> None:
        with self._lock:
            self.records.append(record)

    def track(self, sock: socket.socket) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._open.add(sock)
            return True

    def forget(self, sock: socket.socket) -> None:
        with self._lock:
            self._open.discard(sock)

    def process_request(self, request, client_address) -> None:  # type: ignore[override]
        if not self.track(request):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def shutdown_request(self, request) -> None:  # type: ignore[override]
        self.forget(request)
        super().shutdown_request(request)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            open_sockets = list(self._open)
            self._open.clear()
        for sock in open_sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()


class EgressProxy:
    """Context manager: a threaded forward proxy on 127.0.0.1 with an ephemeral port."""

    def __init__(
        self, *, resolver: public_fetch.Resolver = public_fetch.resolve,
        allow: Allow = public_fetch.is_public,
    ) -> None:
        self._server = _Server(resolver, allow)
        self._thread: Optional[threading.Thread] = None
        host, port = self._server.server_address[:2]
        self.url = f"http://{host}:{port}"

    @property
    def records(self) -> list[ProxyRecord]:
        return self._server.records

    def child_env(self) -> dict[str, str]:
        """Proxy variables for the agent CLI's environment, with no bypass list.

        ``PI_PROXY`` is omp's provider-traffic proxy; it otherwise falls back to the standard
        variables, so it is set explicitly as well.
        """
        env = {name: self.url for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")}
        env.update({name.lower(): value for name, value in env.items()})
        env["PI_PROXY"] = self.url
        env["NO_PROXY"] = ""
        env["no_proxy"] = ""
        return env

    def __enter__(self) -> "EgressProxy":
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.2},
            name="egress-proxy", daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join()
            self._thread = None
        self._server.server_close()
        self._server.close_all()
