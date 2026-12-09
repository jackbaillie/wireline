"""Request checks applied to every request. The UI has no authentication.

* **Host:** the ``Host`` header must name a loopback address or the configured extra bind address
  (with this server's port, when a port is given). A DNS-rebinding page reaches the server under
  its own hostname and is refused.
* **Same origin:** a request that can change state (anything but GET/HEAD/OPTIONS) is refused when
  its ``Origin`` is another site or ``Sec-Fetch-Site`` says it came from one.
* **CSRF token:** that request must also carry the session's token, as the ``csrf_token`` form
  field or the ``X-CSRF-Token`` header. The token lives in the signed session cookie. Templates
  add it with ``csrf_field()``; a script reads it from ``csrf_token()``. A client outside the
  browser (curl) first GETs a page with a cookie jar, then sends that cookie and the token.
"""
from __future__ import annotations

import hmac
import secrets

from flask import Flask, abort, current_app, request, session
from markupsafe import Markup

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CSRF_KEY = "csrf"


def init_app(app: Flask) -> None:
    app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
    app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
    app.before_request(_check_host)
    app.before_request(_check_same_origin)
    app.add_template_global(csrf_token)
    app.add_template_global(csrf_field)


def csrf_token() -> str:
    """This session's CSRF token, created on first use."""
    token = session.get(_CSRF_KEY)
    if not isinstance(token, str) or not token:
        token = secrets.token_urlsafe(32)
        session[_CSRF_KEY] = token
    return token


def csrf_field() -> Markup:
    """The hidden form input carrying ``csrf_token()``."""
    return Markup('<input type="hidden" name="csrf_token" value="{}">').format(csrf_token())


def _split_host(host: str) -> tuple[str, str]:
    """``host[:port]`` → (lower-case hostname without IPv6 brackets, port or "")."""
    host = host.strip().lower()
    if host.startswith("["):
        name, _, rest = host[1:].partition("]")
        return name, rest[1:] if rest.startswith(":") else ""
    if host.count(":") == 1:
        name, _, port = host.partition(":")
        return name, port
    return host, ""


def host_allowed(host: str, port: int, bind_extra: str) -> bool:
    """Whether a ``Host`` header names this server: loopback or ``bind_extra``, on ``port``."""
    extra = bind_extra.strip().lower().strip("[]")
    name, given_port = _split_host(host)
    if given_port and given_port != str(port):
        return False
    return name in _LOOPBACK_HOSTS or (bool(extra) and name == extra)


def _check_host():  # -> Optional[Response]
    config = current_app.config["CENTRE"]
    if not host_allowed(request.host, config.port, config.bind_extra):
        abort(403, "Unrecognised Host header.")
    return None


def _check_same_origin():  # -> Optional[Response]
    if request.method in _SAFE_METHODS:
        return None
    # Under ``Referrer-Policy: no-referrer`` browsers send ``Origin: null`` even on same-origin
    # form posts, so "null" proves nothing either way; Sec-Fetch-Site and the token decide.
    origin = request.headers.get("Origin")
    if origin not in (None, "null") and origin != f"{request.scheme}://{request.host}":
        abort(403, "Cross-site request refused.")
    fetch_site = request.headers.get("Sec-Fetch-Site")
    if fetch_site is not None and fetch_site not in ("same-origin", "none"):
        abort(403, "Cross-site request refused.")
    expected = session.get(_CSRF_KEY)
    supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    if not isinstance(expected, str) or not expected or not hmac.compare_digest(supplied, expected):
        abort(403, "Missing or stale form token; reload the page and try again.")
    return None
