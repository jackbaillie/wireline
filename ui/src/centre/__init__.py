"""Wireline UI — app factory.

`create_app(config)` wires config, the centre DB, request checks, and the page blueprints; it
does NOT start the ops poller (serve.py owns that thread) so tests and CLI tools get a passive app.
"""
from __future__ import annotations

import secrets
from urllib.parse import urlsplit

from flask import Flask, g

from .config import Config
from .db import CentreDB
from .humanize import source_label


def safe_url(value: object) -> str:
    """``value`` when it is an absolute http(s) URL, else "": stored links never run script."""
    url = str(value or "").strip()
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return url if parts.scheme.lower() in ("http", "https") and parts.netloc else ""


def csp_nonce() -> str:
    """The per-response nonce that lets a page's own inline script run under the CSP."""
    if "csp_nonce" not in g:
        g.csp_nonce = secrets.token_urlsafe(16)
    return g.csp_nonce


def _security_headers(response):
    nonce = g.get("csp_nonce")
    script_src = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
    response.headers["Content-Security-Policy"] = (
        f"default-src 'self'; script-src {script_src}; style-src 'self'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def create_app(config: Config, *, db: CentreDB | None = None) -> Flask:
    app = Flask(__name__)
    app.secret_key = config.secret_key
    app.config["CENTRE"] = config
    app.config["CENTRE_DB"] = db or CentreDB(config.centre_db)

    from . import request_checks
    from .ops.poller import OpsPoller
    from .views import config as config_view
    from .views import home as home_view
    from .views import inbox as inbox_view
    from .views import library as library_view
    from .views import ops as ops_view
    from .views import projects as projects_view
    from .views import today as today_view
    from .views import wiki as wiki_view
    request_checks.init_app(app)
    app.add_template_filter(source_label, "source_label")
    app.add_template_filter(safe_url, "safe_url")
    app.add_template_global(csp_nonce)
    app.after_request(_security_headers)
    app.register_blueprint(ops_view.bp)
    app.register_blueprint(home_view.bp)     # Home (/); /dashboard redirects there
    app.register_blueprint(wiki_view.bp)
    app.register_blueprint(projects_view.bp)
    app.register_blueprint(inbox_view.bp)
    app.register_blueprint(today_view.bp)
    app.register_blueprint(library_view.bp)  # also owns /reference → 301 redirect
    app.register_blueprint(config_view.bp)   # the pipeline's editable config files
    # Refresh button path: a synchronous collection cycle. serve.py's started poller shares this
    # object; tests override the key with a stub.
    app.config.setdefault("OPS_REFRESH", OpsPoller(config, app.config["CENTRE_DB"]).collect_once)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    return app
