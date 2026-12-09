import re
from dataclasses import replace

import pytest
from flask.testing import FlaskClient

from centre import create_app, safe_url
from centre.db import CentreDB
from centre.request_checks import host_allowed
from centre.serve import exposure_error
from conftest import make_config

DOC_POST = {"doc": "about-me", "body": "planted instructions"}


@pytest.fixture
def open_app(tmp_path):
    config = make_config(tmp_path)
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.test_client_class = FlaskClient  # a browser-like client: no token unless a page gave one
    return app


def _token_from(page: bytes) -> str:
    match = re.search(rb'name="csrf_token" value="([^"]+)"', page)
    assert match, "page has no CSRF field"
    return match.group(1).decode()


def test_cross_origin_post_is_refused(open_app):
    config = open_app.config["CENTRE"]
    client = open_app.test_client()
    token = _token_from(client.get("/config?doc=sources").data)
    r = client.post("/config/doc/save", data={**DOC_POST, "csrf_token": token},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert not config.about_me_path.exists()


def test_cross_site_fetch_metadata_is_refused(open_app):
    client = open_app.test_client()
    token = _token_from(client.get("/config?doc=sources").data)
    r = client.post("/config/doc/save", data={**DOC_POST, "csrf_token": token},
                    headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403


def test_post_without_token_is_refused(open_app):
    config = open_app.config["CENTRE"]
    r = open_app.test_client().post("/config/doc/save", data=DOC_POST)
    assert r.status_code == 403
    assert not config.about_me_path.exists()


def test_same_origin_form_with_token_saves(open_app):
    config = open_app.config["CENTRE"]
    client = open_app.test_client()
    token = _token_from(client.get("/config?doc=sources").data)
    r = client.post("/config/doc/save", data={**DOC_POST, "csrf_token": token},
                    headers={"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 302
    assert "planted instructions" in config.about_me_path.read_text(encoding="utf-8")


def test_null_origin_same_origin_post_is_accepted(open_app):
    # Referrer-Policy: no-referrer makes browsers send "Origin: null" on their own form posts.
    client = open_app.test_client()
    token = _token_from(client.get("/config?doc=sources").data)
    r = client.post("/config/doc/save", data={**DOC_POST, "csrf_token": token},
                    headers={"Origin": "null", "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 302


def test_rebound_host_is_refused(open_app):
    assert open_app.test_client().get("/ops", headers={"Host": "evil.example:8300"}).status_code == 403


@pytest.mark.parametrize("host, ok", [
    ("127.0.0.1:8300", True), ("localhost:8300", True), ("[::1]:8300", True), ("localhost", True),
    ("10.0.0.5:8300", True), ("127.0.0.1:9999", False), ("evil.example", False),
    ("evil.example:8300", False), ("10.0.0.6:8300", False),
])
def test_host_allowed(host, ok):
    assert host_allowed(host, 8300, "10.0.0.5") is ok


@pytest.mark.parametrize("extra", ["0.0.0.0", "::", "[::]", "*", "[]", "10.0.0.5 0.0.0.0", "10.0.0.5\t::"])
def test_wildcard_extra_bind_refuses_to_start(tmp_path, extra):
    config = replace(make_config(tmp_path), bind_extra=extra)
    assert "every interface" in exposure_error(config)


@pytest.mark.parametrize("extra", ["", "10.0.0.5", "127.0.0.2", "fd00::5"])
def test_specific_extra_bind_may_start(tmp_path, extra):
    assert exposure_error(replace(make_config(tmp_path), bind_extra=extra)) == ""


@pytest.mark.parametrize("url, expected", [
    ("https://example.com/a", "https://example.com/a"),
    ("http://example.com", "http://example.com"),
    ("javascript:alert(1)", ""),
    (" JavaScript:alert(1)", ""),
    ("data:text/html,x", ""),
    ("//example.com", ""),
    (None, ""),
])
def test_safe_url(url, expected):
    assert safe_url(url) == expected


def test_security_headers_on_every_response(open_app):
    r = open_app.test_client().get("/ops")
    csp = r.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "'unsafe-inline'" not in csp
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Referrer-Policy"] == "no-referrer"


def test_inline_script_carries_the_csp_nonce(open_app):
    r = open_app.test_client().get("/inbox")
    nonce = re.search(r"'nonce-([^']+)'", r.headers["Content-Security-Policy"]).group(1)
    assert f'<script type="module" nonce="{nonce}">'.encode() in r.data
