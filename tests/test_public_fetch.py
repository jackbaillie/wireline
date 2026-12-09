"""public_fetch: public hosts only, vetted address pinned, redirects re-checked, size and time caps.

A local server on 127.0.0.2 stands in for a public host: tests resolve made-up names to it and
allow only that address, so 127.0.0.1 and every private range stay refused.

    PYTHONPATH=src python3 -m unittest tests.test_public_fetch
"""

import ipaddress
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from intel import public_fetch
from intel.public_fetch import BlockedURL, ResponseTooLarge, fetch

STAND_IN = "127.0.0.2"


def allow_stand_in(address) -> bool:
    return str(address) == STAND_IN


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.seen.append({"path": self.path, "host": self.headers.get("Host"),
                          "auth": self.headers.get("Authorization")})
        port = self.server.server_address[1]
        if self.path == "/to-loopback":
            self._redirect(f"http://127.0.0.1:{port}/ok")
        elif self.path == "/loop":
            self._redirect("/loop")
        elif self.path == "/to-other":
            self._redirect(f"http://other.test:{port}/ok")
        elif self.path == "/big":
            self._send(200, b"x" * 100)
        elif self.path == "/drip":
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(20):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass  # the client gave up, as it should
        elif self.path == "/ok":
            self._send(200, b"hello")
        else:
            self._send(404, b"nope")

    def _redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PublicFetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer((STAND_IN, 0), _Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.seen = []

    def resolver(self, host, port):
        return {"public.test": [STAND_IN], "other.test": [STAND_IN]}.get(host) or [host]

    def get(self, path, host="public.test", **kwargs):
        kwargs.setdefault("resolver", self.resolver)
        kwargs.setdefault("allow", allow_stand_in)
        return fetch(f"http://{host}:{self.port}{path}", timeout=2, max_bytes=50, **kwargs)

    def test_fetches_from_the_vetted_address_under_the_url_host(self):
        got = self.get("/ok")
        self.assertEqual((got.status, got.body), (200, b"hello"))
        self.assertEqual(_Handler.seen[0]["host"], f"public.test:{self.port}")

    def test_error_status_is_returned(self):
        self.assertEqual(self.get("/missing").status, 404)

    def test_redirect_to_loopback_is_refused(self):
        with self.assertRaises(BlockedURL):
            self.get("/to-loopback")
        self.assertEqual([s["path"] for s in _Handler.seen], ["/to-loopback"])

    def test_redirects_are_capped(self):
        with self.assertRaises(BlockedURL):
            self.get("/loop")
        self.assertEqual(len(_Handler.seen), public_fetch.MAX_REDIRECTS + 1)

    def test_credentials_dropped_when_a_redirect_changes_origin(self):
        got = self.get("/to-other", headers={"Authorization": "Bearer t"})
        self.assertEqual(got.url, f"http://other.test:{self.port}/ok")
        self.assertEqual([s["auth"] for s in _Handler.seen], ["Bearer t", None])

    def test_body_over_limit_raises(self):
        with self.assertRaises(ResponseTooLarge):
            self.get("/big")

    def test_truncate_keeps_the_head_of_a_long_body(self):
        got = self.get("/big", truncate=True)
        self.assertEqual(got.body, b"x" * 50)

    def test_slow_drip_hits_the_deadline(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.get("/drip", deadline=0.5)
        self.assertLess(time.monotonic() - started, 1.5)

    def test_hostname_resolving_to_private_address_is_refused(self):
        for address in ("10.0.0.1", "192.168.1.10", "127.0.0.1", "169.254.169.254", "::1",
                        "::ffff:127.0.0.1", "fd00::1"):
            with self.subTest(address=address), self.assertRaises(BlockedURL):
                fetch("http://intranet.test/", resolver=lambda h, p, a=address: [a])

    def test_one_private_answer_among_public_ones_is_refused(self):
        with self.assertRaises(BlockedURL):
            fetch("http://mixed.test/", resolver=lambda h, p: ["93.184.216.34", "10.0.0.1"])

    def test_non_http_schemes_are_refused(self):
        for url in ("file:///etc/passwd", "javascript:alert(1)", "ftp://example.com/", "/relative"):
            with self.subTest(url=url), self.assertRaises(BlockedURL):
                fetch(url, resolver=lambda h, p: ["93.184.216.34"])

    def test_default_policy_accepts_public_addresses(self):
        self.assertTrue(public_fetch.is_public(ipaddress.ip_address("93.184.216.34")))
        self.assertFalse(public_fetch.is_public(ipaddress.ip_address("::ffff:10.0.0.1")))


if __name__ == "__main__":
    unittest.main()
