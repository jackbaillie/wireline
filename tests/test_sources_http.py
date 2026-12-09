"""HttpClient: retries with backoff, Retry-After, size limit, conditional GET validators.

    PYTHONPATH=src python3 -m unittest tests.test_sources_http
"""

import json
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from intel.sources.http import (
    FetchError, HttpClient, HttpError, HttpSettings, Response, ResponseTooLarge,
    ValidatorStore, retry_after_seconds,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


class Scripted:
    """A fetch that replays responses (or raises exceptions) in order and records requests."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, url, *, headers, timeout, max_bytes):
        self.requests.append({"url": url, "headers": dict(headers), "timeout": timeout,
                              "max_bytes": max_bytes})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def client(fetch, *, validators=None, **settings):
    sleeps = []
    c = HttpClient(HttpSettings(**settings), fetch=fetch, sleep=sleeps.append,
                   now=lambda: NOW, validators=validators or ValidatorStore(None), since=NOW)
    return c, sleeps


class RetryTests(unittest.TestCase):
    def test_retries_5xx_with_exponential_backoff_then_succeeds(self):
        fetch = Scripted(Response(503), Response(502), Response(200, b"ok"))
        c, sleeps = client(fetch, backoff_seconds=1.5)
        self.assertEqual(c.get("https://a.example/").body, b"ok")
        self.assertEqual(sleeps, [1.5, 3.0])
        self.assertEqual(len(fetch.requests), 3)

    def test_429_honours_retry_after_seconds_and_http_date(self):
        fetch = Scripted(
            Response(429, headers={"retry-after": "7"}),
            Response(429, headers={"retry-after": "Fri, 20 Nov 2026 12:00:04 GMT"}),
            Response(200, b"ok"),
        )
        c, sleeps = client(fetch)
        c.get("https://a.example/")
        self.assertEqual(sleeps, [7.0, 4.0])

    def test_retry_after_beyond_cap_fails_without_sleeping(self):
        fetch = Scripted(Response(429, headers={"retry-after": "3600"}))
        c, sleeps = client(fetch, max_retry_wait_seconds=60)
        with self.assertRaises(HttpError) as ctx:
            c.get("https://a.example/")
        self.assertEqual(ctx.exception.status, 429)
        self.assertEqual(sleeps, [])

    def test_gives_up_after_configured_retries(self):
        fetch = Scripted(Response(500), Response(500), Response(500))
        c, sleeps = client(fetch, retries=2, backoff_seconds=1)
        with self.assertRaises(HttpError):
            c.get("https://a.example/")
        self.assertEqual(sleeps, [1, 2])

    def test_client_errors_are_not_retried(self):
        fetch = Scripted(Response(404))
        c, sleeps = client(fetch)
        with self.assertRaisesRegex(HttpError, "HTTP 404"):
            c.get("https://a.example/")
        self.assertEqual(sleeps, [])

    def test_exhausted_rate_limit_is_named(self):
        fetch = Scripted(Response(403, headers={"x-ratelimit-remaining": "0"}))
        c, _ = client(fetch)
        with self.assertRaisesRegex(HttpError, "rate limit exhausted"):
            c.get("https://api.example/")

    def test_network_errors_retry_then_raise_fetch_error(self):
        fetch = Scripted(urllib.error.URLError("down"), TimeoutError("slow"),
                         ConnectionResetError("reset"))
        c, sleeps = client(fetch, retries=2, backoff_seconds=1)
        with self.assertRaises(FetchError):
            c.get("https://a.example/")
        self.assertEqual(sleeps, [1, 2])

    def test_too_large_is_not_retried(self):
        fetch = Scripted(ResponseTooLarge("big"))
        c, sleeps = client(fetch)
        with self.assertRaises(ResponseTooLarge):
            c.get("https://a.example/")
        self.assertEqual(len(fetch.requests), 1)

    def test_sends_user_agent_timeout_and_limit(self):
        fetch = Scripted(Response(200))
        c, _ = client(fetch, user_agent="TestAgent/1", timeout_seconds=5, max_bytes=1234)
        c.get("https://a.example/", accept="application/json")
        req = fetch.requests[0]
        self.assertEqual(req["headers"]["User-Agent"], "TestAgent/1")
        self.assertEqual(req["headers"]["Accept"], "application/json")
        self.assertEqual((req["timeout"], req["max_bytes"]), (5, 1234))

    def test_retry_after_parsing(self):
        self.assertEqual(retry_after_seconds("12", NOW), 12.0)
        self.assertEqual(retry_after_seconds("Thu, 19 Nov 2026 00:00:00 GMT", NOW), 0.0)
        self.assertIsNone(retry_after_seconds("soon", NOW))
        self.assertIsNone(retry_after_seconds(None, NOW))


class ConditionalGetTests(unittest.TestCase):
    def test_validators_sent_only_after_commit_and_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state" / "sources-http.json"
            store = ValidatorStore(path)
            fetch = Scripted(
                Response(200, b"v1", {"etag": '"abc"', "last-modified": "Thu, 19 Nov 2026 10:00:00 GMT"}),
                Response(200, b"v1"),
            )
            c, _ = client(fetch, validators=store)
            resp = c.get("https://feed.example/rss", conditional_key="feed")
            c.remember("feed", resp)
            c.get("https://feed.example/rss", conditional_key="feed")
            self.assertNotIn("If-None-Match", fetch.requests[1]["headers"])  # staged, not committed

            store.commit()
            reloaded = ValidatorStore(path)
            fetch2 = Scripted(Response(304))
            c2, _ = client(fetch2, validators=reloaded)
            self.assertTrue(c2.get("https://feed.example/rss", conditional_key="feed").not_modified)
            sent = fetch2.requests[0]["headers"]
            self.assertEqual(sent["If-None-Match"], '"abc"')
            self.assertEqual(sent["If-Modified-Since"], "Thu, 19 Nov 2026 10:00:00 GMT")
            self.assertEqual(json.loads(path.read_text())["validators"]["feed"]["etag"], '"abc"')

    def test_discard_drops_staged_validators(self):
        store = ValidatorStore(None)
        store.stage("k", {"etag": "x"})
        store.discard()
        store.commit()
        self.assertEqual(store.get("k"), {})


if __name__ == "__main__":
    unittest.main()
