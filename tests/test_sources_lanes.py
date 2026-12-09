"""Built-in source lanes on recorded synthetic fixtures: parsing, conditional GET, failure
isolation, dedupe, config loading. No network.

    PYTHONPATH=src python3 -m unittest tests.test_sources_lanes
"""

import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import intel.sources as sources
from intel.sources import (
    SourcesConfigError, collect, enabled_lanes, load_config, normalize_config,
)
from intel.sources.common import canonical_url, make_item, parse_date
from intel.sources.http import Response
from intel.sources.rss import FeedParseError, parse_feed
from intel.sources.telegram import make_title, parse_channel
from intel.store import ItemStore

FIX = Path(__file__).resolve().parent / "fixtures" / "sources"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ALGOLIA = "https://hn.algolia.com/api/v1/search"
FIREBASE = "https://hacker-news.firebaseio.com/v0/item/"
RELEASES = "https://api.github.com/repos/example/tool/releases?per_page=5"
PULLS = ("https://api.github.com/repos/example/tool/pulls"
         "?state=closed&sort=updated&direction=desc&per_page=50")


def fixture(name: str) -> bytes:
    return (FIX / name).read_bytes()


class FakeWeb:
    """Routes exact URLs (or URL prefixes ending in '?' / '/') to responses; records requests.
    A route value is a Response, a list of Responses (replayed in order), or a callable."""

    def __init__(self, routes):
        self.routes = routes
        self.requests = []

    def __call__(self, url, *, headers, timeout, max_bytes):
        self.requests.append((url, dict(headers)))
        route = self.routes.get(url)
        if route is None:
            for key, value in self.routes.items():
                if key.endswith(("?", "/")) and url.startswith(key):
                    route = value
                    break
        if route is None:
            return Response(404)
        if isinstance(route, list):
            return route.pop(0) if len(route) > 1 else route[0]
        if callable(route):
            return route(url, headers)
        return route

    def urls(self, prefix=""):
        return [u for u, _ in self.requests if u.startswith(prefix)]


def hn_routes():
    items = json.loads(fixture("hn_items.json"))

    def item(url, headers):
        key = url.rsplit("/", 1)[-1].removesuffix(".json")
        return Response(200, json.dumps(items[key]).encode()) if key in items else Response(404)

    return {ALGOLIA + "?": Response(200, fixture("hn_search.json")), FIREBASE: item}


def only(lane, **lane_cfg):
    """A config with just ``lane`` enabled."""
    raw = {name: {"enabled": False} for name in sources.LANES}
    raw[lane] = {"enabled": True, **lane_cfg}
    raw["http"] = {"backoff_seconds": 1, "retries": 1}
    return raw


class LaneTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "sources-http.json"
        self.store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        self.sleeps = []

    def run_collect(self, config, web, *, since_hours=48):
        return collect(self.store, config, since_hours=since_hours, fetch=web,
                       sleep=self.sleeps.append, now=lambda: NOW, state_path=self.state)

    def rows(self, source):
        return self.store._conn.execute(
            "SELECT * FROM items WHERE source = ? ORDER BY native_id", (source,)
        ).fetchall()

    def items(self, source):
        return [self.store.get_item(r["id"]) for r in self.rows(source)]


# --- helpers -------------------------------------------------------------------------------


class HelperTests(unittest.TestCase):
    def test_canonical_url(self):
        self.assertEqual(
            canonical_url("HTTPS://Example.COM:443/Path/?utm_source=x&id=7&fbclid=z#frag"),
            "https://example.com/Path/?id=7",
        )
        self.assertEqual(canonical_url("http://example.com"), "http://example.com/")
        self.assertEqual(canonical_url("http://example.com:8080/a"), "http://example.com:8080/a")
        self.assertEqual(canonical_url(" mailto:a@b.c "), "mailto:a@b.c")
        self.assertIsNone(canonical_url(""))

    def test_make_item_keeps_only_web_urls(self):
        for url in ("javascript:alert(1)", "data:text/html,x", "file:///etc/passwd", "//x.example/"):
            with self.subTest(url=url):
                item = make_item("rss", native_id="1", title="t", url=url, captured_at=NOW)
                self.assertEqual((item.url, item.canonical_url), ("", None))
        item = make_item("rss", native_id="1", title="t", url=" https://x.example/a ", captured_at=NOW)
        self.assertEqual(item.url, "https://x.example/a")

    def test_parse_date_formats(self):
        expected = datetime(2026, 11, 19, 9, 30, tzinfo=timezone.utc)
        self.assertEqual(parse_date("Thu, 19 Nov 2026 09:30:00 +0000"), expected)
        self.assertEqual(parse_date("Thu, 19 Nov 2026 09:30:00 GMT"), expected)
        self.assertEqual(parse_date("2026-11-19T09:30:00Z"), expected)
        self.assertEqual(parse_date("2026-11-19T10:30:00+01:00"), expected)
        self.assertEqual(parse_date("2026-11-19 09:30:00"), expected)
        self.assertEqual(parse_date(1795167000), datetime(2026, 11, 20, 9, 30, tzinfo=timezone.utc))
        self.assertIsNone(parse_date("next tuesday"))
        self.assertIsNone(parse_date(""))


# --- RSS / Atom ----------------------------------------------------------------------------


class FeedParseTests(unittest.TestCase):
    def test_rss2_with_quirks(self):
        # Leading blank line, &nbsp; (HTML-only entity) and a bare '&' would all break strict XML.
        entries = parse_feed(fixture("rss2.xml"), "https://security.example.org/feed/")
        self.assertEqual(len(entries), 4)
        first = entries[0]
        self.assertEqual(first["title"], "R&D team patches\u00a0CVE-2026-0001")
        self.assertEqual(first["id"], "security-example-1001")
        self.assertEqual(first["author"], "Ada Analyst")
        self.assertEqual(first["published"], datetime(2026, 11, 19, 9, 30, tzinfo=timezone.utc))
        self.assertIn("<b>full</b>", first["text"])  # content:encoded beats description
        self.assertEqual(first["tags"], ["vulnerabilities", "patches"])
        self.assertIsNone(entries[2]["published"])
        self.assertEqual(entries[3]["link"], "https://security.example.org/2026/11/guid-only")

    def test_atom(self):
        entries = parse_feed(fixture("atom.xml"), "https://eng.example.com/atom.xml")
        post, updated_only = entries
        self.assertEqual(post["link"], "https://eng.example.com/posts/42")  # relative, alternate
        self.assertEqual(post["published"], datetime(2026, 11, 19, 18, 0, tzinfo=timezone.utc))
        self.assertEqual(post["author"], "Grace Engineer")
        self.assertEqual(post["text"], "Long body about queues.")
        self.assertEqual(post["tags"], ["infrastructure"])
        self.assertEqual(updated_only["link"], "https://eng.example.com/posts/43")
        self.assertEqual(updated_only["published"], datetime(2026, 11, 19, 6, 15, tzinfo=timezone.utc))

    def test_rss1_rdf(self):
        (entry,) = parse_feed(fixture("rdf.xml"), "https://ai.example.net/rss")
        self.assertEqual(entry["link"], "https://ai.example.net/notes/7")
        self.assertEqual(entry["author"], "Alan Researcher")
        self.assertEqual(entry["published"], datetime(2026, 11, 20, 6, 0, tzinfo=timezone.utc))

    def test_bom_and_control_characters(self):
        body = (b"\xef\xbb\xbf<?xml version='1.0'?><rss><channel><item><title>Bad\x0bchar</title>"
                b"<link>https://x.example/1</link></item></channel></rss>")
        (entry,) = parse_feed(body, "https://x.example/feed")
        self.assertEqual(entry["title"], "Badchar")

    def test_non_feed_is_an_error(self):
        with self.assertRaises(FeedParseError):
            parse_feed(b"<html><body>Blocked</body></html>", "https://x.example/")
        with self.assertRaises(FeedParseError):
            parse_feed(b"<<<not xml", "https://x.example/")

    def test_entity_declarations_are_refused(self):
        bomb = (b'<?xml version="1.0"?><!DOCTYPE rss [<!ENTITY a "aaaaaaaaaa">'
                b'<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]><rss><channel><item>'
                b"<title>&b;</title><link>https://x.example/1</link></item></channel></rss>")
        with self.assertRaises(FeedParseError):
            parse_feed(bomb, "https://x.example/")


FEED = "https://security.example.org/feed/"
ATOM = "https://eng.example.com/atom.xml"


class RSSLaneTests(LaneTestCase):
    def config(self, *feeds):
        return only("rss", feeds=list(feeds) or [{"name": "Sec", "url": FEED, "category": "security"}])

    def test_items_window_and_normalisation(self):
        web = FakeWeb({FEED: Response(200, fixture("rss2.xml"))})
        result = self.run_collect(self.config(), web)
        self.assertEqual(result, {"rss": {"new": 2, "updated": 0, "seen": 2, "feed_errors": []}})
        patch, guid_only = sorted(self.items("rss"), key=lambda i: i.published_at)
        self.assertEqual((patch.source, patch.source_kind), ("rss", "rss"))
        self.assertEqual(patch.native_id, f"{FEED}|security-example-1001")
        self.assertEqual(patch.title, "R&D team patches CVE-2026-0001")
        self.assertEqual(patch.canonical_url, "https://security.example.org/2026/11/patch?id=7")
        self.assertEqual(patch.dedupe_key, patch.canonical_url)
        self.assertEqual(patch.text, "The full write-up.\nSecond paragraph.")
        self.assertEqual(patch.route, ["feed"])
        self.assertEqual(patch.status, "raw")
        self.assertEqual(patch.enrichment["metadata"]["feed_name"], "Sec")
        self.assertEqual(patch.provenance["fetch_method"], "rss")
        self.assertEqual(guid_only.text, "Escaped HTML body.")
        run = self.store._conn.execute("SELECT * FROM collection_runs").fetchone()
        self.assertEqual((run["source"], run["status"], run["items_new"]), ("rss", "ok", 2))

    def test_rerun_is_idempotent(self):
        web = FakeWeb({FEED: Response(200, fixture("rss2.xml"))})
        self.run_collect(self.config(), web)
        result = self.run_collect(self.config(), web)
        self.assertEqual(result["rss"]["new"], 0)
        self.assertEqual(result["rss"]["updated"], 2)
        self.assertEqual(len(self.rows("rss")), 2)

    def test_conditional_get_round_trip(self):
        def feed(url, headers):
            if headers.get("If-None-Match") == '"v1"':
                return Response(304)
            return Response(200, fixture("rss2.xml"), {"etag": '"v1"'})

        web = FakeWeb({FEED: feed})
        self.assertEqual(self.run_collect(self.config(), web)["rss"]["new"], 2)
        second = self.run_collect(self.config(), web)
        self.assertEqual(second["rss"], {"new": 0, "updated": 0, "seen": 0, "feed_errors": []})
        self.assertEqual(web.requests[1][1]["If-None-Match"], '"v1"')

    def test_validators_not_saved_when_items_were_not_stored(self):
        web = FakeWeb({FEED: Response(200, fixture("rss2.xml"), {"etag": '"v1"'})})
        with mock.patch.object(self.store, "upsert_many", side_effect=RuntimeError("disk full")):
            result = self.run_collect(self.config(), web)
        self.assertIn("disk full", result["rss"]["error"])
        self.assertFalse(self.state.exists())
        self.run_collect(self.config(), web)
        self.assertNotIn("If-None-Match", web.requests[-1][1])

    def test_validators_not_saved_for_unparseable_feed(self):
        web = FakeWeb({FEED: Response(200, b"<html>maintenance</html>", {"etag": '"bad"'}),
                       ATOM: Response(200, fixture("atom.xml"))})
        result = self.run_collect(
            self.config({"name": "Sec", "url": FEED}, {"name": "Eng", "url": ATOM}), web)
        self.assertEqual(len(result["rss"]["feed_errors"]), 1)
        saved = json.loads(self.state.read_text())["validators"] if self.state.exists() else {}
        self.assertNotIn(FEED, saved)

    def test_one_broken_feed_does_not_sink_the_lane(self):
        web = FakeWeb({FEED: Response(500), ATOM: Response(200, fixture("atom.xml"))})
        result = self.run_collect(
            self.config({"name": "Sec", "url": FEED}, {"name": "Eng", "url": ATOM}), web)
        self.assertEqual(result["rss"]["new"], 2)
        self.assertEqual(result["rss"]["feed_errors"], ["Sec: HTTP 500"])
        self.assertEqual(self.sleeps, [1])  # one retry with backoff before giving up

    def test_whole_lane_failure_is_isolated_from_other_lanes(self):
        raw = self.config({"name": "Sec", "url": FEED})
        raw["hackernews"] = {"enabled": True, "top_comments": 0}
        web = FakeWeb({FEED: Response(404), **hn_routes()})
        result = self.run_collect(raw, web)
        self.assertEqual(result["rss"], {"error": "Sec: HTTP 404"})
        self.assertEqual(result["hackernews"]["new"], 2)
        statuses = dict(self.store._conn.execute("SELECT source, status FROM collection_runs"))
        self.assertEqual(statuses, {"rss": "error", "hackernews": "ok"})

    def test_linkless_guid_and_echoed_token_do_not_leak_into_store_or_state(self):
        secret_url = "https://private.example/feed?token=${FEED_TOKEN}"
        expanded = "https://private.example/feed?token=s3cret"
        body = (
            b"<rss><channel><item><guid isPermaLink='false'>opaque-id</guid>"
            b"<pubDate>Fri, 20 Nov 2026 08:00:00 GMT</pubDate>"
            b"<description>Feed moved from https://private.example/feed?token=s3cret</description>"
            b"</item></channel></rss>"
        )
        web = FakeWeb({expanded: Response(200, body, {"etag": '"echo-s3cret"'})})
        with mock.patch.dict(os.environ, {"FEED_TOKEN": "s3cret"}):
            result = self.run_collect(self.config({"name": "Private", "url": secret_url}), web)
        self.assertEqual(result["rss"]["new"], 1)
        self.assertEqual(web.urls(), [expanded])
        (row,) = self.rows("rss")
        self.assertEqual(row["url"], secret_url)
        self.assertNotIn("s3cret", repr(tuple(row)))
        self.assertNotIn("s3cret", self.state.read_text())

    def test_only_feed_prefixed_variables_are_expanded(self):
        url = "https://private.example/feed?k=${OPENROUTER_API_KEY}&t=${FEED_TOKEN}"
        web = FakeWeb({})
        env = {"OPENROUTER_API_KEY": "sk-model-key", "FEED_TOKEN": "s3cret"}
        with mock.patch.dict(os.environ, env):
            self.run_collect(self.config({"name": "Private", "url": url}), web)
        self.assertEqual(web.urls(), ["https://private.example/feed?k=${OPENROUTER_API_KEY}&t=s3cret"])

    def test_non_web_entry_links_are_not_stored(self):
        body = (b"<rss><channel><item><guid>g1</guid><link>javascript:alert(1)</link>"
                b"<title>Script link</title><pubDate>Fri, 20 Nov 2026 08:00:00 GMT</pubDate>"
                b"</item></channel></rss>")
        self.run_collect(self.config(), FakeWeb({FEED: Response(200, body)}))
        (item,) = self.items("rss")
        self.assertEqual(item.url, FEED)
        self.assertNotIn("javascript", repr(tuple(self.rows("rss")[0])))

    def test_transport_error_does_not_reveal_expanded_feed_url(self):
        secret_url = "https://private.example/feed?token=${FEED_TOKEN}"
        expanded = "https://private.example/feed?token=s3cret"

        def fail(url, headers):
            raise OSError(f"cannot connect to {url}")

        with mock.patch.dict(os.environ, {"FEED_TOKEN": "s3cret"}), self.assertLogs() as logs:
            result = self.run_collect(self.config({"url": secret_url}), FakeWeb({expanded: fail}))
        self.assertIn("cannot connect", result["rss"]["error"])
        self.assertNotIn("s3cret", result["rss"]["error"])
        self.assertNotIn("s3cret", "\n".join(logs.output))
        run = self.store._conn.execute("SELECT error FROM collection_runs").fetchone()
        self.assertNotIn("s3cret", run["error"])

    def test_duplicate_entries_in_one_feed_are_stored_once(self):
        body = (b"<rss><channel>"
                + b"<item><guid>same</guid><link>https://d.example/a</link>"
                  b"<pubDate>Fri, 20 Nov 2026 08:00:00 GMT</pubDate></item>" * 2
                + b"</channel></rss>")
        web = FakeWeb({FEED: Response(200, body)})
        result = self.run_collect(self.config(), web)
        self.assertEqual((result["rss"]["new"], result["rss"]["seen"]), (1, 1))


# --- Hacker News ---------------------------------------------------------------------------


class HackerNewsLaneTests(LaneTestCase):
    def test_stories_with_comments(self):
        web = FakeWeb(hn_routes())
        result = self.run_collect(only("hackernews", min_score=150, max_items=30, top_comments=3), web)
        self.assertEqual(result["hackernews"]["new"], 2)
        query = parse_qs(urlsplit(web.urls(ALGOLIA)[0]).query)
        self.assertEqual(query["tags"], ["story"])
        since = int(datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc).timestamp())
        self.assertEqual(query["numericFilters"], [f"created_at_i>{since},points>=150"])
        self.assertEqual(query["hitsPerPage"], ["30"])

        show, ask = self.items("hackernews")
        self.assertEqual(show.native_id, "45000001")
        self.assertEqual(show.canonical_url, "https://reader.example.dev/")
        self.assertIn("[reader1]: Nice & small.", show.text)
        self.assertIn("Second paragraph.", show.text)
        self.assertIn("[reader3]: Does it do ETags?", show.text)
        self.assertEqual(show.enrichment["metadata"]["score"], 412)
        self.assertEqual(show.enrichment["metadata"]["comment_count"], 2)
        self.assertEqual(ask.url, "https://news.ycombinator.com/item?id=45000002")
        self.assertEqual(ask.text, "I follow too many feeds & lists.")
        self.assertNotIn(FIREBASE + "45000002.json", web.urls())  # no comments, no request

    def test_concurrent_comments_keep_story_and_rank_order(self):
        hits = [{"objectID": str(1000 + n), "title": f"Story {n}", "url": f"https://s.example/{n}",
                 "points": 500, "num_comments": 2, "created_at_i": 1795161600} for n in range(12)]
        threads = set()

        def item(url, headers):
            threads.add(threading.get_ident())
            n = int(url.rsplit("/", 1)[-1].removesuffix(".json"))
            if n < 2000:  # story: two kids; later stories answer faster than earlier ones
                time.sleep((1012 - n) * 0.002)
                return Response(200, json.dumps({"kids": [n * 10 + 2000, n * 10 + 2001]}).encode())
            return Response(200, json.dumps({"by": f"u{n}", "text": f"c{n}"}).encode())

        web = FakeWeb({ALGOLIA + "?": Response(200, json.dumps({"hits": hits}).encode()),
                       FIREBASE: item})
        self.run_collect(only("hackernews", top_comments=2), web)
        items = sorted(self.items("hackernews"), key=lambda i: i.native_id)
        self.assertEqual(len(items), 12)
        for n, it in enumerate(items):
            sid = 1000 + n
            self.assertTrue(it.text.endswith(
                f"[u{sid * 10 + 2000}]: c{sid * 10 + 2000}\n\n[u{sid * 10 + 2001}]: c{sid * 10 + 2001}"))
        self.assertGreater(len(threads), 1)

    def test_comment_failure_keeps_story(self):
        web = FakeWeb({ALGOLIA + "?": Response(200, fixture("hn_search.json")),
                       FIREBASE: Response(404)})
        result = self.run_collect(only("hackernews"), web)
        self.assertEqual(result["hackernews"]["new"], 2)
        self.assertEqual(result["hackernews"]["feed_errors"], [])
        self.assertNotIn("Top comments", self.items("hackernews")[0].text or "")


# --- GitHub --------------------------------------------------------------------------------


class GitHubLaneTests(LaneTestCase):
    def test_releases_and_merged_pulls(self):
        web = FakeWeb({RELEASES: Response(200, fixture("github_releases.json")),
                       PULLS: Response(200, fixture("github_pulls.json"))})
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": ""}):
            result = self.run_collect(
                only("github", repos=[{"repo": "example/tool", "merged_pulls": True}]), web)
        self.assertEqual(result["github"]["new"], 2)
        pull, release = self.items("github")
        self.assertEqual(release.native_id, "example/tool:release:9001")
        self.assertEqual(release.title, "example/tool released Version 2.1 (v2.1.0)")
        self.assertEqual(release.author, "maintainer")
        self.assertIn("fixed <config> parsing", release.text)  # not an HTML element: kept
        self.assertEqual(pull.title, "example/tool merged #512: Add retry with backoff")
        self.assertEqual(pull.enrichment["metadata"]["labels"], ["enhancement"])
        headers = web.requests[0][1]
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["Accept"], "application/vnd.github+json")

    def test_token_and_not_modified(self):
        web = FakeWeb({RELEASES: Response(304)})
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_test"}):
            result = self.run_collect(only("github", repos=[{"repo": "example/tool"}]), web)
        self.assertEqual(result["github"]["new"], 0)
        self.assertEqual(web.requests[0][1]["Authorization"], "Bearer ghp_test")
        self.assertEqual(web.urls(), [RELEASES])  # merged pulls are opt-in


# --- Telegram ------------------------------------------------------------------------------


class TelegramLaneTests(LaneTestCase):
    def test_parse_channel(self):
        messages = parse_channel(fixture("telegram_channel.html").decode())
        self.assertEqual([m["msg_id"] for m in messages], ["100", "101", "103"])  # 102: photo only
        self.assertEqual(
            messages[1]["text"],
            "Patch now: critical bug in a library\nDetails: news.example.com\n\n"
            "Literal <div> in prose stays.",
        )

    def test_items(self):
        web = FakeWeb({"https://t.me/s/examplechan": Response(200, fixture("telegram_channel.html"))})
        result = self.run_collect(only("telegram", channels=[{"channel": "examplechan"}]), web)
        self.assertEqual(result["telegram"]["new"], 2)  # 100 is outside the window
        post, link_only = self.items("telegram")
        self.assertEqual(post.url, "https://t.me/examplechan/101")
        self.assertEqual(post.canonical_url, "https://news.example.com/story")
        self.assertEqual(post.title, "Patch now: critical bug in a library Details: news.example.com")
        self.assertIn("Literal <div> in prose stays.", post.text)
        self.assertNotIn("Quoted earlier post", post.text)
        self.assertEqual(link_only.canonical_url, "https://t.me/examplechan/103")

    def test_max_items_keeps_newest(self):
        web = FakeWeb({"https://t.me/s/examplechan": Response(200, fixture("telegram_channel.html"))})
        self.run_collect(only("telegram", channels=[{"channel": "examplechan", "max_items": 1}]), web)
        self.assertEqual([r["native_id"] for r in self.rows("telegram")], ["examplechan/103"])

    def test_make_title(self):
        self.assertEqual(make_title("Short\n\nrest"), "Short")
        sentence = "A patched release of the runtime is out today. " + "More detail follows here " * 6
        self.assertEqual(make_title(sentence), "A patched release of the runtime is out today.")
        self.assertEqual(make_title("长" * 40 + "。" + "字" * 80), "长" * 40 + "。")
        words = make_title("word " * 40)
        self.assertTrue(words.endswith("word…"))
        self.assertLessEqual(len(words), 100)
        self.assertEqual(make_title("x" * 200), "x" * 99 + "…")


# --- cross-lane dedupe, config --------------------------------------------------------------


class CrossLaneTests(LaneTestCase):
    def test_same_article_shares_dedupe_key_across_lanes(self):
        body = (b"<rss><channel><item><title>Reader</title>"
                b"<link>https://reader.example.dev/?utm_medium=rss#top</link>"
                b"<pubDate>Fri, 20 Nov 2026 07:00:00 GMT</pubDate></item></channel></rss>")
        raw = only("rss", feeds=[{"url": FEED}])
        raw["hackernews"] = {"enabled": True, "top_comments": 0}
        self.run_collect(raw, FakeWeb({FEED: Response(200, body), **hn_routes()}))
        keys = self.store._conn.execute(
            "SELECT source FROM items WHERE dedupe_key = 'https://reader.example.dev/'"
        ).fetchall()
        self.assertEqual(sorted(r["source"] for r in keys), ["hackernews", "rss"])

    def test_disabled_lanes_are_not_reported(self):
        result = self.run_collect(only("rss", feeds=[]), FakeWeb({}))
        self.assertEqual(result, {"rss": {"new": 0, "updated": 0, "seen": 0, "feed_errors": []}})

    def test_widening_the_window_refetches_all_conditional_lanes(self):
        telegram = "https://t.me/s/examplechan"
        config = only("rss", feeds=[{"url": FEED}])
        config["github"] = {"enabled": True, "repos": [{"repo": "example/tool"}]}
        config["telegram"] = {"enabled": True, "channels": [{"channel": "examplechan"}]}
        fixtures = {FEED: "rss2.xml", RELEASES: "github_releases.json",
                    telegram: "telegram_channel.html"}

        def respond(url, headers):
            if "If-None-Match" in headers or "If-Modified-Since" in headers:
                return Response(304)
            return Response(200, fixture(fixtures[url]), {
                "etag": '"unchanged"', "last-modified": "Fri, 20 Nov 2026 09:00:00 GMT",
            })

        web = FakeWeb(dict.fromkeys(fixtures, respond))
        first = self.run_collect(config, web)
        self.assertEqual({lane: r["new"] for lane, r in first.items()},
                         {"rss": 2, "github": 1, "telegram": 2})
        second = self.run_collect(config, web, since_hours=24)
        self.assertTrue(all(r["seen"] == 0 for r in second.values()))
        for _, headers in web.requests[3:6]:
            self.assertIn("If-None-Match", headers)
            self.assertIn("If-Modified-Since", headers)

        # The 304 at 24h did not narrow the saved coverage from the original 48h.
        third = self.run_collect(config, web, since_hours=48)
        self.assertTrue(all(r["seen"] == 0 for r in third.values()))
        wider = self.run_collect(config, web, since_hours=24 * 100)
        self.assertEqual({lane: r["new"] for lane, r in wider.items()},
                         {"rss": 1, "github": 1, "telegram": 1})
        for _, headers in web.requests[-3:]:
            self.assertNotIn("If-None-Match", headers)
            self.assertNotIn("If-Modified-Since", headers)


class ConfigTests(unittest.TestCase):
    def test_falls_back_to_example_then_prefers_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "sources.json"
            with mock.patch.object(sources, "CONFIG_PATH", local):
                example = load_config()
                self.assertTrue(example["rss"]["feeds"])
                self.assertEqual(enabled_lanes(example), {"rss", "hackernews", "github"})
                local.write_text(json.dumps({"hackernews": {"min_score": 500}}))
                cfg = load_config()
        self.assertEqual(cfg["hackernews"]["min_score"], 500)
        self.assertEqual(cfg["hackernews"]["top_comments"], 3)  # default merged in
        self.assertEqual(cfg["rss"]["feeds"], [])

    def test_example_file_is_the_committed_fallback(self):
        self.assertEqual(sources.EXAMPLE_CONFIG_PATH.name, "sources.example.json")
        self.assertTrue(sources.EXAMPLE_CONFIG_PATH.exists())
        self.assertEqual(sources.CONFIG_PATH.parent, sources.EXAMPLE_CONFIG_PATH.parent)

    def test_optional_security_feeds_merge_into_the_default_set(self):
        base = json.loads(sources.EXAMPLE_CONFIG_PATH.read_text())
        addon_path = sources.EXAMPLE_CONFIG_PATH.with_name("sources.security.example.json")
        addon = load_config(addon_path)["rss"]["feeds"]
        base_urls = {feed["url"] for feed in base["rss"]["feeds"]}
        self.assertTrue(addon and base_urls.isdisjoint(feed["url"] for feed in addon))
        base["rss"]["feeds"].extend(addon)
        merged = normalize_config(base)["rss"]["feeds"]
        self.assertEqual(len(merged), len(base_urls) + len(addon))

    def test_validation(self):
        normalize_config({"_comment": "ignored", "rss": {"_note": "ignored"}})
        bad = [
            {"rsss": {}},
            {"hackernews": {"min_scor": 1}},
            {"rss": {"feeds": [{"name": "no url"}]}},
            {"github": {"repos": [{"repo": "not a repo"}]}},
            {"telegram": {"channels": [{"channel": "https://t.me/x"}]}},
            {"telegram": {"channels": [{"channel": "ab"}]}},
            {"ossinsight": {}},
            {"rss": []},
            {"rss": {"feeds": [{"url": "file:///etc/passwd"}]}},
            {"rss": {"feeds": [{"url": "ftp://example.com/feed"}]}},
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(SourcesConfigError):
                normalize_config(raw)

    def test_invalid_numeric_values_are_rejected_during_load(self):
        cases = [
            ("http.timeout_seconds", {"http": {"timeout_seconds": "oops"}}),
            ("http.timeout_seconds", {"http": {"timeout_seconds": 0}}),
            ("http.max_bytes", {"http": {"max_bytes": 0}}),
            ("http.retries", {"http": {"retries": True}}),
            ("http.retries", {"http": {"retries": 11}}),
            ("http.backoff_seconds", {"http": {"backoff_seconds": float("nan")}}),
            ("http.max_retry_wait_seconds", {"http": {"max_retry_wait_seconds": -1}}),
            ("hackernews.min_score", {"hackernews": {"min_score": -1}}),
            ("hackernews.max_items", {"hackernews": {"max_items": 1001}}),
            ("hackernews.top_comments", {"hackernews": {"top_comments": 1.5}}),
            ("telegram.channels[].max_items",
             {"telegram": {"channels": [{"channel": "examplechan", "max_items": 0}]}}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sources.json"
            for key, raw in cases:
                with self.subTest(raw=raw):
                    path.write_text(json.dumps(raw))
                    with self.assertRaises(SourcesConfigError) as error:
                        load_config(path)
                    self.assertIn(key, str(error.exception))

    def test_invalid_json_names_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sources.json"
            path.write_text("{nope")
            with self.assertRaisesRegex(SourcesConfigError, "sources.json"):
                load_config(path)

    def test_state_file_sits_next_to_the_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ItemStore(Path(tmp) / "intel.sqlite3")
            self.assertEqual(sources.default_state_path(store), Path(tmp) / "sources-http.json")
        self.assertIsNone(sources.default_state_path(ItemStore(":memory:")))


if __name__ == "__main__":
    unittest.main()
