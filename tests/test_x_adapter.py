"""Tests for the X adapter: tweet -> IntelItem mapping, fetch wiring, dedupe, daily cap.

Network (xurl, enrichment) is patched out; these test the pure mapping + control flow.

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import os
import tempfile
import types
import unittest
from unittest import mock

from intel.adapters import x as xmod
from intel.adapters.x import map_tweet, XBookmarksAdapter, XFollowingAdapter
from intel.store import ItemStore

USERS = {"1000000000000000099": {"id": "1000000000000000099", "name": "Example Author", "username": "example_author"}}


def _env_without(*names):
    """Patch env while removing selected knobs, without clearing unrelated process env."""
    return mock.patch.dict(
        os.environ,
        {k: v for k, v in os.environ.items() if k not in set(names)},
        clear=True,
    )

# Trimmed bookmarks payload in the shape xurl returns (synthetic ids and text).
PAYLOAD = {
    "data": [
        {
            "id": "1000000000000000001",
            "text": "https://t.co/exampleA1",
            "article": {"title": "An Agent Harness Deep Dive"},
            "author_id": "1000000000000000099",
            "created_at": "2026-06-09T12:31:48.000Z",
            "entities": {"urls": [{"url": "https://t.co/exampleA1", "expanded_url": "https://example.com/post", "unwound_url": "https://example.com/post"}]},
            "public_metrics": {"like_count": 230},
        },
        {
            "id": "1000000000000000002",
            "text": "pro tip ... https://t.co/exampleB2",
            "note_tweet": {"text": "the long form pro tip about agents"},
            "author_id": "1000000000000000099",
            "created_at": "2026-06-15T12:26:00.000Z",
            "referenced_tweets": [{"type": "quoted", "id": "1000000000000000001"}],
            "entities": {"urls": [{"url": "https://t.co/exampleB2", "expanded_url": "https://twitter.com/x/status/1000000000000000001"}]},
        },
    ],
    "includes": {
        "users": list(USERS.values()),
        "tweets": [{"id": "1000000000000000001", "text": "the quoted root", "author_id": "1000000000000000099"}],
    },
    "meta": {"result_count": 2},
}


def _single_tweet_payload(index=0):
    return {**PAYLOAD, "data": [dict(PAYLOAD["data"][index])], "meta": {"result_count": 1}}


def _old_scraped_item(*, source, source_kind, route, index=0):
    item = map_tweet(PAYLOAD["data"][index], USERS, source=source, source_kind=source_kind, route=route)
    item.status = "enriched"
    item.enrichment["scraped"] = True
    item.enrichment.pop("scrape_limits", None)
    return item


class MapTweetTests(unittest.TestCase):
    def test_core_mapping(self):
        it = map_tweet(PAYLOAD["data"][1], USERS, source="x-bookmark", source_kind="x_bookmark", route=["x_bookmarks"])
        self.assertEqual(it.source, "x-bookmark")
        self.assertEqual(it.native_id, "1000000000000000002")
        self.assertEqual(it.author, "@example_author")
        self.assertEqual(it.url, "https://x.com/example_author/status/1000000000000000002")
        self.assertEqual(it.text, "the long form pro tip about agents")  # note_tweet wins
        self.assertEqual(it.published_at.year, 2026)
        self.assertEqual(it.route, ["x_bookmarks"])
        self.assertEqual(it.provenance["fetch_method"], "xurl")

    def test_title_from_article_tweet(self):
        it = map_tweet(PAYLOAD["data"][0], USERS, source="x-bookmark", source_kind="x_bookmark", route=["x_bookmarks"])
        self.assertIn("An Agent Harness Deep Dive", it.text)

    def test_map_tweet_includes_native_article_body(self):
        t = {"id": "9", "author_id": "1000000000000000099", "text": "read my piece",
             "article": {"title": "Deep Dive", "plain_text": "the full article text here"}}
        it = map_tweet(t, USERS, source="x-bookmark", source_kind="x_bookmark", route=["x_bookmarks"])
        self.assertIn("the full article text here", it.text)  # body, not just the title, reaches the item

    def test_missing_id_returns_none(self):
        self.assertIsNone(map_tweet({"author_id": "x"}, USERS, source="x-bookmark", source_kind="x_bookmark", route=[]))

    def test_unknown_author_falls_back(self):
        it = map_tweet({"id": "9", "text": "hi", "author_id": "nope"}, {}, source="x-bookmark", source_kind="x_bookmark", route=[])
        self.assertEqual(it.url, "https://x.com/i/status/9")
        self.assertIsNone(it.author)


class AdapterTests(unittest.TestCase):
    def test_fetch_maps_and_collects(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD):
            adapter = XBookmarksAdapter(store, user_id="123", do_enrich=False)
            new, updated = adapter.collect()
        self.assertEqual((new, updated), (2, 0))
        items = store.list_items(source="x-bookmark")
        self.assertEqual(len(items), 2)
        self.assertTrue(all(i.source_kind == "x_bookmark" for i in items))

    def test_reingest_is_idempotent(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD):
            XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()
            new2, updated2 = XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()
        self.assertEqual((new2, updated2), (0, 2))
        self.assertEqual(store.count_items(), 2)

    def test_enrichment_skipped_for_already_enriched(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        calls = []
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD), \
             mock.patch.object(xmod.x_enrich, "enrich_item", side_effect=lambda *a, **k: calls.append(a[0].native_id) or a[0].__setattr__("status", "enriched")):
            XBookmarksAdapter(store, user_id="123", do_enrich=True, do_scrape=False).collect()
            self.assertEqual(len(calls), 2)  # both enriched on first pass
            calls.clear()
            XBookmarksAdapter(store, user_id="123", do_enrich=True, do_scrape=False).collect()
            self.assertEqual(calls, [])      # none re-enriched on second pass

    def test_daily_cap_blocks_fetch(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD) as runner:
            XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()  # 2 items today
            runner.reset_mock()
            # cap of 2 already reached -> fetch must be skipped entirely
            XBookmarksAdapter(store, user_id="123", do_enrich=False, daily_cap=2).collect()
            runner.assert_not_called()

    def test_bookmark_enrichment_uses_deep_read_article_defaults(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        calls = []
        without_deep_read_env = _env_without(
            "X_BOOKMARK_MAX_ARTICLES",
            "X_BOOKMARK_ARTICLE_MAX_CHARS",
            "X_MAX_ARTICLES",
            "X_ARTICLE_MAX_CHARS",
        )
        with without_deep_read_env, \
             mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD), \
             mock.patch.object(xmod, "fetch_save_thread", return_value=None), \
             mock.patch.object(xmod.x_enrich, "enrich_item", side_effect=lambda *a, **k: calls.append(k) or a[0].__setattr__("status", "enriched")):
            XBookmarksAdapter(store, user_id="123", do_enrich=True, do_scrape=True).collect()
        self.assertTrue(calls)
        self.assertTrue(all(c["max_articles"] == 10 for c in calls))
        self.assertTrue(all(c["article_max_chars"] == 40000 for c in calls))

    def test_nonbookmark_enrichment_keeps_conservative_article_defaults(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        calls = []
        without_deep_read_env = _env_without(
            "X_BOOKMARK_MAX_ARTICLES",
            "X_BOOKMARK_ARTICLE_MAX_CHARS",
            "X_MAX_ARTICLES",
            "X_ARTICLE_MAX_CHARS",
        )
        with without_deep_read_env, \
             mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD), \
             mock.patch.object(xmod.x_enrich, "enrich_item", side_effect=lambda *a, **k: calls.append(k) or a[0].__setattr__("status", "enriched")):
            XFollowingAdapter(store, user_id="123", do_enrich=True, do_scrape=True).collect()
        self.assertTrue(calls)
        self.assertTrue(all(c["max_articles"] == 2 for c in calls))
        self.assertTrue(all(c["article_max_chars"] == 4000 for c in calls))

    def test_old_bookmark_without_scrape_limits_reenriches_for_deep_read_budget(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        old = _old_scraped_item(
            source="x-bookmark",
            source_kind="x_bookmark",
            route=["x_bookmarks"],
        )
        store.upsert_item(old)
        calls = []
        without_deep_read_env = _env_without(
            "X_BOOKMARK_MAX_ARTICLES",
            "X_BOOKMARK_ARTICLE_MAX_CHARS",
            "X_MAX_ARTICLES",
            "X_ARTICLE_MAX_CHARS",
        )

        def fake_enrich(item, *args, **kwargs):
            calls.append((item.native_id, kwargs["max_articles"], kwargs["article_max_chars"]))
            item.status = "enriched"
            item.enrichment["scraped"] = True
            item.enrichment["scrape_limits"] = {
                "max_articles": kwargs["max_articles"],
                "article_max_chars": kwargs["article_max_chars"],
            }

        with without_deep_read_env, \
             mock.patch.object(xmod, "run_xurl", return_value=_single_tweet_payload()), \
             mock.patch.object(xmod, "fetch_save_thread", return_value=None), \
             mock.patch.object(xmod.x_enrich, "enrich_item", side_effect=fake_enrich):
            XBookmarksAdapter(store, user_id="123", do_enrich=True, do_scrape=True).collect()

        self.assertEqual(calls, [(old.native_id, 10, 40000)])
        self.assertEqual(store.get_item(old.id).enrichment["scrape_limits"], {
            "max_articles": 10,
            "article_max_chars": 40000,
        })

    def test_old_following_without_scrape_limits_does_not_reenrich(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        old = _old_scraped_item(
            source="x-following",
            source_kind="x_following",
            route=["x_following"],
        )
        store.upsert_item(old)

        with mock.patch.object(xmod, "run_xurl", return_value=_single_tweet_payload()), \
             mock.patch.object(xmod.x_enrich, "enrich_item") as enrich:
            XFollowingAdapter(store, user_id="123", do_enrich=True, do_scrape=True).collect()

        enrich.assert_not_called()
        self.assertTrue(store.get_item(old.id).enrichment["scraped"])
        self.assertNotIn("scrape_limits", store.get_item(old.id).enrichment)


class CostControlTests(unittest.TestCase):
    """The X-API cost cuts: every one guards a real $ leak, so assert the exact URL
    billed and the paging stop condition."""

    def test_following_injects_since_id_after_first_run(self):
        from intel.adapters.x import XFollowingAdapter
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD) as runner:
            XFollowingAdapter(store, user_id="123", do_enrich=False).collect()
            first_url = runner.call_args_list[0].args[0]
            self.assertNotIn("since_id", first_url)      # empty store -> full page
            runner.reset_mock()
            XFollowingAdapter(store, user_id="123", do_enrich=False).collect()
            second_url = runner.call_args_list[0].args[0]
            # newest stored native_id is the larger of the two ids -> only newer posts billed
            self.assertIn("since_id=1000000000000000002", second_url)

    def test_max_native_id_compares_numerically(self):
        # lexical max of these ids is "999...", numeric max is the 19-digit one — must pick numeric
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD):
            XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()
        self.assertEqual(store.max_native_id("x-bookmark"), "1000000000000000002")
        self.assertIsNone(store.max_native_id("x-following"))  # empty lane

    def test_bookmarks_adaptive_stops_on_overlap(self):
        # page 1 all-new -> pages again; page 2 overlaps a stored id -> must STOP (no page 3).
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        seen = {"data": [dict(PAYLOAD["data"][0])], "meta": {"result_count": 1}}  # already stored below
        fresh = {"data": [dict(PAYLOAD["data"][1])], "meta": {"result_count": 1, "next_token": "T1"}}
        overlap_page = {"data": [dict(PAYLOAD["data"][0])], "meta": {"result_count": 1, "next_token": "T2"}}
        with mock.patch.object(xmod, "run_xurl", return_value=seen):
            XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()  # store id ...001
        pages = [fresh, overlap_page, {"data": [], "meta": {}}]
        with mock.patch.dict(os.environ, {"X_BOOKMARKS_PAGE": "1"}), \
             mock.patch.object(xmod, "run_xurl", side_effect=pages) as runner:
            XBookmarksAdapter(store, user_id="123", do_enrich=False).collect()
        # fetched exactly 2 pages (fresh + overlap) then stopped — page 3 (T2) never requested
        self.assertEqual(runner.call_count, 2)
        self.assertIn("pagination_token=T1", runner.call_args_list[1].args[0])


class XListAdapterTests(unittest.TestCase):
    """xurl-transport behaviour. Provider is PINNED per-test: with a TWITTERAPI_IO_KEY in the
    ambient environment these would otherwise select the gateway, bypass the patched run_xurl and
    silently assert on zero items. Tests must not inherit the operator's env."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"X_LIST_PROVIDER": "xurl"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_reads_list_endpoint_without_user_lookup(self):
        from intel.adapters.x import XListAdapter
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        urls = []
        def fake(path, *a, **k):
            urls.append(path)
            return PAYLOAD
        # resolve_user_id would cost a User read; a list lane must never call it.
        with mock.patch.object(xmod, "run_xurl", side_effect=fake), \
             mock.patch.object(xmod, "resolve_user_id", side_effect=AssertionError("must not resolve user")):
            new, _ = XListAdapter(
                store,
                list_id="1734567890",
                label="founder",
                do_enrich=False,
            ).collect()
        self.assertEqual(new, 2)
        self.assertIn("/2/lists/1734567890/tweets", urls[0])
        items = store.list_items(source="x-list:1734567890")
        self.assertEqual(len(items), 2)
        self.assertTrue(all(i.source_kind == "x_list" for i in items))
        self.assertTrue(
            all(
                i.provenance["list_id"] == "1734567890"
                and i.provenance["list_label"] == "founder"
                for i in items
            )
        )

    def test_per_list_source_isolates_dedup(self):
        # two different lists holding the same tweet id are distinct items (per-list source)
        from intel.adapters.x import XListAdapter
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD):
            XListAdapter(store, list_id="111", do_enrich=False).collect()
            XListAdapter(store, list_id="222", do_enrich=False).collect()
        self.assertEqual(store.count_items(), 4)  # 2 tweets x 2 lists, not merged

    def test_global_daily_count_spans_all_lists(self):
        from intel.adapters.x import _midnight_utc_iso
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with mock.patch.object(xmod, "run_xurl", return_value=PAYLOAD):
            from intel.adapters.x import XListAdapter
            XListAdapter(store, list_id="111", do_enrich=False).collect()  # 2 items
            XListAdapter(store, list_id="222", do_enrich=False).collect()  # 2 more
        # global count sees all x_list sources together (backs the shared daily cap)
        self.assertEqual(store.items_seen_since_kind("x_list", _midnight_utc_iso()), 4)
        self.assertEqual(store.items_seen_since_kind("x_bookmark", _midnight_utc_iso()), 0)


class PlanListBudgetTests(unittest.TestCase):
    """The global weighted split: one total budget shared across lists, not a cap per list."""

    def test_weight_gives_bigger_share_and_order(self):
        from intel.adapters.x import plan_list_budget
        specs = [("A", "a", 1.0), ("B", "b", 3.0)]  # total weight 4, run_cap 40
        plan = plan_list_budget(specs, run_cap=40, day_seen=0, day_cap=100)
        # heaviest first; B gets 3/4 of 40 = 30, A gets 1/4 = 10
        self.assertEqual(plan[0], ("B", "b", 30))
        self.assertEqual(plan[1], ("A", "a", 10))
        self.assertLessEqual(sum(a for _, _, a in plan), 40)

    def test_run_cap_bounds_total(self):
        from intel.adapters.x import plan_list_budget
        specs = [(str(i), None, 1.0) for i in range(8)]
        plan = plan_list_budget(specs, run_cap=50, day_seen=0, day_cap=100)
        self.assertLessEqual(sum(a for _, _, a in plan), 50)  # never exceeds the run cap
        self.assertTrue(all(a >= 1 for _, _, a in plan))

    def test_daily_cap_shrinks_then_blocks(self):
        from intel.adapters.x import plan_list_budget
        specs = [("A", None, 1.0), ("B", None, 1.0)]
        # only 8 of the day's 100 left -> total alloc clamped to 8
        self.assertLessEqual(sum(a for _, _, a in plan_list_budget(specs, run_cap=50, day_seen=92, day_cap=100)), 8)
        # fully spent -> nothing scheduled
        self.assertEqual(plan_list_budget(specs, run_cap=50, day_seen=100, day_cap=100), [])

    def test_three_runs_share_one_daily_budget(self):
        from intel.adapters.x import plan_list_budget

        specs = [("A", "research", 1.0)]
        seen, allocations = 0, []
        for _ in range(3):
            alloc = sum(a for _, _, a in plan_list_budget(
                specs, run_cap=720, day_seen=seen, day_cap=1440))
            allocations.append(alloc)
            seen += alloc
        self.assertEqual(allocations, [720, 720, 0])

    def test_saturation_boundary_and_whole_page_overshoot(self):
        from intel.adapters.x import list_saturation_warning

        self.assertIsNone(list_saturation_warning("research", new=9, alloc=10))
        self.assertIsNone(list_saturation_warning("research", new=0, alloc=0))
        warning = list_saturation_warning("research", new=10, alloc=10)
        self.assertIsNotNone(warning)
        self.assertIn("research", warning)
        self.assertIsNotNone(list_saturation_warning(None, new=12, alloc=10))
        self.assertIsNotNone(list_saturation_warning("research", new=0, alloc=10, pending=True))


class RunXurlErrorTests(unittest.TestCase):
    """xurl writes its API error body (e.g. a 401) to stdout, not stderr — surface it."""

    @staticmethod
    def _proc(returncode, stdout="", stderr=""):
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def test_surfaces_stdout_error_body_and_auth_hint(self):
        proc = self._proc(1, stdout='{"title":"Unauthorized","status":401,"detail":"Unauthorized"}')
        with mock.patch.object(xmod.subprocess, "run", return_value=proc):
            with self.assertRaises(RuntimeError) as ctx:
                xmod.run_xurl("/2/users/me")
        msg = str(ctx.exception)
        self.assertIn("401", msg)            # the real cause is now legible, not empty
        self.assertIn("auth", msg.lower())   # actionable hint on an auth failure

    def test_prefers_stderr_when_present(self):
        proc = self._proc(2, stdout="ignored stdout", stderr="boom from stderr")
        with mock.patch.object(xmod.subprocess, "run", return_value=proc):
            with self.assertRaises(RuntimeError) as ctx:
                xmod.run_xurl("/x")
        self.assertIn("boom from stderr", str(ctx.exception))


class BackupCredentialsTests(unittest.TestCase):
    def test_copies_nonempty_source(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, ".xurl"), os.path.join(d, ".xurl.bak")
            with open(src, "w") as f:
                f.write("creds")
            self.assertTrue(xmod.backup_credentials(src, dst))
            with open(dst) as f:
                self.assertEqual(f.read(), "creds")

    def test_noop_when_source_empty(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, ".xurl"), os.path.join(d, ".xurl.bak")
            open(src, "w").close()  # 0 bytes -> must not clobber a good backup
            self.assertFalse(xmod.backup_credentials(src, dst))
            self.assertFalse(os.path.exists(dst))

    def test_noop_when_source_missing(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, ".xurl"), os.path.join(d, ".xurl.bak")
            self.assertFalse(xmod.backup_credentials(src, dst))

    def test_noop_when_identical(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, ".xurl"), os.path.join(d, ".xurl.bak")
            for p in (src, dst):
                with open(p, "w") as f:
                    f.write("same")
            self.assertFalse(xmod.backup_credentials(src, dst))


def _conversation_payload():
    """One bookmark that has replies, so it qualifies for a thread-context fetch."""
    tweet = {"id": "500", "text": "Here are the 7 steps", "author_id": "1000000000000000099",
             "conversation_id": "500", "created_at": "2026-11-17T15:06:47.000Z",
             "public_metrics": {"like_count": 9, "reply_count": 3}}
    return {"data": [tweet], "includes": {"users": list(USERS.values()), "tweets": []},
            "meta": {"result_count": 1}}


_THREAD = {"author_thread": [{"id": "501", "text": "1. Check the breaker", "created_at": None,
                              "position": "after"}],
           "replies": [{"id": "900", "text": "great list", "likes": 4}],
           "fetched_at": "2026-11-19T00:00:00+00:00", "tweets_returned": 3, "calls": 1}


class ThreadContextTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)
        env = {k: v for k, v in os.environ.items() if k != "X_BOOKMARK_THREADS"}
        env["TWITTERAPI_IO_KEY"] = "test-key"
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _collect(self, fetch, *, adapter=XBookmarksAdapter, do_scrape=False):
        with mock.patch.object(xmod, "run_xurl", return_value=_conversation_payload()), \
             mock.patch.object(xmod, "fetch_save_thread", **fetch) as fetched:
            adapter(self.store, user_id="123", do_enrich=True, do_scrape=do_scrape).collect()
        return fetched

    def _item(self, source="x-bookmark"):
        return self.store.get_item(xmod.make_item_id(source, "500"))

    def test_bookmark_fetches_thread_once_and_keeps_it_in_text(self):
        first = self._collect({"return_value": _THREAD})
        first.assert_called_once()
        self.assertEqual(first.call_args.args[0], "500")
        self.assertEqual(first.call_args.kwargs["author"], "@example_author")
        item = self._item()
        self.assertEqual(item.enrichment["thread"]["author_thread"][0]["text"], "1. Check the breaker")
        self.assertEqual(item.enrichment["replies"], _THREAD["replies"])
        self.assertIn("[author thread, after save] 1. Check the breaker", item.text)
        # Later collect runs re-fetch the bookmark page: no second fetch, and the stored context
        # block survives the bare re-fetched text.
        again = self._collect({"side_effect": AssertionError("refetched")})
        again.assert_not_called()
        self.assertIn("1. Check the breaker", self._item().text)

    def test_reenrichment_carries_stored_thread_without_fetching(self):
        self._collect({"return_value": _THREAD})
        stored = self._item()
        stored.status = "raw"  # force the enrichment branch again
        with self.store._tx() as conn:  # upsert_item never regresses status, so write the row
            conn.execute("UPDATE items SET status = ?, payload = ? WHERE id = ?",
                         (stored.status, stored.to_json(), stored.id))
        again = self._collect({"side_effect": AssertionError("refetched")})
        again.assert_not_called()
        self.assertEqual(self._item().enrichment["thread"]["context_fetched_at"], _THREAD["fetched_at"])
        self.assertIn("1. Check the breaker", self._item().text)

    def test_api_failure_keeps_the_save_without_marker(self):
        with self.assertLogs("intel.adapters.x", level="WARNING"):
            self._collect({"side_effect": RuntimeError("HTTP 500")})
        item = self._item()
        self.assertIsNotNone(item)
        self.assertFalse(xmod.thread_fetched(item.enrichment))

    def test_knob_off_or_no_key_skips_fetch(self):
        with mock.patch.dict(os.environ, {"X_BOOKMARK_THREADS": "0"}):
            self._collect({"side_effect": AssertionError("fetched")}).assert_not_called()
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": ""}):
            self.assertFalse(xmod.thread_fetch_enabled())

    def test_save_outside_a_conversation_is_not_fetched(self):
        payload = _conversation_payload()
        payload["data"][0]["public_metrics"]["reply_count"] = 0
        with mock.patch.object(xmod, "run_xurl", return_value=payload), \
             mock.patch.object(xmod, "fetch_save_thread") as fetched:
            XBookmarksAdapter(self.store, user_id="123", do_enrich=True, do_scrape=False).collect()
        fetched.assert_not_called()

    def test_following_adapter_never_fetches_threads(self):
        self._collect({"side_effect": AssertionError("fetched")},
                      adapter=XFollowingAdapter).assert_not_called()

    def test_fetch_save_thread_searches_author_posts_when_the_author_continues(self):
        context = [
            {"id": "500", "author_id": "1", "conversation_id": "500", "text": "teaser"},
            {"id": "501", "author_id": "1", "text": "step 1",
             "referenced_tweets": [{"type": "replied_to", "id": "500"}]},
            {"id": "600", "author_id": "2", "text": "nice", "public_metrics": {"like_count": 3},
             "referenced_tweets": [{"type": "replied_to", "id": "500"}]},
        ]
        search = {"data": [
            {"id": "502", "author_id": "1", "text": "step 2",
             "referenced_tweets": [{"type": "replied_to", "id": "501"}]},
            {"id": "601", "author_id": "1", "text": "@two thanks",
             "referenced_tweets": [{"type": "replied_to", "id": "600"}]},
        ], "meta": {}}
        from intel import x_gateway
        with mock.patch.object(x_gateway, "fetch_thread_context", return_value=context) as tc, \
             mock.patch.object(x_gateway, "search_tweets", return_value=search) as st:
            out = xmod.fetch_save_thread("500", author="@alice")
        tc.assert_called_once_with("500", max_pages=1)
        st.assert_called_once_with("conversation_id:500 from:alice", cursor=None)
        self.assertEqual([p["text"] for p in out["author_thread"]], ["step 1", "step 2"])
        self.assertEqual(out["replies"], [{"id": "600", "text": "nice", "likes": 3}])
        self.assertEqual((out["tweets_returned"], out["calls"]), (5, 2))

    def test_fetch_save_thread_skips_search_without_author_follow_ups(self):
        context = [{"id": "500", "author_id": "1", "conversation_id": "500", "text": "teaser"}]
        from intel import x_gateway
        with mock.patch.object(x_gateway, "fetch_thread_context", return_value=context), \
             mock.patch.object(x_gateway, "search_tweets") as st:
            out = xmod.fetch_save_thread("500", author="@alice")
        st.assert_not_called()
        self.assertEqual((out["author_thread"], out["calls"]), ([], 1))


class ResolveUserIdBackupTests(unittest.TestCase):
    def test_successful_whoami_snapshots_creds(self):
        with mock.patch.object(xmod, "run_xurl", return_value={"data": {"id": "42"}}), \
             mock.patch.object(xmod, "backup_credentials") as bk:
            self.assertEqual(xmod.resolve_user_id(), "42")
            bk.assert_called_once()


if __name__ == "__main__":
    unittest.main()
