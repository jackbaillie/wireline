"""Incremental X-list reads: fetch only what we do not already hold.

Before this path the collector used ``list/tweets_timeline``, which has no time filter, so every run
paged from the top of each list and re-bought what was already stored — most fetched tweets were
duplicates. These tests pin the properties that make the replacement safe rather than just
cheaper.
"""
import os
import tempfile
import unittest
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import x_gateway
from intel.adapters.x import XListAdapter
from intel.schema import IntelItem
from intel.store import ItemStore

LIST_ID = "12345"
SOURCE = f"x-list:{LIST_ID}"


class _Response:
    def __init__(self, payload, status=200):
        import json

        self.body = json.dumps(payload).encode()
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def getcode(self):
        return self.status

    def read(self):
        return self.body


def tweet(tid, created, text="hello"):
    return {
        "id": str(tid),
        "text": text,
        "createdAt": created,
        "author": {"id": "7", "userName": "someone", "name": "Some One"},
    }


class GatewayListTweets(unittest.TestCase):
    def test_time_bounds_and_reply_flag_reach_the_query(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return _Response({"tweets": [], "has_next_page": False, "next_cursor": ""})

        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "secret", "TWITTERAPI_IO_MIN_INTERVAL": "0"},
            clear=True,
        ):
            x_gateway.fetch_list_tweets(
                LIST_ID, since_time=1700000000, until_time=1700003600,
                include_replies=False, cursor="CUR", _urlopen=opener,
            )

        url = urllib.parse.urlsplit(calls[0].full_url)
        self.assertEqual(url.path, "/twitter/list/tweets")
        self.assertEqual(
            urllib.parse.parse_qs(url.query),
            {
                "listId": [LIST_ID],
                "sinceTime": ["1700000000"],
                "untilTime": ["1700003600"],
                "includeReplies": ["false"],
                "cursor": ["CUR"],
            },
        )

    def test_omitted_options_are_absent_not_defaulted(self):
        """A None reply flag must leave the provider default alone rather than forcing a value."""
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return _Response({"tweets": [], "has_next_page": False})

        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "secret", "TWITTERAPI_IO_MIN_INTERVAL": "0"},
            clear=True,
        ):
            x_gateway.fetch_list_tweets(LIST_ID, since_time=1700000000, _urlopen=opener)

        query = urllib.parse.parse_qs(urllib.parse.urlsplit(calls[0].full_url).query)
        self.assertNotIn("includeReplies", query)
        self.assertNotIn("untilTime", query)
        self.assertNotIn("cursor", query)

    def test_empty_window_is_success_not_an_error(self):
        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "secret", "TWITTERAPI_IO_MIN_INTERVAL": "0"},
            clear=True,
        ):
            payload = x_gateway.fetch_list_tweets(
                LIST_ID, since_time=1700000000,
                _urlopen=lambda *_a, **_k: _Response(
                    {"tweets": [], "has_next_page": False, "next_cursor": ""}
                ),
            )
        self.assertEqual(payload["data"], [])

    def test_malformed_continuation_metadata_is_rejected(self):
        row = tweet(100, "2026-09-01T13:00:00+00:00")
        for metadata in (
            {},
            {"has_next_page": None},
            {"has_next_page": "false"},
            {"has_next_page": 1, "next_cursor": "NEXT"},
            {"has_next_page": True},
            {"has_next_page": True, "next_cursor": " "},
            {"has_next_page": True, "next_cursor": 123},
        ):
            with self.subTest(metadata=metadata), mock.patch.dict(
                os.environ,
                {"TWITTERAPI_IO_KEY": "secret", "TWITTERAPI_IO_MIN_INTERVAL": "0"},
                clear=True,
            ):
                with self.assertRaises(RuntimeError):
                    x_gateway.fetch_list_tweets(
                        LIST_ID, since_time=1700000000,
                        _urlopen=lambda *_a, **_k: _Response({"tweets": [row], **metadata}),
                    )

    def test_malformed_tweet_rows_cannot_be_mapped_to_an_exhausted_window(self):
        with mock.patch.dict(
            os.environ, {"TWITTERAPI_IO_KEY": "secret", "TWITTERAPI_IO_MIN_INTERVAL": "0"},
            clear=True,
        ):
            for row in (None, {}, {"text": "missing identity"}):
                with self.subTest(row=row), self.assertRaises(RuntimeError):
                    x_gateway.fetch_list_tweets(
                        LIST_ID, since_time=1700000000,
                        _urlopen=lambda *_a, **_k: _Response({
                            "tweets": [row], "has_next_page": True, "next_cursor": "NEXT",
                        }),
                    )

    def test_requires_a_list_id(self):
        with self.assertRaisesRegex(ValueError, "requires a list id"):
            x_gateway.fetch_list_tweets("  ", _urlopen=mock.Mock())


class IncrementalAdapter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.db_path = Path(self.dir.name) / "s.sqlite3"
        self.store = ItemStore(self.db_path)
        self.addCleanup(lambda: self.store.close())
        self.now = datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc)
        clock = mock.patch("intel.adapters.x.utcnow", return_value=self.now)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.env = mock.patch.dict(
            os.environ,
            {
                "TWITTERAPI_IO_KEY": "secret",
                "TWITTERAPI_IO_MIN_INTERVAL": "0",
                "X_LIST_PROVIDER": "twitterapi",
                "X_LIST_INCREMENTAL": "1",
            },
            clear=True,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def seed(self, published):
        self.store.upsert_item(
            IntelItem(
                id=f"{SOURCE}:seed", source=SOURCE, source_kind="x_list", native_id="1",
                url="https://x.com/a/status/1", title="seed", published_at=published,
            )
        )

    def adapter(self, **kw):
        return XListAdapter(
            self.store, list_id=LIST_ID, label="lbl", daily_cap=0, do_enrich=False, **kw,
        )

    def page(self, ids, cursor=None, *, created="2026-09-01T13:00:00+00:00"):
        return x_gateway.map_list_payload({
            "tweets": [tweet(tid, created) for tid in ids],
            "has_next_page": cursor is not None,
            "next_cursor": cursor or "",
        })

    def stored_ids(self):
        return {item.native_id for item in self.store.list_items(source=SOURCE, limit=1000)}

    def test_watermark_becomes_an_overlapped_since_time(self):
        from datetime import datetime, timezone

        stamp = datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc)
        self.seed(stamp)
        seen = {}

        def fake(list_id, *, since_time=None, **_kw):
            seen["since"] = since_time
            return {"data": [], "includes": {}, "meta": {}}

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            list(self.adapter(max_results=10)._incremental_pages(10))

        # inclusive sinceTime -> must be pulled BACK, never forward, or a same-second post is lost
        self.assertEqual(seen["since"], int(stamp.timestamp()) - 120)

    def test_empty_lane_yields_nothing_so_the_caller_bootstraps(self):
        called = mock.Mock()
        with mock.patch.object(x_gateway, "fetch_list_tweets", called):
            self.assertEqual(list(self.adapter(max_results=10)._incremental_pages(10)), [])
        called.assert_not_called()

    def test_a_page_is_never_truncated_because_that_would_lose_tweets(self):
        """REGRESSION: the first version cut a page off at the
        run budget. Pages arrive NEWEST-FIRST, so that kept the newest and dropped the older tail —
        and since the watermark is max(published_at), the next run's sinceTime moved PAST the dropped
        tweets. They were lost permanently and silently. Whole pages only."""
        from datetime import datetime, timezone

        self.seed(datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc))
        page = {
            "tweets": [tweet(1000 + n, "Mon Sep 01 13:00:00 +0000 2026") for n in range(20)],
            "has_next_page": True,
            "next_cursor": "NEXT",
        }
        with mock.patch.object(
            x_gateway, "fetch_list_tweets",
            lambda *_a, **_k: x_gateway.map_list_payload(page),
        ):
            got = list(self.adapter(max_results=5)._incremental_pages(5))
        self.assertEqual(len(got), 20, "the whole page must survive a smaller budget")

    def test_budget_still_stops_further_pages(self):
        """Budget is page-granular: at least one full page, then no more requests."""
        from datetime import datetime, timezone

        self.seed(datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc))
        calls = []

        def fake(*_a, **_k):
            calls.append(1)
            return x_gateway.map_list_payload({
                "tweets": [tweet(3000 + len(calls) * 100 + n,
                                 "Mon Sep 01 13:00:00 +0000 2026") for n in range(20)],
                "has_next_page": True,
                "next_cursor": "NEXT",
            })

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            got = list(self.adapter(max_results=5)._incremental_pages(5))
        self.assertEqual(len(calls), 1, "one full page, then the budget stops further requests")
        self.assertEqual(len(got), 20)

    def test_only_a_whole_page_strictly_before_since_time_exhausts_window(self):
        stamp = self.now - timedelta(hours=2)
        self.seed(stamp)
        boundary = stamp - timedelta(seconds=120)
        old = boundary - timedelta(seconds=1)
        mixed = x_gateway.map_list_payload({
            "tweets": [
                tweet(100, boundary.isoformat()),
                tweet(101, old.isoformat()),
            ],
            "has_next_page": True,
            "next_cursor": "OLDER",
        })
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            mixed, self.page([102], "OLDER", created=old.isoformat()),
        ]) as fetch:
            first = self.adapter(max_results=20)
            self.assertEqual(first.collect(), (2, 0))
            self.assertTrue(first.pending_window)
            final = self.adapter(max_results=40)
            self.assertEqual(final.collect(), (1, 0))
            self.assertFalse(final.pending_window)
        self.assertEqual(
            [call.kwargs["cursor"] for call in fetch.call_args_list], [None, "OLDER"],
        )
        self.assertEqual(self.stored_ids(), {"1", "100", "101", "102"})
        self.assertEqual(
            self.store.x_list_checkpoint(SOURCE)["completed_until"], int(self.now.timestamp()),
        )

    def test_empty_page_exhausts_window_even_when_provider_repeats_cursor(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            self.page([100], "NEXT"), self.page([], "NEXT"),
        ]) as fetch:
            self.adapter(max_results=20).collect()
            final = self.adapter(max_results=40)
            self.assertEqual(final.collect(), (0, 0))
            self.assertFalse(final.pending_window)
        self.assertEqual(
            [call.kwargs["cursor"] for call in fetch.call_args_list], [None, "NEXT"],
        )
        self.assertEqual(self.stored_ids(), {"1", "100"})
        self.assertEqual(
            self.store.x_list_checkpoint(SOURCE)["completed_until"], int(self.now.timestamp()),
        )

    def test_backlog_survives_adapter_and_store_restarts_before_new_arrivals(self):
        stamp = self.now - timedelta(hours=2)
        self.seed(stamp)
        first_bounds = (int(stamp.timestamp()) - 120, int(self.now.timestamp()))
        later = self.now + timedelta(hours=2)
        next_bounds = (first_bounds[1] - 120, int(later.timestamp()))
        calls = []

        def fake(_list_id, *, since_time, until_time, cursor=None, **_kw):
            calls.append((since_time, until_time, cursor))
            if (since_time, until_time) == first_bounds:
                return {
                    None: self.page(range(100, 120), "SECOND"),
                    "SECOND": self.page(range(120, 140), "THIRD"),
                    "THIRD": self.page(range(140, 160)),
                }[cursor]
            self.assertEqual((since_time, until_time), next_bounds)
            self.assertIsNone(cursor)
            return self.page([900], created="2026-09-01T15:00:00+00:00")

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            first = self.adapter(max_results=20)
            self.assertEqual(first.collect(), (20, 0))
            self.assertTrue(first.pending_window)
            self.clock.return_value = later
            second = self.adapter(max_results=20)
            self.assertEqual(second.collect(), (20, 0))
            self.assertTrue(second.pending_window)
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.store.close()
            self.store = ItemStore(self.db_path)
            self.assertEqual(self.store.x_list_checkpoint(SOURCE), checkpoint)
            third = self.adapter(max_results=20)
            self.assertEqual(third.collect(), (20, 0))
            self.assertFalse(third.pending_window)
            self.assertEqual(self.stored_ids(), {"1"} | {str(n) for n in range(100, 160)})
            self.assertEqual(
                self.store.x_list_checkpoint(SOURCE)["completed_until"], first_bounds[1],
            )
            self.assertEqual(self.adapter(max_results=20).collect(), (1, 0))

        self.assertEqual(calls, [
            (*first_bounds, None), (*first_bounds, "SECOND"), (*first_bounds, "THIRD"),
            (*next_bounds, None),
        ])
        self.assertEqual(self.stored_ids(), {"1", "900"} | {str(n) for n in range(100, 160)})

    def test_partial_page_upsert_failure_replays_the_whole_frozen_page(self):
        stamp = self.now - timedelta(hours=2)
        self.seed(stamp)
        bounds = (int(stamp.timestamp()) - 120, int(self.now.timestamp()))
        calls = []

        def fake(_list_id, *, since_time, until_time, cursor=None, **_kw):
            calls.append((since_time, until_time, cursor))
            return self.page([100, 101, 102], "NEXT") if cursor is None else self.page([103])

        upsert = self.store.upsert_item
        writes = []

        def fail_second(item):
            writes.append(item.native_id)
            if len(writes) == 2:
                raise OSError("simulated disk failure")
            return upsert(item)

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            with mock.patch.object(self.store, "upsert_item", side_effect=fail_second):
                with self.assertRaises(OSError):
                    self.adapter(max_results=20).collect()
            self.assertEqual(self.stored_ids(), {"1", "100"})
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.assertEqual((checkpoint["since_time"], checkpoint["until_time"]), bounds)
            self.assertIsNone(checkpoint["cursor"])
            self.assertNotEqual(checkpoint["completed_until"], checkpoint["until_time"])
            self.clock.return_value += timedelta(hours=2)
            self.assertEqual(self.adapter(max_results=20).collect(), (2, 1))
            self.assertEqual(self.stored_ids(), {"1", "100", "101", "102"})
            self.assertEqual(self.adapter(max_results=20).collect(), (1, 0))

        self.assertEqual(calls, [(*bounds, None), (*bounds, None), (*bounds, "NEXT")])
        self.assertEqual(self.stored_ids(), {"1", "100", "101", "102", "103"})
        self.assertEqual(self.store.x_list_checkpoint(SOURCE)["completed_until"], bounds[1])

    def test_repeated_cursor_across_adapters_preserves_unfinished_checkpoint(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            self.page([100], "A"), self.page([101], "B"), self.page([102], "A"),
        ]) as fetch:
            self.adapter(max_results=20).collect()
            self.adapter(max_results=20).collect()
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.store.close()
            self.store = ItemStore(self.db_path)
            adapter = self.adapter(max_results=20)
            with self.assertRaises(RuntimeError):
                adapter.collect()
        self.assertEqual([call.kwargs["cursor"] for call in fetch.call_args_list], [None, "A", "B"])
        self.assertEqual(self.store.x_list_checkpoint(SOURCE), checkpoint)
        self.assertTrue(adapter.pending_window)
        self.assertEqual(adapter.fetched_rows, 1)
        self.assertEqual(self.stored_ids(), {"1", "100", "101"})

    def test_expired_cursor_restarts_same_window_next_run_without_retry(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            self.page([100, 101], "NEXT"),
            OSError("expired provider cursor"),
            self.page([100, 101], "NEXT"),
            self.page([102]),
        ]) as fetch:
            self.adapter(max_results=20).collect()
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.clock.return_value += timedelta(hours=2)
            failed = self.adapter(max_results=20)
            with self.assertRaises(OSError):
                failed.collect()
            self.assertEqual(fetch.call_count, 2)
            restarted = self.store.x_list_checkpoint(SOURCE)
            self.assertEqual(restarted, {**checkpoint, "cursor": None, "cursor_history": []})
            self.assertTrue(failed.pending_window)
            self.assertEqual(self.adapter(max_results=20).collect(), (0, 2))
            final = self.adapter(max_results=20)
            self.assertEqual(final.collect(), (1, 0))
            self.assertFalse(final.pending_window)
        self.assertEqual(
            [(call.kwargs["since_time"], call.kwargs["until_time"], call.kwargs["cursor"])
             for call in fetch.call_args_list],
            [(checkpoint["since_time"], checkpoint["until_time"], cursor)
             for cursor in (None, "NEXT", None, "NEXT")],
        )
        self.assertEqual(self.stored_ids(), {"1", "100", "101", "102"})

    def test_higher_allowance_reads_more_than_six_full_pages(self):
        self.seed(self.now - timedelta(hours=2))
        cursors = []

        def fake(_list_id, *, cursor=None, **_kw):
            cursors.append(cursor)
            start = 100 + (len(cursors) - 1) * 20
            return self.page(range(start, start + 20), f"PAGE-{len(cursors)}")

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            adapter = self.adapter(max_results=140)
            self.assertEqual(adapter.collect(), (140, 0))
        self.assertEqual(cursors, [None] + [f"PAGE-{n}" for n in range(1, 7)])
        self.assertEqual(self.stored_ids(), {"1"} | {str(n) for n in range(100, 240)})
        self.assertTrue(adapter.pending_window)
        self.assertEqual(self.store.x_list_checkpoint(SOURCE)["cursor"], "PAGE-7")

    def test_sparse_unique_cursor_pages_stop_at_allowance_bound_and_resume(self):
        self.seed(self.now - timedelta(hours=2))
        cursors = []

        def fake(_list_id, *, cursor=None, **_kw):
            cursors.append(cursor)
            return self.page([100 + len(cursors)], f"PAGE-{len(cursors)}")

        with mock.patch.object(x_gateway, "fetch_list_tweets", fake):
            adapter = self.adapter(max_results=41)
            self.assertEqual(adapter.collect(), (3, 0))
            self.assertEqual(cursors, [None, "PAGE-1", "PAGE-2"])
            self.assertTrue(adapter.pending_window)
            self.assertEqual(self.store.x_list_checkpoint(SOURCE)["cursor"], "PAGE-3")
            self.assertEqual(self.adapter(max_results=20).collect(), (1, 0))
        self.assertEqual(cursors, [None, "PAGE-1", "PAGE-2", "PAGE-3"])
        self.assertEqual(self.stored_ids(), {"1", "101", "102", "103", "104"})

    def test_duplicate_rows_consume_allowance_without_losing_continuation(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            self.page([100] * 20, "SECOND"),
            self.page(range(101, 121), "THIRD"),
            self.page([121]),
        ]) as fetch:
            adapter = self.adapter(max_results=40)
            self.assertEqual(adapter.collect(), (21, 19))
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(adapter.fetched_rows, 40)
            self.assertTrue(adapter.pending_window)
            self.assertEqual(self.adapter(max_results=20).collect(), (1, 0))
        self.assertEqual(
            [call.kwargs["cursor"] for call in fetch.call_args_list], [None, "SECOND", "THIRD"],
        )
        self.assertEqual(self.stored_ids(), {"1"} | {str(n) for n in range(100, 122)})

    def test_bare_fetch_freezes_initial_window_without_acknowledging_page(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(
            x_gateway, "fetch_list_tweets", return_value=self.page([100], "NEXT"),
        ) as fetch:
            self.assertEqual([item.native_id for item in self.adapter(max_results=20).fetch()], ["100"])
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.assertIsNone(checkpoint["cursor"])
            self.assertNotEqual(checkpoint["completed_until"], checkpoint["until_time"])
            self.assertEqual(self.stored_ids(), {"1"})
            self.clock.return_value += timedelta(hours=2)
            self.assertEqual(self.adapter(max_results=20).collect(), (1, 0))
        self.assertEqual(
            [(call.kwargs["since_time"], call.kwargs["until_time"], call.kwargs["cursor"])
             for call in fetch.call_args_list],
            [(checkpoint["since_time"], checkpoint["until_time"], None)] * 2,
        )
        self.assertEqual(self.store.x_list_checkpoint(SOURCE)["cursor"], "NEXT")

    def test_bare_fetch_does_not_acknowledge_saved_cursor_or_completion(self):
        self.seed(self.now - timedelta(hours=2))
        with mock.patch.object(x_gateway, "fetch_list_tweets", side_effect=[
            self.page([100], "NEXT"), self.page([101]), self.page([101]),
        ]) as fetch:
            self.adapter(max_results=20).collect()
            checkpoint = self.store.x_list_checkpoint(SOURCE)
            self.clock.return_value += timedelta(hours=2)
            preview = self.adapter(max_results=20)
            self.assertEqual([item.native_id for item in preview.fetch()], ["101"])
            self.assertEqual(self.store.x_list_checkpoint(SOURCE), checkpoint)
            self.assertTrue(preview.pending_window)
            self.assertEqual(self.stored_ids(), {"1", "100"})
            final = self.adapter(max_results=20)
            self.assertEqual(final.collect(), (1, 0))
            self.assertFalse(final.pending_window)
        self.assertEqual(
            [call.kwargs["cursor"] for call in fetch.call_args_list], [None, "NEXT", "NEXT"],
        )
        self.assertEqual(self.store.x_list_checkpoint(SOURCE)["completed_until"], checkpoint["until_time"])
        self.assertEqual(self.stored_ids(), {"1", "100", "101"})

    def test_knob_off_uses_the_old_timeline_path(self):
        with mock.patch.dict(os.environ, {"X_LIST_INCREMENTAL": "0"}):
            with mock.patch.object(x_gateway, "fetch_list_tweets") as incremental:
                with mock.patch.object(
                    XListAdapter, "_adaptive_pages", return_value=iter(())
                ) as timeline:
                    list(self.adapter(max_results=10)._fetch_pages("u", 10))
        incremental.assert_not_called()
        timeline.assert_called_once()


class StoreWatermark(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.store = ItemStore(Path(self.dir.name) / "s.sqlite3")
        self.addCleanup(self.store.close)

    def test_none_when_empty_and_newest_when_populated(self):
        from datetime import datetime, timezone

        self.assertIsNone(self.store.max_published_at(SOURCE))
        for n, day in ((1, 5), (2, 9), (3, 7)):
            self.store.upsert_item(
                IntelItem(
                    id=f"{SOURCE}:{n}", source=SOURCE, source_kind="x_list", native_id=str(n),
                    url=f"https://x.com/a/status/{n}", title=f"t{n}",
                    published_at=datetime(2026, 9, day, 12, 0, tzinfo=timezone.utc),
                )
            )
        self.assertTrue(self.store.max_published_at(SOURCE).startswith("2026-09-09"))

    def test_undated_rows_do_not_pin_a_watermark(self):
        self.store.upsert_item(
            IntelItem(
                id=f"{SOURCE}:nodate", source=SOURCE, source_kind="x_list", native_id="9",
                url="https://x.com/a/status/9", title="no date",
            )
        )
        self.assertIsNone(self.store.max_published_at(SOURCE))

    def test_scoped_per_list(self):
        from datetime import datetime, timezone

        self.store.upsert_item(
            IntelItem(
                id="x-list:999:a", source="x-list:999", source_kind="x_list", native_id="a",
                url="https://x.com/a/status/a", title="other list",
                published_at=datetime(2026, 9, 9, 12, 0, tzinfo=timezone.utc),
            )
        )
        self.assertIsNone(self.store.max_published_at(SOURCE))


if __name__ == "__main__":
    unittest.main()
