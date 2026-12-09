"""Focused tests for the collect runner.

    PYTHONPATH=src python3 -m unittest tests.test_collect
"""

import asyncio
import contextlib
import importlib.util
import io
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel.schema import IntelItem, make_item_id
from intel.store import ItemStore


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "collect.py"
_SPEC = importlib.util.spec_from_file_location("collect_script", SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"could not load collect script from {SCRIPT_PATH}")
collect_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collect_script)


class XOnlyRunTests(unittest.TestCase):
    def test_only_lists_fetch_and_record_health_without_other_lanes(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        item = IntelItem(id="x:poll", native_id="poll", source="x-list:123", source_kind="x_list",
                         title="Research update", url="https://example.com/research")
        stale = "2020-01-01T00:00:00+00:00"
        fresh = collect_script.datetime.now(collect_script.timezone.utc).isoformat()
        env = {
            "X_LIST_IDS": "123:research", "X_LIST_MAX": "1", "X_LIST_DAILY_CAP": "3",
            "X_LIST_PROVIDER": "xurl", "X_FOLLOWING_ENABLED": "1",
        }
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
            stack.enter_context(mock.patch.object(sys, "argv", [
                "collect.py", "--only", "x_list", "--no-score", "--no-condense",
                "--no-x-scrape",
            ]))
            stack.enter_context(mock.patch.object(collect_script, "load_settings"))
            stack.enter_context(mock.patch("intel.store.ItemStore", return_value=store))
            stack.enter_context(mock.patch.object(store, "close"))
            stack.enter_context(mock.patch.object(store, "latest_ingest_by_lane",
                                                  return_value={"rss": stale, "x_list": fresh}))
            stack.enter_context(mock.patch("intel.adapters.x.XListAdapter.fetch",
                                          return_value=iter([item])))
            forbidden = [
                stack.enter_context(mock.patch(target))
                for target in (
                    "intel.adapters.x.XBookmarksAdapter.collect",
                    "intel.adapters.x.XFollowingAdapter.collect",
                    "intel.sources.collect",
                )
            ]
            stack.enter_context(mock.patch("intel.usage_report.run_summary_line", return_value=None))
            deliver = stack.enter_context(mock.patch.object(collect_script, "_deliver_all"))
            post = stack.enter_context(mock.patch("intel.alerts.alert_error"))
            output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(asyncio.run(collect_script.main()), 0)
            self.assertEqual(store.count_items(), 1)
            self.assertIsNotNone(store.last_success_at(("x-list:123",)))
            runs = store._conn.execute("SELECT source FROM collection_runs").fetchall()
            self.assertEqual([row[0] for row in runs], ["x-list:123"])
            for fetch in forbidden:
                fetch.assert_not_called()
            deliver.assert_called_once()
            post.assert_called_once()
            alert = post.call_args.args[0]
            self.assertIn("warning", alert)
            self.assertIn("research", alert)
            self.assertNotIn("123", alert)
            self.assertNotIn("RSS", alert)
            self.assertIn("research", output.getvalue())


class SourceLaneRunTests(unittest.TestCase):
    def run_collect(self, outcomes, *, extra_args=()):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {}, clear=True))
            stack.enter_context(mock.patch.object(sys, "argv", [
                "collect.py", "--hours", "6", "--no-x", "--no-score", "--no-condense",
                "--no-deliver", *extra_args,
            ]))
            stack.enter_context(mock.patch.object(collect_script, "load_settings"))
            stack.enter_context(mock.patch("intel.store.ItemStore", return_value=store))
            stack.enter_context(mock.patch.object(store, "close"))
            stack.enter_context(mock.patch("intel.usage_report.run_summary_line", return_value=None))
            collect = stack.enter_context(mock.patch("intel.sources.collect", return_value=outcomes))
            output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = asyncio.run(collect_script.main())
        return code, collect, output.getvalue()

    def test_source_lanes_run_with_the_window_and_report_per_lane(self):
        code, collect, output = self.run_collect({
            "rss": {"new": 2, "updated": 1, "seen": 3, "feed_errors": ["Example: HTTP 404"]},
            "hackernews": {"error": "FetchError: down"},
        })
        self.assertEqual(code, 0)  # one lane up is not a wipe
        collect.assert_called_once()
        self.assertEqual(collect.call_args.kwargs["since_hours"], 6)
        self.assertIn("[collect] rss: new=2 updated=1 seen=3", output)
        self.assertIn("[collect] rss: Example: HTTP 404", output)
        self.assertIn("[collect] hackernews failed: FetchError: down", output)

    def test_every_source_lane_failing_exits_nonzero(self):
        code, _, _ = self.run_collect({"rss": {"error": "x"}, "github": {"error": "y"}})
        self.assertEqual(code, 2)

    def test_no_sources_flag_skips_the_lanes(self):
        code, collect, _ = self.run_collect({}, extra_args=("--no-sources",))
        self.assertEqual(code, 0)
        collect.assert_not_called()


class HealthDeliveryTests(unittest.TestCase):
    def test_health_uses_shared_sink_once_per_alert_without_discord_fanout(self):
        from intel.health import check_health

        now = datetime(2026, 10, 17, tzinfo=timezone.utc)
        old = (now - timedelta(hours=100)).isoformat()
        with mock.patch.dict(os.environ, {
            "ERRORS_WEBHOOK_URL": "https://example.invalid/old-errors",
            "X_WEBHOOK_FOLLOWING_URL": "https://example.invalid/old-lane",
        }, clear=True):
            alerts = check_health(
                latest_by_lane={"x_following": old},
                lane_runs={"x_following": {"error": "auth unavailable"}},
                now=now,
            )
            self.assertEqual([(a.lane, a.kind) for a in alerts], [("x_following", "fetch_failed")])
            with mock.patch("intel.alerts.alert_error", return_value=False) as sink, \
                 mock.patch("intel.delivery.post_to_discord") as discord:
                collect_script._post_alerts(alerts)
                sink.assert_called_once_with(alerts[0].message)
                discord.assert_not_called()
                # No new cross-run cooldown: another run still reports the ongoing failure.
                collect_script._post_alerts(alerts)
                self.assertEqual(sink.call_count, 2)

    def test_clean_health_does_not_send(self):
        with mock.patch("intel.alerts.alert_error") as sink:
            collect_script._post_alerts([])
        sink.assert_not_called()


class ScheduledHealthTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)

    def snapshot(self):
        return collect_script._scheduled_health_timestamps(self.store)

    def test_no_successful_runs_leaves_lanes_unknown(self):
        self.assertEqual(self.snapshot(), {})

    def test_quiet_batch_success_counts_but_running_and_failed_runs_do_not(self):
        now = datetime(2026, 10, 19, 9, 30, tzinfo=timezone.utc)
        with mock.patch("intel.store.utcnow", return_value=now):
            run_id = self.store.start_triage_run(
                window_start=(now - timedelta(hours=24)).isoformat(),
                window_end=now.isoformat(),
            )
            self.assertNotIn("batch_triage", self.snapshot())
            self.store.finish_triage_run(run_id, status="ok", item_count=0)
        self.assertEqual(self.snapshot(), {"batch_triage": now.isoformat()})
        with mock.patch("intel.store.utcnow", return_value=now + timedelta(hours=12)):
            later = self.store.start_triage_run(
                window_start=now.isoformat(),
                window_end=(now + timedelta(hours=12)).isoformat(),
            )
            self.assertEqual(self.snapshot(), {"batch_triage": now.isoformat()})
            self.store.finish_triage_run(later, status="failed", item_count=0, error="model call failed")
        self.assertEqual(self.snapshot(), {"batch_triage": now.isoformat()})


class XListRedistributionTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)
        self.now = datetime(2026, 9, 14, 12, tzinfo=timezone.utc)
        self.specs = [("111", "busy", 1.0), ("222", "quiet", 1.0), ("333", "other", 1.0)]
        for target in ("intel.adapters.x.utcnow", "intel.store.utcnow"):
            patch = mock.patch(target, return_value=self.now)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.dict(os.environ, {"X_LIST_PROVIDER": "twitterapi"}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        for lid, _, _ in self.specs:
            self.store.upsert_item(IntelItem(
                id=make_item_id(f"x-list:{lid}", "seed"), native_id="seed",
                source=f"x-list:{lid}", source_kind="x_list", title="seed",
                url="https://example.com/seed",
                published_at=self.now - timedelta(days=1),
                first_seen_at=self.now - timedelta(days=1),
            ))

    def page(self, lid, offset, *, count=20, cursor=None):
        return {
            "data": [
                {"id": f"{lid}-{index}", "text": "public update",
                 "created_at": (self.now - timedelta(hours=1)).isoformat()}
                for index in range(offset, offset + count)
            ],
            "includes": {},
            "meta": {"next_token": cursor} if cursor else {},
        }

    def stored_ids(self, lid):
        return {
            item.native_id for item in self.store.list_items(source=f"x-list:{lid}", limit=1000)
            if item.native_id != "seed"
        }

    def test_quiet_donates_after_every_first_turn_with_day_remainder_clamped(self):
        calls = []

        def fetch(lid, *, cursor, **kwargs):
            calls.append((lid, cursor))
            if lid == "222":
                return self.page(lid, 0, count=0)
            if lid == "333":
                return self.page(lid, 0)
            offset = int(cursor or 0)
            return self.page(lid, offset, cursor=str(offset + 20))

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=fetch), \
             contextlib.redirect_stdout(io.StringIO()):
            # The daily remainder (100), not run_cap (200), must be shared fairly first.
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=200, day_cap=100,
            )
        self.assertEqual(self.stored_ids("111"), {f"111-{i}" for i in range(80)})
        self.assertEqual(self.stored_ids("333"), {f"333-{i}" for i in range(20)})
        self.assertEqual(self.stored_ids("222"), set())
        self.assertEqual(calls, [
            ("111", None), ("111", "20"), ("222", None), ("333", None),
            ("111", "40"), ("111", "60"),
        ])
        self.assertEqual(result["new"], 100)
        self.assertTrue(any("busy" in warning for warning in result["warnings"]))
        self.assertTrue(all("111" not in warning for warning in result["warnings"]))
        with mock.patch("intel.x_gateway.fetch_list_tweets") as fetch_again, \
             contextlib.redirect_stdout(io.StringIO()):
            capped = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=200, day_cap=100,
            )
        fetch_again.assert_not_called()
        self.assertTrue(any("busy" in warning for warning in capped["warnings"]))
        self.assertNotIn("error", capped)

    def test_duplicate_page_consumes_allowance_and_warns_about_retained_tail(self):
        for index in range(20):
            self.store.upsert_item(IntelItem(
                id=make_item_id("x-list:111", f"111-{index}"), native_id=f"111-{index}",
                source="x-list:111", source_kind="x_list", title="already seen",
                url="https://example.com/seen",
                published_at=self.now - timedelta(hours=1),
                first_seen_at=self.now - timedelta(days=1),
            ))
        with mock.patch("intel.x_gateway.fetch_list_tweets",
                        return_value=self.page("111", 0, cursor="20")) as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs[:1], {"do_enrich": False}, run_cap=20, day_cap=100,
            )
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(result["new"], 0)
        self.assertEqual(self.stored_ids("111"), {f"111-{i}" for i in range(20)})
        self.assertTrue(any("busy" in warning for warning in result["warnings"]))
        checkpoint = self.store.x_list_checkpoint("x-list:111")
        self.assertNotEqual(checkpoint["completed_until"], checkpoint["until_time"])

    def test_failed_list_is_not_retried_or_allowed_to_starve_healthy_list(self):
        calls = []

        def fetch(lid, **kwargs):
            calls.append(lid)
            if lid == "111":
                raise RuntimeError("provider unavailable")
            return self.page(lid, 0, count=0 if lid == "222" else 20)

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=fetch), \
             contextlib.redirect_stdout(io.StringIO()), \
             self.assertLogs("intel.adapters.x", level="ERROR"):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertEqual(calls, ["111", "222", "333"])
        self.assertEqual(self.stored_ids("333"), {f"333-{i}" for i in range(20)})
        self.assertIn("error", result)

    def test_every_list_empty_restores_watermarks_and_reports_failure(self):
        empty = lambda lid, **kwargs: self.page(lid, 0, count=0)  # noqa: E731
        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=empty), \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertIn("zero rows", result["error"])
        windows = {}
        for lid, _, _ in self.specs:
            checkpoint = self.store.x_list_checkpoint(f"x-list:{lid}")
            watermark = int((self.now - timedelta(days=1)).timestamp())
            self.assertEqual(checkpoint["completed_until"], watermark)
            self.assertEqual(checkpoint["until_time"], watermark)
            windows[lid] = (checkpoint["since_time"], int(self.now.timestamp()))

        # Provider recovery still re-reads the missed interval from the same lower watermark.
        seen_windows = {}

        def recovered(lid, *, since_time, until_time, **kwargs):
            seen_windows[lid] = (since_time, until_time)
            return self.page(lid, 0, count=5)

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=recovered), \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertNotIn("error", result)
        self.assertEqual(seen_windows, windows)
        self.assertEqual(self.stored_ids("222"), {f"222-{i}" for i in range(5)})

    def test_truly_empty_windows_extend_to_future_posts_without_advancing_watermarks(self):
        prior = {}
        # Exercise both the first max_published_at seed and existing completed checkpoints.
        for lid, _, _ in self.specs[1:]:
            watermark = int((self.now - timedelta(hours=12)).timestamp())
            self.store.save_x_list_checkpoint(
                f"x-list:{lid}", since_time=watermark - 3600, until_time=watermark,
                completed_until=watermark, cursor=None, cursor_history=[],
            )
            prior[lid] = self.store.x_list_checkpoint(f"x-list:{lid}")
        posted_at = self.now + timedelta(minutes=90)
        bounds = {}

        def fetch(lid, *, since_time, until_time, cursor, **kwargs):
            bounds.setdefault(lid, []).append((since_time, until_time))
            self.assertIsNone(cursor)
            available = since_time <= int(posted_at.timestamp()) <= until_time
            page = self.page(lid, 0, count=1 if available else 0)
            for row in page["data"]:
                row["created_at"] = posted_at.isoformat()
            return page

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=fetch), \
             mock.patch("intel.adapters.x.utcnow", return_value=self.now) as clock, \
             contextlib.redirect_stdout(io.StringIO()):
            for hour in (0, 1):
                clock.return_value = self.now + timedelta(hours=hour)
                result = collect_script._collect_x_lists(
                    self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
                )
                self.assertIn("zero rows", result["error"])
                self.assertEqual(collect_script._exit_code({"x_list": result}), 2)
                for lid, checkpoint in prior.items():
                    self.assertEqual(self.store.x_list_checkpoint(f"x-list:{lid}"), checkpoint)
            clock.return_value = self.now + timedelta(hours=2)
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertEqual(result, {"new": 3})
        for lid, _, _ in self.specs:
            self.assertEqual(self.stored_ids(lid), {f"{lid}-0"})
            self.assertEqual(len({since for since, _ in bounds[lid]}), 1)
            self.assertEqual(
                [until for _, until in bounds[lid]],
                [int((self.now + timedelta(hours=hour)).timestamp()) for hour in (0, 1, 2)],
            )

    def test_all_empty_restores_pending_bounds_and_replays_older_unseen_pages(self):
        prior = {}
        for index, (lid, _, _) in enumerate(self.specs):
            until = int((self.now - timedelta(hours=2)).timestamp())
            since = int((self.now - timedelta(days=2)).timestamp())
            self.store.save_x_list_checkpoint(
                f"x-list:{lid}", since_time=since, until_time=until,
                completed_until=since + 120 if index else None,
                cursor=None, cursor_history=[],
            )
            prior[lid] = self.store.x_list_checkpoint(f"x-list:{lid}")
        with mock.patch("intel.x_gateway.fetch_list_tweets",
                        side_effect=lambda lid, **kw: self.page(lid, 0, count=0)) as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertIn("zero rows", result["error"])
        self.assertEqual([call.kwargs["cursor"] for call in fetch.call_args_list], [None] * 3)
        for lid, checkpoint in prior.items():
            self.assertEqual(self.store.x_list_checkpoint(f"x-list:{lid}"), checkpoint)

        def recovered(lid, *, since_time, until_time, cursor, **kwargs):
            self.assertEqual((since_time, until_time),
                             (prior[lid]["since_time"], prior[lid]["until_time"]))
            self.assertIsNone(cursor)
            page = self.page(lid, 0, count=1)
            page["data"][0]["created_at"] = (self.now - timedelta(hours=30)).isoformat()
            return page

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=recovered), \
             mock.patch("intel.adapters.x.utcnow", return_value=self.now + timedelta(hours=2)), \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertEqual(result, {"new": 3})
        for lid, checkpoint in prior.items():
            self.assertEqual(self.stored_ids(lid), {f"{lid}-0"})
            self.assertEqual(
                self.store.x_list_checkpoint(f"x-list:{lid}")["completed_until"],
                checkpoint["until_time"],
            )

    def test_empty_continuation_after_cap_boundary_completes_window(self):
        calls = []
        newer = self.now + timedelta(minutes=30)

        def fetch(lid, *, since_time, until_time, cursor, **kwargs):
            calls.append((since_time, until_time, cursor))
            if len(calls) == 1:
                return self.page(lid, 0, cursor="20")  # page fills the run budget
            if len(calls) == 2:
                return self.page(lid, 0, count=0)  # the provider's trailing empty page
            page = self.page(lid, 100, count=1)
            page["data"][0]["created_at"] = newer.isoformat()
            return page

        def run():
            return collect_script._collect_x_lists(
                self.store, self.specs[:1], {"do_enrich": False}, run_cap=20, day_cap=100,
            )

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=fetch), \
             mock.patch("intel.adapters.x.utcnow", return_value=self.now) as clock, \
             contextlib.redirect_stdout(io.StringIO()):
            run()
            second = run()
            self.assertNotIn("error", second)
            self.assertEqual(collect_script._exit_code({"x_list": second}), 0)
            checkpoint = self.store.x_list_checkpoint("x-list:111")
            self.assertEqual(checkpoint["completed_until"], int(self.now.timestamp()))
            self.assertEqual(checkpoint["until_time"], int(self.now.timestamp()))
            clock.return_value = self.now + timedelta(hours=1)
            third = run()
        self.assertEqual(third, {"new": 1})
        self.assertEqual([cursor for _, _, cursor in calls], [None, "20", None])
        self.assertGreater(calls[2][1], calls[0][1])
        self.assertEqual(self.stored_ids("111"), {f"111-{i}" for i in range(20)} | {"111-100"})

    def test_daily_budget_skip_is_not_an_all_empty_failure(self):
        with mock.patch("intel.x_gateway.fetch_list_tweets") as fetch, \
             mock.patch.object(self.store, "items_seen_since_kind", return_value=100), \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        fetch.assert_not_called()
        self.assertIsNone(result)
        self.assertEqual(collect_script._exit_code({}), 0)
        for lid, _, _ in self.specs:
            self.assertIsNone(self.store.x_list_checkpoint(f"x-list:{lid}"))

    def test_one_quiet_list_still_completes_its_window(self):
        def fetch(lid, **kwargs):
            return self.page(lid, 0, count=0 if lid == "222" else 5)

        with mock.patch("intel.x_gateway.fetch_list_tweets", side_effect=fetch), \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertNotIn("error", result)
        quiet = self.store.x_list_checkpoint("x-list:222")
        self.assertEqual(quiet["completed_until"], quiet["until_time"])


    def test_invalid_provider_configuration_returns_lane_error_without_fetching(self):
        with mock.patch.dict(os.environ, {"X_LIST_PROVIDER": "invalid"}), \
             mock.patch("intel.x_gateway.fetch_list_tweets") as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            result = collect_script._collect_x_lists(
                self.store, self.specs, {"do_enrich": False}, run_cap=60, day_cap=100,
            )
        self.assertIn("error", result)
        fetch.assert_not_called()
        self.assertEqual(self.stored_ids("333"), set())


if __name__ == "__main__":
    unittest.main()
