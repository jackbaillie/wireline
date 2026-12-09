"""Tests for lane health checks -> alerts (pure logic; no store, no network).

    PYTHONPATH=src python3 -m unittest tests.test_health -v
"""

import datetime
import os
import unittest
from unittest import mock

from intel import health

NOW = datetime.datetime(2026, 7, 1, 23, 0, tzinfo=datetime.timezone.utc)


def ago(hours):
    return (NOW - datetime.timedelta(hours=hours)).isoformat()


class HealthTests(unittest.TestCase):
    def test_fresh_lanes_no_alerts(self):
        latest = {"rss": ago(5), "x_following": ago(5), "telegram": ago(10)}
        self.assertEqual(health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW), [])

    def test_stale_lane_alerts(self):
        latest = {"rss": ago(40), "x_following": ago(5)}
        alerts = health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)
        self.assertEqual([a.lane for a in alerts], ["rss"])
        self.assertEqual(alerts[0].kind, "stale")

    def test_retired_following_not_flagged_stale(self):
        # following retired (X_FOLLOWING_ENABLED=0) -> a stale x_following must NOT alert
        latest = {"x_following": ago(200)}
        with mock.patch.dict(os.environ, {"X_FOLLOWING_ENABLED": "0"}):
            self.assertEqual(health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW), [])
        with mock.patch.dict(os.environ, {"X_FOLLOWING_ENABLED": "1"}):
            alerts = health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)
            self.assertEqual([a.lane for a in alerts], ["x_following"])

    def test_fetch_failure_alerts_immediately(self):
        alerts = health.check_health(
            latest_by_lane={"x_following": ago(1)},
            lane_runs={"x_following": {"error": "xurl failed (1): 401"}}, now=NOW)
        self.assertTrue(any(a.kind == "fetch_failed" and a.lane == "x_following" for a in alerts))

    def test_bookmark_not_staleness_watched_but_alerts_on_fetch_failure(self):
        latest = {"x_bookmark": ago(200), "rss": ago(5)}  # 200h without a bookmark is EXPECTED
        self.assertFalse(any(a.lane == "x_bookmark"
                             for a in health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)))
        # but a bookmark fetch FAILURE (auth) still alerts
        alerts = health.check_health(latest_by_lane=latest,
                                     lane_runs={"x_bookmark": {"error": "401"}}, now=NOW)
        self.assertTrue(any(a.lane == "x_bookmark" and a.kind == "fetch_failed" for a in alerts))

    def test_fetch_failure_suppresses_duplicate_stale(self):
        alerts = health.check_health(latest_by_lane={"x_following": ago(40)},
                                     lane_runs={"x_following": {"error": "boom"}}, now=NOW)
        xs = [a for a in alerts if a.lane == "x_following"]
        self.assertEqual(len(xs), 1)
        self.assertEqual(xs[0].kind, "fetch_failed")

    def test_missing_lane_is_skipped_not_alarmed(self):
        # a monitored lane absent from the snapshot -> unknown, don't false-alarm
        self.assertEqual(health.check_health(latest_by_lane={"rss": ago(5)}, lane_runs={}, now=NOW), [])

    def test_telegram_lane_stale_alerts(self):
        # Telegram is a watched lane with a generous 72h default.
        latest = {"telegram": ago(80), "rss": ago(5)}
        alerts = health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)
        tg = [a for a in alerts if a.lane == "telegram"]
        self.assertEqual(len(tg), 1)
        self.assertEqual(tg[0].kind, "stale")

    def test_telegram_lane_fresh_under_generous_threshold(self):
        # 60h quiet is under the 72h telegram default (a low-volume channel legitimately goes quiet)
        latest = {"telegram": ago(60), "rss": ago(5)}
        self.assertFalse(any(a.lane == "telegram"
                             for a in health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)))

    def test_per_lane_threshold_override_from_env(self):
        latest = {"rss": ago(20)}  # under the 28h default, but over a 12h override
        with mock.patch.dict(os.environ, {"HEALTH_STALE_HOURS_RSS": "12"}):
            alerts = health.check_health(latest_by_lane=latest, lane_runs={}, now=NOW)
        self.assertTrue(any(a.lane == "rss" for a in alerts))

    def test_batch_triage_requires_summary_mode_and_watches_twenty_eight_hours(self):
        for env in ({}, {"SOURCE_DECISIONS_ENABLED": "1"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(health.check_health(
                    latest_by_lane={"batch_triage": ago(48)}, now=NOW,
                ), [])
        with mock.patch.dict(os.environ, {"SOURCE_DECISIONS_ENABLED": "0"}, clear=True):
            self.assertEqual(health.check_health(latest_by_lane={}, now=NOW), [])
            self.assertEqual(health.check_health(
                latest_by_lane={"batch_triage": ago(28)}, now=NOW,
            ), [])
            alerts = health.check_health(latest_by_lane={"batch_triage": ago(29)}, now=NOW)
            self.assertEqual([(a.lane, a.kind) for a in alerts], [("batch_triage", "stale")])

    def test_saturation_warns_once_even_when_another_list_failed(self):
        warnings = ["x-list:research saturated new=12 alloc=10",
                    "x-list:markets saturated new=10 alloc=10"]
        alerts = health.check_health(
            latest_by_lane={"x_list": ago(1)},
            lane_runs={"x_list": {"new": 22, "warnings": warnings, "error": "unavailable"}},
            now=NOW,
        )
        self.assertEqual([a.kind for a in alerts], ["warning", "fetch_failed"])
        self.assertIn("2 saturated list(s)", alerts[0].message)
        self.assertTrue(all(warning in alerts[0].message for warning in warnings))

    def test_failed_feeds_warn_while_the_lane_still_counts_as_fetched(self):
        alerts = health.check_health(
            latest_by_lane={"rss": ago(1)},
            lane_runs={"rss": {"new": 3, "updated": 0, "seen": 3,
                               "feed_errors": ["Example feed: HTTP 404"]}},
            now=NOW,
        )
        self.assertEqual([(a.lane, a.kind) for a in alerts], [("rss", "warning")])
        self.assertIn("1 feed(s) failed", alerts[0].message)
        self.assertIn("Example feed: HTTP 404", alerts[0].message)

    def test_github_releases_are_not_staleness_watched(self):
        self.assertEqual(health.check_health(latest_by_lane={"github": ago(500)}, now=NOW), [])


class FreshnessGuardTests(unittest.TestCase):
    """Downstream consumers check the collector's last-success instead of trusting timer offsets."""

    def setUp(self):
        from intel.store import ItemStore
        self.s = ItemStore(":memory:")

    def tearDown(self):
        self.s.close()

    def _now(self, hours_later=0.0):
        return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=hours_later)

    def test_no_runs_yet_warns(self):
        msg = health.freshness_warning(self.s, max_age_hours=14, label="X fetch")
        self.assertIn("no successful collection run", msg)

    def test_fresh_run_is_quiet(self):
        self.s.finish_run(self.s.start_run("x-following"))
        self.assertIsNone(health.freshness_warning(self.s, max_age_hours=14))

    def test_stale_run_warns_with_age(self):
        self.s.finish_run(self.s.start_run("x-following"))
        msg = health.freshness_warning(self.s, max_age_hours=14, now=self._now(20))
        self.assertIn("stale store", msg)
        self.assertIn("20.0h ago", msg)

    def test_source_filter(self):
        self.s.finish_run(self.s.start_run("rss"))              # fresh, but wrong lane
        msg = health.freshness_warning(self.s, max_age_hours=14,
                                       sources=("x-bookmark", "x-following"), label="X fetch")
        self.assertIn("no successful collection run", msg)
        self.assertIsNone(health.freshness_warning(self.s, max_age_hours=14))   # unfiltered: fresh

    def test_failed_runs_do_not_count(self):
        self.s.finish_run(self.s.start_run("x-following"), status="error", error="401")
        msg = health.freshness_warning(self.s, max_age_hours=14)
        self.assertIn("no successful collection run", msg)


if __name__ == "__main__":
    unittest.main()
