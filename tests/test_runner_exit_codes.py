"""Exit-code contracts for fail-open scheduled runners.

The scheduler is the only consumer of these signals: total wipes must fail the unit, while partial
progress and quiet runs remain successful. Runner ``main()`` functions are deliberately not called
because they load the operator's real ``.env``.
"""
from __future__ import annotations

import unittest

from scripts import collect


class CollectExitCode(unittest.TestCase):
    """The collector's wipe signal is lane_runs: {"new": n} on success, {"error": str} on failure."""

    def test_every_lane_errored_is_fatal(self):
        lane_runs = {"rss": {"error": "boom"}, "x_list": {"error": "429"}}
        self.assertEqual(collect._exit_code(lane_runs), 2)

    def test_one_dead_lane_stays_fail_open(self):
        lane_runs = {"rss": {"new": 12}, "x_list": {"error": "429"}}
        self.assertEqual(collect._exit_code(lane_runs), 0)

    def test_quiet_run_with_zero_new_is_not_a_wipe(self):
        # A lane that fetched nothing records new=0, never an error — an idle cycle must stay green.
        lane_runs = {"rss": {"new": 0}, "x_list": {"new": 0}}
        self.assertEqual(collect._exit_code(lane_runs), 0)

    def test_no_lanes_ran_is_success(self):
        self.assertEqual(collect._exit_code({}), 0)


if __name__ == "__main__":
    unittest.main()
