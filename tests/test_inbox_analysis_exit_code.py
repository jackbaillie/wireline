"""The Inbox analysis runner's exit-code contract (`scripts/inbox_analyze._exit_code`).

The exit code is the ONLY failure signal systemd and any exit-code-based check can see. A run in
which every brief call fails can alert the errors channel and still return 0 — then
`ExecMainStatus` is 0, `OnFailure=wireline-alert@` never fires, and the unit looks healthy while
the pipeline produces nothing. These tests pin the resulting rule: a total wipe is fatal,
ordinary partial failure is not.

Importing the runner module is safe (it wires sys.path and imports; `.env` is only read inside
`main()`, so a script main never leaks the real `.env` into the suite).

    PYTHONPATH=src python3 -m unittest discover -s tests
"""

from __future__ import annotations
import io
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout

from unittest import mock
import unittest


from scripts import inbox_analyze as runner


class ExitCode(unittest.TestCase):
    def test_total_wipeout_is_fatal(self):
        # A total wipe: work attempted, nothing analysed.
        self.assertEqual(runner._exit_code({"analysed": 0, "failed": 40}), 2)

    def test_single_attempt_that_failed_is_also_a_wipeout(self):
        self.assertEqual(runner._exit_code({"analysed": 0, "failed": 1}), 2)

    def test_partial_failure_stays_fail_open(self):
        # A typical partial failure: most items analysed, one timeout. Must NOT fail the unit.
        self.assertEqual(runner._exit_code({"analysed": 93, "failed": 1}), 0)

    def test_mostly_failed_but_some_progress_stays_fail_open(self):
        self.assertEqual(runner._exit_code({"analysed": 1, "failed": 39}), 0)

    def test_unrecovered_automatic_delivery_is_fatal(self):
        self.assertEqual(
            runner._exit_code(
                {
                    "analysed": 3,
                    "failed": 0,
                    "automatic_failures": 1,
                }
            ),
            3,
        )

    def test_nothing_to_do_is_success(self):
        # A quiet run with no candidates is normal and must never fail the unit.
        self.assertEqual(runner._exit_code({"analysed": 0, "failed": 0}), 0)

    def test_clean_run_is_success(self):
        self.assertEqual(runner._exit_code({"analysed": 60, "failed": 0}), 0)

    def test_missing_keys_default_to_success(self):
        self.assertEqual(runner._exit_code({}), 0)


class ProjectRoutingDiscovery(unittest.TestCase):
    def setUp(self):
        from intel import brief_engine

        brief_engine._discover_routing.cache_clear()
        self.addCleanup(brief_engine._discover_routing.cache_clear)
        env = mock.patch.dict(os.environ, {"PROJECTS_MAP": __file__})
        env.start()
        self.addCleanup(env.stop)

    def test_discovery_uses_only_described_names_and_preserves_all_targets(self):
        targets = (
            SimpleNamespace(name="lantern", key="workstation:lantern"),
            SimpleNamespace(name="undocumented", key="server:undocumented"),
        )
        discovery = SimpleNamespace(targets=targets, errors={})
        with (
            mock.patch.dict(os.environ, {"PROJECTS_DIR": ""}),
            mock.patch(
                "intel.project_delivery.discover_project_targets",
                return_value=discovery,
            ) as discover,
            mock.patch(
                "intel.brief_engine.load_project_map",
                return_value={"lantern": "AI security review"},
            ),
        ):
            projects, routed_targets = runner._discover_project_routing()

        discover.assert_called_once_with(runner.STACK_ROOT.parent)
        self.assertEqual(projects, ["lantern"])
        self.assertEqual(
            [entry.key for entry in routed_targets],
            ["workstation:lantern", "server:undocumented"],
        )

    def test_discovery_failure_returns_no_routing_vocabulary(self):
        discovery = SimpleNamespace(
            targets=(),
            errors={"workstation": "project discovery failed"},
        )
        output = io.StringIO()
        with (
            mock.patch(
                "intel.project_delivery.discover_project_targets",
                return_value=discovery,
            ),
            mock.patch(
                "intel.brief_engine.load_project_map",
                return_value={"lantern": "AI security review"},
            ),
            redirect_stdout(output),
        ):
            projects, targets = runner._discover_project_routing()

        self.assertEqual((projects, targets), ([], []))
        self.assertIn("discovery failed closed for workstation", output.getvalue())


class UnconfiguredModel(unittest.TestCase):
    def test_default_on_stage_skips_cleanly_without_a_model(self):
        """A fresh install (no model, briefs on by default) skips with one line, exit 0."""
        output = io.StringIO()
        with (
            mock.patch.object(runner, "load_settings"),
            mock.patch.dict(os.environ, {"LLM_BACKEND": "api"}, clear=True),
            mock.patch("intel.store.ItemStore"),
            mock.patch("sys.argv", ["inbox_analyze.py"]),
            mock.patch("intel.inbox_analysis.analyse_store",
                       side_effect=AssertionError("analysed without a model")),
            redirect_stdout(output),
        ):
            self.assertEqual(runner.main(), 0)
        self.assertIn("skipped: no model configured", output.getvalue())
        self.assertIn("wireline.py setup", output.getvalue())


class DryRunOutput(unittest.TestCase):
    def render(self, preview: dict) -> str:
        output = io.StringIO()
        with redirect_stdout(output):
            runner._print_dry_run(preview, cap=20, floor=2.0)
        return output.getvalue()

    def test_dry_run_opens_store_read_only_and_uses_preview_helper(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "intel.sqlite3"
        db.touch()
        store = mock.Mock()
        preview = {
            "mode": "top_scored",
            "picks": [],
        }
        output = io.StringIO()
        with (
            mock.patch.object(runner, "load_settings"),
            mock.patch.dict(os.environ, {"INTEL_DB": str(db)}, clear=True),
            mock.patch(
                "intel.store.ItemStore",
                return_value=store,
            ) as item_store,
            mock.patch(
                "intel.inbox_analysis.preview_brief_selection",
                return_value=preview,
            ) as build_preview,
            mock.patch(
                "sys.argv",
                ["inbox_analyze.py", "--dry-run"],
            ),
            redirect_stdout(output),
        ):
            self.assertEqual(runner.main(), 0)

        item_store.assert_called_once_with(db, read_only=True)
        build_preview.assert_called_once()
        store.close.assert_called_once_with()

    def test_queue_preview_does_not_claim_an_exact_final_selection(self):
        text = self.render(
            {
                "mode": "queue",
                "saves": [],
                "auto_floor": [],
                "auto_floor_value": 8.0,
                "backlog": [],
                "model_candidates": [],
            }
        )
        self.assertIn("deliberate saves (would analyse)", text)
        self.assertIn("auto-floor admissions", text)
        self.assertIn("backlog admissions", text)
        self.assertIn("fresh candidates the model would judge", text)
        self.assertIn(
            "final analysis count is unknown because the model was not called", text
        )
        self.assertNotIn("would analyse 0 item(s)", text)

    def test_listwise_preview_separates_saves_from_candidates(self):
        text = self.render(
            {
                "mode": "listwise",
                "saves": [],
                "model_candidates": [],
            }
        )
        self.assertIn("deliberate saves (would analyse)", text)
        self.assertIn("candidates the model would select from", text)
        self.assertIn(
            "final analysis count is unknown because the model was not called", text
        )




class NewsletterDeliveryIntegration(unittest.TestCase):
    def test_newsletter_off_or_unset_skips_synthesis_and_fanout(self):
        for environment in ({}, {"NEWSLETTER_ENABLED": "0"}):
            with self.subTest(environment=environment):
                store = mock.Mock()
                with (
                    mock.patch.dict(os.environ, environment, clear=True),
                    mock.patch.object(runner, "_newsletter_window_open") as window,
                    mock.patch("intel.newsletter.run_newsletter") as synthesize,
                    mock.patch.object(runner, "_fanout_newsletter") as fanout,
                ):
                    runner._post_newsletter(store)

                window.assert_not_called()
                synthesize.assert_not_called()
                fanout.assert_not_called()

    def test_newsletter_window_reuses_existing_hours_knob(self):
        with mock.patch.dict(os.environ, {"NEWSLETTER_HOURS": "4-14"}, clear=True):
            self.assertTrue(
                runner._newsletter_window_open(SimpleNamespace(hour=8))
            )
            self.assertFalse(
                runner._newsletter_window_open(SimpleNamespace(hour=19))
            )

    def test_email_and_telegram_both_receive_the_blocks(self):
        email_config = SimpleNamespace(to_addr="operator@example.test")
        telegram_config = SimpleNamespace(chat_push="push")
        with (
            mock.patch(
                "intel.email_delivery.EmailConfig.from_env",
                return_value=email_config,
            ),
            mock.patch(
                "intel.email_delivery.send_newsletter_email",
                return_value=True,
            ) as send_email,
            mock.patch(
                "intel.telegram_delivery.TelegramConfig.from_env",
                return_value=telegram_config,
            ),
            mock.patch(
                "intel.telegram_delivery.send_push",
                return_value=[1],
            ) as send_push,
        ):
            result = runner._fanout_newsletter(
                ["## New in the past 24 hours\n\n1. **Story**"],
                subject="Daily Brief",
            )

        self.assertTrue(result["email_sent"])
        self.assertTrue(result["telegram_sent"])
        send_email.assert_called_once_with(
            ["## New in the past 24 hours\n\n1. **Story**"],
            subject="Daily Brief",
            config=email_config,
        )
        send_push.assert_called_once_with(
            ["## New in the past 24 hours\n\n1. **Story**"],
            config=telegram_config,
        )



if __name__ == "__main__":
    unittest.main()
