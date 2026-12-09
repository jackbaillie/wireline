"""Offline systemd OnFailure handler tests; no dotenv reads, network, or journal commands."""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from intel import telegram_delivery
from intel.alerts import MAX_CHARS


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "intel_alert.py"
_SPEC = importlib.util.spec_from_file_location("intel_alert_script", SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"could not load alert script from {SCRIPT_PATH}")
intel_alert = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(intel_alert)


class SystemdAlertTests(unittest.TestCase):
    invocation = "0123456789abcdef0123456789abcdef"

    def diagnostics(self, messages, *, invocation=None):
        invocation = self.invocation if invocation is None else invocation
        def run(args, **kwargs):
            if args[0] == "systemctl":
                return subprocess.CompletedProcess(args, 0, stdout=(
                    f"Result=exit-code\nExecMainStatus=1\nInvocationID={invocation}\n"))
            # journalctl JSON replaces long fields with null unless --all is requested.
            return subprocess.CompletedProcess(args, 0, stdout="\n".join(
                json.dumps({
                    "MESSAGE": message if "--all" in args or len(message.encode()) <= 4096 else None,
                    "SYSLOG_IDENTIFIER": "python3",
                }) for message in messages
            ))
        return mock.patch.object(intel_alert.subprocess, "run", side_effect=run)

    def test_partial_triage_keeps_counts_and_failure_cause(self):
        messages = [
            "[fixture] ordinary progress that should not be included",
            "[inbox] inbox:0123456789abcdef0123: automatic refresh failed: "
            "Sample note has no prior version",
            "[triage] run 1 ok in 2s: items=8 counts={'proposal': 3} carried=0 "
            "proposals=3 urgent_sent=0 urgent_failed=0 mirror_failed=0 "
            "automatic=2 automatic_failed=1 warnings=0",
            "[triage] digest summary: pushes=0 fragment_chars=10",
        ]
        with self.diagnostics(messages):
            message = intel_alert.build_failure_message("test-triage.service")
        self.assertIn("8 processed", message)
        self.assertIn("2 filed", message)
        self.assertIn("1 filing failed", message)
        self.assertIn("Sample note has no prior version", message)
        self.assertIn("result=exit-code", message)
        self.assertIn("exit=1", message)
        self.assertNotIn("ordinary progress", message)
        self.assertNotIn("digest summary", message)

    def test_json_summary_surfaces_ssh_cause_without_dumping_output(self):
        payload = {
            "consumed_ids": ["irrelevant-input-id"] * 300,
            "errors": [
                "result push failed: PushError: git push exit 1 for "
                "sample/result.md: git@git.example.invalid: Permission denied (publickey).\n"
                "fatal: Could not read from example repository.",
            ],
            "model_status": "validated", "ok": False,
        }
        for messages in ([json.dumps(payload)], json.dumps(payload, indent=2).splitlines()):
            with self.subTest(pretty=len(messages) > 1), self.diagnostics(messages):
                message = intel_alert.build_failure_message("test-analysis.service")
            self.assertIn("result push failed", message)
            self.assertIn("Permission denied (publickey)", message)
            self.assertNotIn("irrelevant-input-id", message)
            self.assertNotIn("model_status", message)

    def test_journal_is_bounded_and_scoped_to_current_invocation_only(self):
        with self.diagnostics(["current run failed: current cause"]) as run:
            message = intel_alert.build_failure_message("test-failed.service")
        command = run.call_args_list[1].args[0]
        self.assertIn(f"_SYSTEMD_INVOCATION_ID={self.invocation}", command)
        self.assertIn("--lines=50", command)
        self.assertNotIn("-u", command)
        self.assertIn("current cause", message)
        for call in run.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertLessEqual(call.kwargs["timeout"], 5)
        for invocation in ("", "invalid"):
            with self.subTest(invocation=invocation), self.diagnostics(
                ["old run failed: stale cause"], invocation=invocation,
            ) as run:
                message = intel_alert.build_failure_message("test-failed.service")
            run.assert_called_once()
            self.assertIn("test-failed.service FAILED", message)
            self.assertNotIn("stale cause", message)
            self.assertIn("systemctl status", message)

    def test_unavailable_diagnostics_preserve_generic_alert(self):
        failures = [
            FileNotFoundError("systemctl"),
            subprocess.TimeoutExpired("systemctl", 3),
            subprocess.CalledProcessError(1, "systemctl"),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), \
                 mock.patch.object(intel_alert.subprocess, "run", side_effect=failure):
                message = intel_alert.build_failure_message("test-failed.service")
            self.assertIn("test-failed.service FAILED", message)
            self.assertIn("Diagnostics unavailable", message)
            self.assertIn("systemctl status", message)
        with self.diagnostics([]) as run:
            run.side_effect = [
                subprocess.CompletedProcess([], 0, stdout=(
                    f"Result=exit-code\nExecMainStatus=1\nInvocationID={self.invocation}\n")),
                subprocess.TimeoutExpired("journalctl", 3),
            ]
            message = intel_alert.build_failure_message("test-failed.service")
        self.assertIn("result=exit-code", message)
        self.assertIn("Diagnostics unavailable", message)

    def test_no_logged_cause_points_to_same_invocation(self):
        with self.diagnostics(["ordinary successful progress"]):
            message = intel_alert.build_failure_message("test-failed.service")
        self.assertIn(f"journalctl _SYSTEMD_INVOCATION_ID={self.invocation}", message)
        self.assertNotIn("ordinary successful progress", message)

    def test_shared_redaction_and_alert_bound_apply_to_diagnostics(self):
        with self.diagnostics([
            "request failed: https://example.invalid/?token=secret-value " + "detail " * 200,
        ]):
            message = intel_alert.build_failure_message("test-failed.service")
        self.assertNotIn("secret-value", message)
        self.assertIn("[REDACTED:url]", message)
        self.assertLessEqual(len(message), MAX_CHARS)

    def test_common_sink_controls_exit_status_after_environment_load(self):
        for sent, expected in ((True, 0), (False, 1)):
            with self.subTest(sent=sent):
                events = []

                def load(_path):
                    events.append("loaded")

                def send(message, **kwargs):
                    self.assertEqual(events, ["loaded"])
                    self.assertIn("test-failed.service", message)
                    self.assertIn("systemd OnFailure", message)
                    self.assertIn("Diagnostics unavailable", message)
                    return sent

                with mock.patch.object(intel_alert, "load_settings", side_effect=load), \
                     mock.patch.object(intel_alert, "alert_error", side_effect=send) as sink, \
                     mock.patch.object(sys, "argv", ["intel_alert.py", "test-failed.service"]), \
                     mock.patch.object(intel_alert.subprocess, "run", side_effect=OSError):
                    self.assertEqual(intel_alert.main(), expected)
                sink.assert_called_once()

    def test_real_shared_sink_routes_failed_unit_to_errors_only(self):
        env = {
            "TELEGRAM_ENABLED": "1", "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_FORUM_CHAT_ID": "-100", "TELEGRAM_TOPIC_ERRORS": "97",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(intel_alert, "load_settings"), \
             mock.patch.object(intel_alert.subprocess, "run", side_effect=OSError), \
             mock.patch.object(sys, "argv", ["intel_alert.py", "test-failed.service"]), \
             mock.patch.object(telegram_delivery, "send_message", return_value=1) as send, \
             mock.patch("intel.delivery.post_to_discord") as discord:
            self.assertEqual(intel_alert.main(), 0)
            send.assert_called_once()
            self.assertEqual(send.call_args.args[0], "-100")
            self.assertEqual(send.call_args.kwargs["thread_id"], 97)
            self.assertIn("test-failed.service", send.call_args.args[1])
            os.environ.pop("TELEGRAM_TOPIC_ERRORS")
            self.assertEqual(intel_alert.main(), 1)
            self.assertEqual(send.call_count, 1)
            discord.assert_not_called()


if __name__ == "__main__":
    unittest.main()
