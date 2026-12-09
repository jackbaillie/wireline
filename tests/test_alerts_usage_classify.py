"""Brief usage-alert classification — a prompt-embedded error must not read as quota."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import llm_backend
from intel.alerts import brief_alert_message


class UsageClassifyTests(unittest.TestCase):
    def test_timeout_with_prompt_words_is_not_usage(self):
        # the old bug: TimeoutExpired repr embedded the prompt, whose "rate-limiter" wording tripped
        # the bare-"rate" keyword -> "usage/rate-limit" alert for a plain timeout
        err = "claude -p timed out after 300s (transient; retries next run)"
        res = {"analysed": 19, "failed": 1, "last_error": err}
        self.assertIsNone(brief_alert_message(res))

    def test_real_quota_phrases_still_alert(self):
        for err in ("claude -p exit 1: usage cap reached", "API rate limit exceeded", "quota exhausted",
                    "LLM API error body: 429 Too Many Requests"):
            msg = brief_alert_message({"analysed": 5, "failed": 3, "last_error": err})
            self.assertIsNotNone(msg, err)
            self.assertIn("usage/rate-limit", msg)

    def test_all_failed_still_alerts_without_quota_phrase(self):
        msg = brief_alert_message({"analysed": 0, "failed": 4, "last_error": "broken pipe"})
        self.assertIsNotNone(msg)
        self.assertIn("all briefs failed", msg)

    def test_auth_401_alerts_as_terminal_auth_and_not_as_quota(self):
        # Terminal auth failures must alert even on a partial run, without being tagged as quota.
        err = "example CLI returned an error: HTTP 401: demo credential rejected"
        msg = brief_alert_message({"analysed": 12, "failed": 7, "last_error": err})
        self.assertIsNotNone(msg)
        self.assertIn("auth outage", msg)
        self.assertNotIn("usage/rate-limit", msg)
        self.assertIn("re-login", msg)

    def test_auth_variant_wording_also_classifies_as_auth(self):
        err = "example CLI returned an error: Authentication token missing. Sign in again."
        msg = brief_alert_message({"analysed": 0, "failed": 19, "last_error": err})
        self.assertIsNotNone(msg)
        self.assertIn("auth outage", msg)
        self.assertNotIn("all briefs failed", msg)

    def test_missing_cli_login_alerts_as_terminal_auth_on_partial_run(self):
        err = "codex exec exit 1: No API key found for openai-codex."
        msg = brief_alert_message({"analysed": 12, "failed": 7, "last_error": err})
        self.assertIsNotNone(msg)
        self.assertIn("auth outage", msg)
        self.assertNotIn("usage/rate-limit", msg)

    def test_oneshot_timeout_error_omits_prompt(self):
        prompt = "analyse log-retention policy and rate limits in detail " * 20

        def fake_run(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 300))

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "os.environ", {"LLM_BACKEND": "cli", "LLM_CLI": "claude",
                           "LLM_USAGE_LOG": str(Path(tmp) / "usage.jsonl")},
        ):
            ok, out, err = llm_backend.complete(prompt, purpose="brief", run=fake_run,
                                                timeout=300)
            self.assertTrue((Path(tmp) / "usage.jsonl").exists())  # metered, outside the repo
        self.assertFalse(ok)
        self.assertNotIn("log-retention", err)
        self.assertIn("timed out after 300s", err)


if __name__ == "__main__":
    unittest.main()
