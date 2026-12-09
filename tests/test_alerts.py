"""Tests for provider-failure alerts — pure decision logic + best-effort posting (offline).

    PYTHONPATH=src python3 -m unittest tests.test_alerts -v
"""

import html
import json
import urllib.error
import os
import unittest
from unittest import mock

from intel import alerts
from intel.llm_backend import ProviderError


class _Pass:
    """Stand-in for a ProfileScorer/Condenser after a *_store run."""
    def __init__(self, *, attempted=0, failures=0, error=None):
        self.last_attempted = attempted
        self.last_failures = failures
        self.last_provider_error = error


class AlertErrorTests(unittest.TestCase):
    ENV = {
        "TELEGRAM_ENABLED": "1", "TELEGRAM_BOT_TOKEN": "test-token",
        "TELEGRAM_FORUM_CHAT_ID": "-100", "TELEGRAM_TOPIC_ERRORS": "97",
        "TELEGRAM_TOPIC_URGENT": "3", "TELEGRAM_CHAT_ID_PUSH": "push-chat",
    }

    def setUp(self):
        self.env = mock.patch.dict(os.environ, self.ENV, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.sender = mock.patch.object(alerts.telegram_delivery, "send_message", return_value=1)
        self.send = self.sender.start()
        self.addCleanup(self.sender.stop)
        self.discord_patch = mock.patch("intel.delivery.post_to_discord")
        self.discord = self.discord_patch.start()
        self.addCleanup(self.discord_patch.stop)

    def test_posts_only_to_configured_errors_thread_and_escapes_html(self):
        self.assertTrue(alerts.alert_error("failure: <bad> & other"))
        self.send.assert_called_once_with(
            "-100", "failure: &lt;bad&gt; &amp; other", bot_token="test-token", thread_id=97,
        )
        self.discord.assert_not_called()

    def test_missing_errors_topic_refuses_delivery_even_with_other_routes(self):
        os.environ.pop("TELEGRAM_TOPIC_ERRORS")
        os.environ["ERRORS_WEBHOOK_URL"] = "https://example.invalid/obsolete"
        self.assertFalse(alerts.alert_error("boom", log=lambda *_: None))
        self.send.assert_not_called()
        self.discord.assert_not_called()

    def test_missing_or_disabled_configuration_does_not_send(self):
        no_chat = {"TELEGRAM_FORUM_CHAT_ID": "", "TELEGRAM_CHAT_ID_PUSH": ""}
        for env in ({"TELEGRAM_ENABLED": "0"}, {"TELEGRAM_BOT_TOKEN": ""}, no_chat,
                    {"TELEGRAM_TOPIC_ERRORS": "invalid"}, {"TELEGRAM_TOPIC_ERRORS": "0"},
                    {"TELEGRAM_TOPIC_ERRORS": "-1"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertFalse(alerts.alert_error("boom", log=lambda *_: None))
        self.send.assert_not_called()
        self.discord.assert_not_called()

    def test_without_forum_group_posts_to_the_push_chat(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_FORUM_CHAT_ID": "", "TELEGRAM_TOPIC_ERRORS": ""}):
            self.assertTrue(alerts.alert_error("boom"))
        self.send.assert_called_once_with("push-chat", "<b>ERROR</b>\nboom", bot_token="test-token")

    def test_failure_logs_only_class_or_status_not_sensitive_exception(self):
        url = "https://api.telegram.org/bot123456:" + "x" * 35 + "/sendMessage"
        for exc, reason in (
            (RuntimeError(url), "RuntimeError"),
            (ValueError(url), "ValueError"),
            (urllib.error.HTTPError(url, 403, url, {}, None), "HTTP 403"),
        ):
            with self.subTest(reason=reason):
                self.send.side_effect = exc
                logged = []
                self.assertFalse(alerts.alert_error("boom", log=logged.append))
                self.assertIn(reason, logged[0])
                self.assertNotIn(url, logged[0])
                self.assertNotIn("api.telegram.org", logged[0])
        self.discord.assert_not_called()

    def test_zero_sent_is_failure(self):
        self.send.return_value = 0
        self.assertFalse(alerts.alert_error("boom", log=lambda *_: None))

    def test_secret_bearing_urls_and_keys_are_not_forwarded(self):
        token = "123456:" + "x" * 35
        webhook = "https://discord.com/api/" + "webhooks/123/" + "webhook-secret"
        key = "sk-or-v1-" + "a" * 40
        message = (f"https://api.telegram.org/bot{token}/sendMessage {webhook} "
                   f"https://example.invalid/path?access_token=query-secret&foo=ok {key}")
        self.assertTrue(alerts.alert_error(message))
        sent = self.send.call_args.args[1]
        for secret in (token, webhook, "query-secret", key):
            self.assertNotIn(secret, sent)
        self.assertIn("REDACTED", sent)

    def test_pretruncated_and_unknown_secret_urls_are_omitted(self):
        userinfo = ":".join(("user", "pass" + "word"))
        message = ("provider failed: https://api.telegram.org/bot123456:partial-token "
                   "https://" + userinfo + "@example.invalid/path/private-credential")
        self.assertTrue(alerts.alert_error(message))
        sent = self.send.call_args.args[1]
        for detail in ("partial-token", "password", "private-credential", "https://"):
            self.assertNotIn(detail, sent)

    def test_dynamic_detail_is_bounded_even_after_html_expansion(self):
        self.assertTrue(alerts.alert_error("&" * 10000))
        sent = self.send.call_args.args[1]
        self.assertLessEqual(len(sent), alerts.telegram_delivery.LIMIT)
        self.assertLessEqual(len(html.unescape(sent)), alerts.MAX_CHARS)
        self.assertTrue(sent.endswith("…"))

    def test_telegram_on_ignores_the_discord_webhook(self):
        with mock.patch.dict(os.environ, {"DIGEST_WEBHOOK_URL": "https://discord.invalid/hook"}):
            self.assertTrue(alerts.alert_error("boom"))
        self.send.assert_called_once()
        self.discord.assert_not_called()


class DiscordAlertErrorTests(unittest.TestCase):
    """Telegram off and ``DIGEST_WEBHOOK_URL`` set: error alerts go to that webhook."""

    WEBHOOK = "https://discord.invalid/api/hook-secret"

    def setUp(self):
        env = mock.patch.dict(os.environ, {"DIGEST_WEBHOOK_URL": self.WEBHOOK}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        posts = mock.patch("intel.delivery.urllib.request.urlopen")
        self.urlopen = posts.start()
        self.addCleanup(posts.stop)

    def test_posts_once_bounded_without_mentions(self):
        self.assertTrue(alerts.alert_error("@everyone collect failed " + "x" * 5000))
        self.urlopen.assert_called_once()
        request = self.urlopen.call_args.args[0]
        self.assertEqual(request.full_url, self.WEBHOOK)
        payload = json.loads(request.data)
        self.assertTrue(payload["content"].startswith("**ERROR**\n@everyone collect failed"))
        self.assertLessEqual(len(payload["content"]), 2000)
        self.assertEqual(payload["allowed_mentions"], {"parse": []})

    def test_failed_post_is_reported_without_the_webhook_url(self):
        self.urlopen.side_effect = urllib.error.HTTPError(self.WEBHOOK, 500, self.WEBHOOK, {}, None)
        logged = []
        self.assertFalse(alerts.alert_error("boom", log=logged.append))
        self.assertEqual(logged, ["[alert] Discord alert send failed: HTTP 500"])

    def test_no_destination_sends_nothing(self):
        with mock.patch.dict(os.environ, {"DIGEST_WEBHOOK_URL": ""}):
            self.assertFalse(alerts.alert_error("boom", log=lambda *_: None))
        self.urlopen.assert_not_called()


class ProviderMessageTests(unittest.TestCase):
    def test_terminal_error_alerts(self):
        p = _Pass(attempted=100, failures=1,
                  error=ProviderError("openrouter out of credits", status=402, terminal=True))
        msg = alerts.provider_alert_message(p, provider="Scorer")
        self.assertIsNotNone(msg)
        self.assertIn("Scorer", msg)
        self.assertIn("out of credits", msg)

    def test_batch_wide_failure_alerts_even_if_transient(self):
        p = _Pass(attempted=10, failures=8,
                  error=ProviderError("openrouter rate-limited", status=429, terminal=False))
        self.assertIsNotNone(alerts.provider_alert_message(p, provider="Condense"))

    def test_single_flaky_item_is_not_an_outage(self):
        p = _Pass(attempted=100, failures=1,
                  error=ProviderError("openrouter rate-limited", status=429, terminal=False))
        self.assertIsNone(alerts.provider_alert_message(p, provider="Scorer"))

    def test_clean_run_no_alert(self):
        self.assertIsNone(alerts.provider_alert_message(_Pass(attempted=50), provider="Scorer"))


class BriefMessageTests(unittest.TestCase):
    def test_usage_error_alerts(self):
        msg = alerts.brief_alert_message(
            {"analysed": 5, "failed": 3,
             "last_error": "claude -p exit 1: You have hit your ChatGPT usage limit"})
        self.assertIsNotNone(msg)
        self.assertIn("usage/rate-limit", msg)

    def test_all_failed_alerts(self):
        msg = alerts.brief_alert_message(
            {"analysed": 0, "failed": 4, "last_error": "claude -p exit 1: agent error"})
        self.assertIsNotNone(msg)
        self.assertIn("all briefs failed", msg)

    def test_benign_partial_failure_no_alert(self):
        # a few agent failures amid successes, not usage-related -> not an outage
        self.assertIsNone(alerts.brief_alert_message(
            {"analysed": 18, "failed": 2, "last_error": "claude -p exit 1: agent error"}))

    def test_bare_exit_code_is_not_a_usage_signal(self):
        # A bare exit code is no usage convention; only the provider's wording counts.
        self.assertIsNone(alerts.brief_alert_message(
            {"analysed": 18, "failed": 2, "last_error": "claude -p exit 2: exit 2"}))

    def test_no_error_no_alert(self):
        self.assertIsNone(alerts.brief_alert_message(
            {"analysed": 20, "failed": 0, "last_error": None}))


if __name__ == "__main__":
    unittest.main()
