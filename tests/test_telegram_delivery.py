"""Tests for Telegram delivery — render + chunk + Bot API send (offline, fake urlopen).

    PYTHONPATH=src python3 -m unittest tests.test_telegram_delivery -v
"""

import io
import json
import os
import unittest
import urllib.error
from types import SimpleNamespace
from unittest import mock

from intel import telegram_delivery as td
from intel.telegram_delivery import TelegramConfig


class RenderTests(unittest.TestCase):
    def test_heading_bullet_bold_link_to_tg_html(self):
        out = td.md_to_tg_html([
            "## Findings\n### A stable method\n- point **one**\n"
            "- [docs](https://x/y)"
        ])
        self.assertIn("<b>Findings</b>", out)
        self.assertIn("<b>A stable method</b>", out)
        self.assertNotIn("###", out)
        self.assertIn("• point <b>one</b>", out)
        self.assertIn(f'<a href="https://x/y">{td.ARROW}</a>', out)   # "docs" is a generic label

    def test_escapes_special_chars(self):
        out = td.md_to_tg_html(["a < b & c > d"])
        self.assertIn("a &lt; b &amp; c &gt; d", out)

    def test_generic_link_labels_become_an_arrow_and_real_labels_survive(self):
        # a bullet ending in the word "Source" is noise on a phone; a real label is kept.
        out = td.md_to_tg_html(["- fact one [Source](https://a/b)\n- fact two [Release notes](https://c/d)"])
        self.assertIn(f'<a href="https://a/b">{td.ARROW}</a>', out)
        self.assertIn('<a href="https://c/d">Release notes</a>', out)

    def test_push_header_has_no_decorative_emoji(self):
        self.assertEqual(td.header("cloud sec", "Wed 16 Sep"), "<b>CLOUD SEC</b>  Wed 16 Sep")
        self.assertEqual(td.header("decision"), "<b>DECISION</b>")


class ChunkTests(unittest.TestCase):
    def test_short_single_chunk(self):
        self.assertEqual(td.split_text("hello"), ["hello"])

    def test_empty(self):
        self.assertEqual(td.split_text("   "), [])

    def test_splits_on_paragraph_boundary(self):
        a, b = "a" * 3000, "b" * 3000          # 6000+ combined -> two chunks on the blank line
        chunks = td.split_text(f"{a}\n\n{b}")
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= td.LIMIT for c in chunks))
        self.assertTrue(chunks[0].startswith("a"))
        self.assertTrue(chunks[1].startswith("b"))

    def test_hard_slices_giant_paragraph(self):
        chunks = td.split_text("x" * (td.LIMIT * 2 + 10))
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= td.LIMIT for c in chunks))
        self.assertEqual(sum(len(c) for c in chunks), td.LIMIT * 2 + 10)


def _ok_resp():
    cm = mock.MagicMock()
    cm.__enter__.return_value = io.BytesIO(b'{"ok":true,"result":{"message_id":5}}')
    cm.__exit__.return_value = False
    return cm


class SendTests(unittest.TestCase):
    def test_sends_each_chunk(self):
        calls = []

        def _urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode()))
            return _ok_resp()

        n = td.send_message("123", "a" * (td.LIMIT + 100), bot_token="T", _urlopen=_urlopen)
        self.assertEqual(n, [5, 5])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["chat_id"], "123")
        self.assertEqual(calls[0]["parse_mode"], "HTML")

    def test_empty_chat_or_text_noop(self):
        self.assertEqual(td.send_message("", "hi", bot_token="T", _urlopen=lambda *a, **k: 1 / 0), [])
        self.assertEqual(td.send_message("1", "  ", bot_token="T", _urlopen=lambda *a, **k: 1 / 0), [])

    def test_retries_on_429_then_succeeds(self):
        state = {"n": 0}
        slept = []

        def _urlopen(req, timeout=None):
            state["n"] += 1
            if state["n"] == 1:
                raise urllib.error.HTTPError("u", 429, "slow down", {"Retry-After": "0"}, io.BytesIO(b""))
            return _ok_resp()

        n = td.send_message("1", "hi", bot_token="T", _urlopen=_urlopen, _sleep=slept.append)
        self.assertEqual(n, [5])
        self.assertEqual(state["n"], 2)       # failed once, retried once
        self.assertEqual(len(slept), 1)

    def test_non_429_raises(self):
        def _urlopen(req, timeout=None):
            raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b""))
        with self.assertRaises(urllib.error.HTTPError):
            td.send_message("1", "hi", bot_token="T", _urlopen=_urlopen)

    def test_reply_markup_rides_on_the_final_chunk_only(self):
        calls = []

        def _urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode()))
            return _ok_resp()

        markup = {"inline_keyboard": [[{"text": "1 ✅ Done", "callback_data": "om1:done:inbox:a"}]]}
        td.send_message("1", "a" * (td.LIMIT + 100), bot_token="T", reply_markup=markup,
                        _urlopen=_urlopen)
        self.assertNotIn("reply_markup", calls[0])
        self.assertEqual(calls[1]["reply_markup"], markup)


class BotApiTests(unittest.TestCase):
    def _urlopen(self, payload: bytes, calls: list):
        def _open(req, timeout=None):
            calls.append((req.full_url.rsplit("/", 1)[1], json.loads(req.data.decode()), timeout))
            cm = mock.MagicMock()
            cm.__enter__.return_value = io.BytesIO(payload)
            cm.__exit__.return_value = False
            return cm
        return _open


class IPv4TransportTests(unittest.TestCase):
    def test_bot_api_requests_resolve_ipv4_only_with_verified_tls(self):
        import inspect
        import socket
        import ssl

        asked = []

        def getaddrinfo(host, port, family=0, type=0, *args, **kwargs):
            asked.append((host, port, family, type))
            raise socket.gaierror("no resolver in tests")

        with mock.patch.object(td.socket, "getaddrinfo", getaddrinfo):
            with self.assertRaises(urllib.error.URLError):
                td.urlopen_ipv4("https://api.telegram.org/botX/getMe", timeout=5)
        self.assertEqual(asked, [("api.telegram.org", 443, socket.AF_INET, socket.SOCK_STREAM)])
        handler = next(h for h in td._OPENER.handlers if isinstance(h, td._IPv4HTTPSHandler))
        self.assertTrue(handler._context.check_hostname)
        self.assertEqual(handler._context.verify_mode, ssl.CERT_REQUIRED)
        for helper in (td.send_message, td._call):
            self.assertIs(inspect.signature(helper).parameters["_urlopen"].default, td.urlopen_ipv4)


class TopicTests(unittest.TestCase):
    def _cfg(self, **kw):
        return TelegramConfig(bot_token="T", forum_chat="-100", topic_threads={"technology": 7, "urgent": 3}, **kw)

    def _send(self, topic, cfg):
        calls = []

        def _urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode()))
            return _ok_resp()

        n = td.send_topic(topic, "a" * (td.LIMIT + 100), config=cfg, _urlopen=_urlopen)
        return n, calls

    def test_topic_posts_into_its_forum_thread_on_every_chunk(self):
        n, calls = self._send("technology", self._cfg())
        self.assertEqual(n, [5, 5])
        self.assertEqual([(c["chat_id"], c["message_thread_id"]) for c in calls], [("-100", 7)] * 2)

    def test_errors_posts_to_configured_thread_on_every_chunk(self):
        cfg = TelegramConfig(bot_token="T", forum_chat="-100", topic_threads={"errors": 97})
        n, calls = self._send("errors", cfg)
        self.assertEqual(n, [5, 5])
        self.assertEqual([(c["chat_id"], c["message_thread_id"]) for c in calls], [("-100", 97)] * 2)

    def test_general_is_the_forum_chat_without_a_thread(self):
        _, calls = self._send("general", self._cfg())
        self.assertEqual(calls[0]["chat_id"], "-100")
        self.assertNotIn("message_thread_id", calls[0])

    def test_unknown_topic_missing_thread_or_forum_raise_before_sending(self):
        unconfigured = TelegramConfig(bot_token="T", forum_chat="-100", topic_threads={"markets": 7})
        no_forum = TelegramConfig(bot_token="T", chat_push="-42", topic_threads={"technology": 7})
        for topic, cfg in (("news", self._cfg()), ("markets", unconfigured),
                           ("security", self._cfg()), ("errors", self._cfg()),
                           ("technology", no_forum), ("general", no_forum),
                           ("urgent", TelegramConfig(bot_token="T"))):
            with self.subTest(topic=topic), self.assertRaises(ValueError):
                self._send(topic, cfg)

    def test_without_forum_urgent_and_errors_go_to_the_push_chat_with_a_header(self):
        cfg = TelegramConfig(bot_token="T", chat_push="-42", chat_saves="-7")
        for topic, label in (("urgent", "URGENT"), ("errors", "ERROR")):
            with self.subTest(topic=topic):
                _, calls = self._send(topic, cfg)
                self.assertEqual({c["chat_id"] for c in calls}, {"-42"})
                self.assertTrue(calls[0]["text"].startswith(f"<b>{label}</b>\n"))
                self.assertFalse(any("message_thread_id" in c for c in calls))

    def test_topics_are_reserved_then_configured_then_general(self):
        self.assertEqual(td.TOPICS, ("urgent", "errors", "technology", "security", "general"))
        self.assertEqual(td.topic_env_var("technology"), "TELEGRAM_TOPIC_TECHNOLOGY")

    def test_from_env_reads_forum_and_numeric_thread_ids_only(self):
        env = {"TELEGRAM_ENABLED": "1", "TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_FORUM_CHAT_ID": "-100",
               "TELEGRAM_TOPIC_URGENT": "3", "TELEGRAM_TOPIC_TECHNOLOGY": "x",
               "TELEGRAM_TOPIC_SECURITY": "12", "TELEGRAM_TOPIC_MARKETS": "8",
               "TELEGRAM_TOPIC_ERRORS": "97", "TELEGRAM_TOPIC_GENERAL": "5"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = TelegramConfig.from_env()
        self.assertEqual(cfg.forum_chat, "-100")
        self.assertEqual(cfg.topic_threads, {"urgent": 3, "security": 12, "errors": 97})

    def test_render_topic_push_bolds_the_headline_and_bullets_the_rest(self):
        html = td.render_topic_push("**Exchange cuts fees**\n- Taker fee 0% (claimed). [Source](https://a/b)")
        self.assertEqual(html, "<b>Exchange cuts fees</b>\n• Taker fee 0% (claimed). "
                               f'<a href="https://a/b">{td.ARROW}</a>')


class SurfaceTests(unittest.TestCase):
    def _cfg(self, **kw):
        base = dict(bot_token="T", chat_push="", chat_saves="", chat_firehose="")
        base.update(kw)
        return TelegramConfig(**base)

    def test_push_noop_without_chat(self):
        blocks = ["## New in the past 24 hours\n1. **Story**"]
        self.assertEqual(td.send_push(blocks, config=self._cfg()), [])

    def test_push_sends_nothing_without_newsletter_sections(self):
        cfg = self._cfg(chat_push="99")
        with mock.patch.object(td, "send_message", lambda *a, **k: self.fail("must not send")):
            self.assertEqual(td.send_push(["# Title only", "Plain paragraph."], config=cfg), [])

    def test_push_editorial_format_headlines_links_and_actions(self):
        blocks = [
            "# Newsletter — 2026-07-26",
            "## New in the past 24 hours\n"
            "1. **Opus 5 released**\nBody facts here. **Why you care:** ties to your setup.\n"
            "Source: [AWS notes](https://aws.example/opus5)\n"
            "2. **Bridge drained for $24M**\nNo link in this one.",
            "## Still relevant\n1. **Validator rotation incomplete**\nDetail. [vote](https://gov.example/84)",
            "## Worth acting on today\n- Audit retry handling\n- Flag bridge integrations",
        ]
        sent = {}
        cfg = self._cfg(chat_push="99")
        with mock.patch.object(td, "send_message", lambda cid, text, **k: sent.update({"t": text}) or 1):
            n = td.send_push(blocks, config=cfg)
        self.assertEqual(n, 1)
        t = sent["t"]
        self.assertIn('<a href="https://aws.example/opus5">Opus 5 released</a>', t)
        self.assertIn("• Bridge drained for $24M", t)               # no-link story stays plain
        self.assertIn("Still relevant", t)
        self.assertIn('<a href="https://gov.example/84">Validator rotation incomplete</a>', t)
        self.assertIn("Do today", t)
        self.assertIn("• Audit retry handling", t)
        self.assertIn("<b>NEWSLETTER</b>", t)
        self.assertNotIn("Body facts here", t)                      # push is headlines, not bodies
        self.assertNotIn("Why you care", t)

    def test_push_editorial_drops_empty_sections(self):
        blocks = ["## New in the past 24 hours\n1. **Only story**\nText."]
        sent = {}
        cfg = self._cfg(chat_push="99")
        with mock.patch.object(td, "send_message", lambda cid, text, **k: sent.update({"t": text}) or 1):
            td.send_push(blocks, config=cfg)
        self.assertIn("• Only story", sent["t"])
        self.assertNotIn("Still relevant", sent["t"])
        self.assertNotIn("Do today", sent["t"])

    def test_saves_one_message_per_entry(self):
        cfg = self._cfg(chat_saves="55")
        item = SimpleNamespace(title="Cool save", url="https://x/1")
        calls = []
        with mock.patch.object(td, "send_message", lambda cid, text, **k: calls.append((cid, text)) or [1]):
            n = td.send_saves([(item, "brief body")], config=cfg)
        self.assertEqual(n, [1])
        self.assertEqual(calls[0][0], "55")
        self.assertIn("Cool save", calls[0][1])
        self.assertIn("brief body", calls[0][1])

    def test_firehose_only_with_chat(self):
        self.assertEqual(td.send_firehose(["[7] rss · x"], config=self._cfg()), [])
        cfg = self._cfg(chat_firehose="77")
        with mock.patch.object(td, "send_message", lambda cid, text, **k: 1):
            self.assertEqual(td.send_firehose(["[7] rss · x"], config=cfg), 1)


class ConfigTests(unittest.TestCase):
    def test_none_when_disabled(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_ENABLED": "0", "TELEGRAM_BOT_TOKEN": "T"}, clear=True):
            self.assertIsNone(TelegramConfig.from_env())

    def test_none_without_token(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_ENABLED": "1"}, clear=True):
            self.assertIsNone(TelegramConfig.from_env())

    def test_builds(self):
        env = {"TELEGRAM_ENABLED": "1", "TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID_PUSH": "9"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = TelegramConfig.from_env()
        self.assertEqual(cfg.bot_token, "T")
        self.assertEqual(cfg.chat_push, "9")


if __name__ == "__main__":
    unittest.main()
