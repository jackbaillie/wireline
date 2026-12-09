"""Tests for email delivery — markdown->HTML render + SMTP send (offline, fake transport).

    PYTHONPATH=src python3 -m unittest tests.test_email_delivery -v
"""

import json
import os
import smtplib
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from intel import email_delivery as ed
from intel.email_delivery import EmailConfig

FIXTURE_BLOCKS = [
    "## New in the past 24 hours",
    "1. **Moonmoth releases a foldable lantern for cardboard observatories**",
    (
        "The fictional Moonmoth lantern folds flat between sessions and uses paper filters "
        "to switch between star charts."
    ),
    "**Why you care:** A flatter lantern leaves more room in the sample equipment case.",
    "Source: [Moonmoth release notes](https://example.com/foldable-lantern)",
    "2. **The Clockwork Library opens a return desk staffed by paper cranes**",
    (
        "In the example library, the cranes sort picture books into three bins. "
        "A cardboard owl delivers the bins to the shelves."
    ),
    "**Why you care:** The new desk gives the sample library a second place to accept returns.",
    "Source: [Library announcement](https://example.com/paper-crane-desk)",
    "3. **Acorn Fair adds a category for miniature rain gauges**",
    (
        "The fictional fair will judge rain gauges made from thimbles and buttons. "
        "Each entry must fit inside a matchbox."
    ),
    "**Why you care:** The new category gives the sample craft club a project for its next meeting.",
    "Source: [Fair rules](https://example.com/thimble-gauges)",
    "## Still relevant",
    "1. **The Jelly Castle still needs a ramp for its toy drawbridge**",
    (
        "The fictional castle reopened its north gate, but the model carts still need a ramp "
        "to cross the final step."
    ),
    "**Why you care:** The sample route is still unsuitable for carts.",
    "Source: [Model castle access note](https://example.com/toy-drawbridge)",
    "## Saved by you",
    "1. **A field guide to spotted paper dragons**",
    (
        "This sample guide compares three imaginary dragon species using fold patterns, "
        "wing shapes, and spot counts."
    ),
    "**Why you care:** The comparison illustrates how to identify each fictional species.",
    "Source: [Example field guide](https://example.com/paper-dragons)",
    "## Worth acting on today",
    (
        "- Check the model cart route before opening the drawbridge.\n"
        "- Put a folded lantern in the sample equipment case.\n"
        "- Measure the thimble gauge against a matchbox."
    ),
]


def _fixture_html() -> str:
    return ed.md_to_html(FIXTURE_BLOCKS, title="Daily Brief — 2026-07-26")


class RenderTests(unittest.TestCase):
    def test_editorial_fixture_renders_headlines_links_and_callouts(self):
        rendered = _fixture_html()
        for headline in (
            "Moonmoth releases a foldable lantern for cardboard observatories",
            "The Clockwork Library opens a return desk staffed by paper cranes",
            "Acorn Fair adds a category for miniature rain gauges",
            "The Jelly Castle still needs a ramp for its toy drawbridge",
        ):
            self.assertIn(headline, rendered)
        self.assertIn('<a href="https://example.com/foldable-lantern" style="', rendered)
        self.assertIn("Why you care:", rendered)
        self.assertIn("Worth acting on today", rendered)
        self.assertIn("Check the model cart route", rendered)

    def test_product_email_uses_inline_css_masthead_and_600px_column(self):
        rendered = _fixture_html()
        self.assertNotIn("<style", rendered.lower())
        self.assertIn('style="width:100%;max-width:600px;', rendered)
        self.assertIn("Wireline intelligence", rendered)
        self.assertIn(">Daily Brief</h1>", rendered)
        self.assertIn("July 26, 2026", rendered)
        self.assertIn("Prepared by Wireline", rendered)

    def test_renders_generic_heading_bullet_bold_link(self):
        rendered = ed.md_to_html([
            "## Findings",
            "### A stable LP method",
            "- point **one**",
            "- [docs](https://x/y)",
        ])
        self.assertIn(">Findings</h2>", rendered)
        self.assertIn(">A stable LP method</h3>", rendered)
        self.assertNotIn("### A stable LP method", rendered)
        self.assertIn("point <strong>one</strong>", rendered)
        self.assertIn('<a href="https://x/y" style="', rendered)

    def test_story_body_subheading_renders_as_h3(self):
        rendered = ed.md_to_html([
            "## Findings",
            "1. **First story**",
            "### Concrete test",
            "Measure the observable outcome.",
        ])
        self.assertIn(">Concrete test</h3>", rendered)

    def test_paragraph_and_escaping(self):
        rendered = ed.md_to_html(["A <script> & stuff"])
        self.assertIn("A &lt;script&gt; &amp; stuff</p>", rendered)
        self.assertNotIn("<script>", rendered)

    def test_wraps_document(self):
        rendered = ed.md_to_html(["hi"])
        self.assertTrue(rendered.startswith("<!doctype html>"))
        self.assertIn("</body></html>", rendered)

    def test_hidden_preheader_is_first_story_headline(self):
        rendered = _fixture_html()
        preheader_div = rendered.split("</div>", 1)[0]
        self.assertIn("display:none", preheader_div)
        self.assertIn(
            "Moonmoth releases a foldable lantern for cardboard observatories", preheader_div
        )
        # the preheader must precede all visible content so clients pick it for the preview line
        self.assertLess(rendered.index("display:none"), rendered.index("<table"))

    def test_preheader_falls_back_to_title_when_no_stories(self):
        rendered = ed.md_to_html(["just a line"], title="Daily Brief — 2026-07-26")
        preheader_div = rendered.split("</div>", 1)[0]
        self.assertIn("Daily Brief", preheader_div)

    def test_section_headings_render_as_styled_blocks_with_accent_bar(self):
        rendered = _fixture_html()
        self.assertIn(">New in the past 24 hours</h2>", rendered)
        self.assertIn(">Still relevant</h2>", rendered)
        # every ## heading is anchored by a short accent bar directly beneath it
        self.assertIn(f"height:3px;margin:10px 0 0;background:{ed._ACCENT}", rendered)

    def test_saved_by_you_section_gets_distinct_band(self):
        rendered = _fixture_html()
        self.assertIn(">Saved by you</h2>", rendered)
        # the band background is exclusive to the saved section's table cell
        self.assertEqual(rendered.count(f"background:{ed._SAVED_BG}"), 1)
        self.assertIn(f"height:3px;margin:10px 0 0;background:{ed._SAVED_ACCENT}", rendered)

    def test_links_escaped_and_styled(self):
        rendered = ed.md_to_html(["See [A & B](https://x.test/?a=1&b=2) now"])
        self.assertIn('<a href="https://x.test/?a=1&amp;b=2" style="', rendered)
        self.assertIn("A &amp; B</a>", rendered)

    def test_mobile_base_typography_and_dark_mode_meta(self):
        rendered = _fixture_html()
        self.assertIn("font-size:16px", rendered)
        self.assertIn("line-height:1.6", rendered)
        self.assertIn('<meta name="color-scheme" content="light dark">', rendered)
        self.assertIn('<meta name="viewport" content="width=device-width,initial-scale=1">',
                      rendered)

    def test_writes_realistic_preview_for_visual_review(self):
        preview = Path("/tmp/newsletter_preview.html")
        preview.write_text(_fixture_html(), encoding="utf-8")
        self.assertTrue(preview.exists())
        saved = preview.read_text(encoding="utf-8")
        self.assertIn("Moonmoth releases a foldable lantern", saved)
        self.assertIn("Saved by you", saved)
        self.assertIn("Worth acting on today", saved)


class FakeSMTP:
    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.started = self.logged = self.quit_called = False
        self.sent = None

    def starttls(self):
        self.started = True

    def login(self, user, password):
        self.logged = (user, password)

    def sendmail(self, from_addr, to_addrs, msg):
        self.sent = (from_addr, to_addrs, msg)

    def quit(self):
        self.quit_called = True


CFG = EmailConfig(provider="smtp", smtp_host="smtp.test", smtp_port=587, smtp_user="me@gmail.com",
                  smtp_password="app-pw", from_addr="me@gmail.com", to_addr="me@gmail.com",
                  sender_name="Intel Digest")


class SendTests(unittest.TestCase):
    def test_send_email_uses_starttls_login_sendmail(self):
        holder = {}

        def _factory(host, port, timeout=None):
            holder["smtp"] = FakeSMTP(host, port, timeout)
            return holder["smtp"]

        ok = ed.send_email("Subj", "<b>hi</b>", "hi", config=CFG, _smtp=_factory)
        self.assertTrue(ok)
        s = holder["smtp"]
        self.assertTrue(s.started)
        self.assertEqual(s.logged, ("me@gmail.com", "app-pw"))
        self.assertTrue(s.quit_called)
        from_addr, to_addrs, raw = s.sent
        self.assertEqual((from_addr, to_addrs), ("me@gmail.com", ["me@gmail.com"]))
        self.assertIn("Subject: Subj", raw)
        self.assertIn("text/plain", raw)         # multipart alternative carries both parts
        self.assertIn("text/html", raw)

    def test_send_newsletter_email_keeps_plain_text_and_styled_html_parts(self):
        import email as _email
        holder = {}
        ed.send_newsletter_email(
            FIXTURE_BLOCKS,
            subject="Daily Brief — 2026-07-26",
            config=CFG,
            _smtp=lambda *a, **k: holder.setdefault("s", FakeSMTP(*a, **k)),
        )
        msg = _email.message_from_string(holder["s"].sent[2])
        bodies = {
            part.get_content_type(): part.get_payload(decode=True).decode("utf-8")
            for part in msg.walk()
            if part.get_content_type().startswith("text/")
        }
        self.assertEqual(bodies["text/plain"], "\n\n".join(FIXTURE_BLOCKS))
        self.assertIn("max-width:600px", bodies["text/html"])
        self.assertIn("Moonmoth releases a foldable lantern", bodies["text/html"])

    def test_empty_blocks_noop(self):
        self.assertFalse(ed.send_newsletter_email([], subject="x", config=CFG, _smtp=FakeSMTP))

    def test_smtp_setup_failure_is_not_sent_but_a_dropped_data_reply_is_unknown(self):
        class AuthFails(FakeSMTP):
            def login(self, user, password):
                raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

        class Dropped(FakeSMTP):
            def sendmail(self, from_addr, to_addrs, msg):
                raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")

        with self.assertRaises(ed.EmailNotSent):
            ed.send_email("s", "<b>h</b>", "h", config=CFG, _smtp=AuthFails)
        with self.assertRaises(smtplib.SMTPServerDisconnected):
            ed.send_email("s", "<b>h</b>", "h", config=CFG, _smtp=Dropped)


RESEND_CFG = EmailConfig(provider="resend", api_key="re_123", to_addr="me@x.com",
                         from_addr="onboarding@resend.dev", sender_name="Intel Digest")


class ResendSendTests(unittest.TestCase):
    def test_posts_to_resend_api(self):
        import io
        calls = {}

        def _urlopen(req, timeout=None):
            calls["url"] = req.full_url
            calls["auth"] = req.get_header("Authorization")
            calls["ua"] = req.get_header("User-agent")
            calls["body"] = json.loads(req.data.decode())
            cm = mock.MagicMock()
            cm.__enter__.return_value = io.BytesIO(b'{"id":"abc"}')
            cm.__exit__.return_value = False
            return cm

        ok = ed.send_email("Subj", "<b>hi</b>", "hi", config=RESEND_CFG, _urlopen=_urlopen)
        self.assertTrue(ok)
        self.assertEqual(calls["url"], "https://api.resend.com/emails")
        self.assertEqual(calls["auth"], "Bearer re_123")
        self.assertTrue(calls["ua"] and "urllib" not in calls["ua"].lower())  # CF blocks default UA
        self.assertEqual(calls["body"]["to"], ["me@x.com"])
        self.assertEqual(calls["body"]["subject"], "Subj")
        self.assertIn("hi", calls["body"]["text"])

    def test_dispatches_by_provider(self):
        # resend config must NOT touch smtp; smtp config must NOT touch urlopen
        boom_smtp = lambda *a, **k: (_ for _ in ()).throw(AssertionError("used smtp"))
        ed.send_email("s", "<b>h</b>", "h", config=RESEND_CFG,
                      _smtp=boom_smtp, _urlopen=lambda req, timeout=None: _resend_ok())

    def test_client_error_is_not_sent_but_server_error_is_unknown(self):
        def status(code):
            def _urlopen(req, timeout=None):
                raise urllib.error.HTTPError(req.full_url, code, "error", {}, None)
            return _urlopen

        with self.assertRaises(ed.EmailNotSent):
            ed.send_email("s", "<b>h</b>", "h", config=RESEND_CFG, _urlopen=status(422))
        with self.assertRaises(urllib.error.HTTPError):
            ed.send_email("s", "<b>h</b>", "h", config=RESEND_CFG, _urlopen=status(503))


def _resend_ok():
    import io
    cm = mock.MagicMock()
    cm.__enter__.return_value = io.BytesIO(b'{"id":"x"}')
    cm.__exit__.return_value = False
    return cm


class ConfigTests(unittest.TestCase):
    def test_none_when_disabled(self):
        with mock.patch.dict(os.environ, {"EMAIL_ENABLED": "0"}, clear=True):
            self.assertIsNone(EmailConfig.from_env())

    def test_resend_is_default_provider(self):
        env = {"EMAIL_ENABLED": "1", "RESEND_API_KEY": "re_k", "EMAIL_TO": "me@x.com"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = EmailConfig.from_env()
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.provider, "resend")
        self.assertEqual(cfg.api_key, "re_k")
        self.assertEqual(cfg.from_addr, "onboarding@resend.dev")   # default sender, no domain needed

    def test_resend_none_without_key(self):
        with mock.patch.dict(os.environ, {"EMAIL_ENABLED": "1", "EMAIL_TO": "me@x.com"}, clear=True):
            self.assertIsNone(EmailConfig.from_env())   # provider=resend but no RESEND_API_KEY

    def test_smtp_when_selected(self):
        env = {"EMAIL_ENABLED": "1", "EMAIL_PROVIDER": "smtp", "SMTP_USER": "u@gmail.com",
               "SMTP_PASSWORD": "pw", "EMAIL_TO": "u@gmail.com"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = EmailConfig.from_env()
        self.assertEqual(cfg.provider, "smtp")
        self.assertEqual(cfg.smtp_host, "smtp.gmail.com")   # default
        self.assertEqual(cfg.from_addr, "u@gmail.com")      # falls back to SMTP_USER

    def test_smtp_none_when_creds_missing(self):
        with mock.patch.dict(os.environ,
                             {"EMAIL_ENABLED": "1", "EMAIL_PROVIDER": "smtp", "EMAIL_TO": "x@y.com"},
                             clear=True):
            self.assertIsNone(EmailConfig.from_env())   # no SMTP_USER/PASSWORD


if __name__ == "__main__":
    unittest.main()
