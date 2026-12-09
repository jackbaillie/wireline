"""Unit tests for intel.sessions.redact — basic-hygiene secret redaction."""

from __future__ import annotations

import unittest

from intel.sessions.redact import redact


class RedactCategoryTests(unittest.TestCase):
    def test_openrouter_api_key_redacted(self) -> None:
        token = "sk-or-v1-" + "a1b2c3d4" * 5  # 40 chars, well over the 32-char floor
        out = redact(f"curl -H 'Authorization: Bearer {token}' https://openrouter.ai/api/v1")
        # bearer swallows the whole header (it runs after api_key but its \S+ still matches
        # the leftover [REDACTED:api_key] token) — assert no raw key material survives either way.
        self.assertNotIn(token, out)
        self.assertIn("[REDACTED:", out)

    def test_openrouter_api_key_redacted_bare(self) -> None:
        token = "sk-or-v1-" + "a1b2c3d4" * 5
        out = redact(f"leaked key: {token} in the logs")
        self.assertEqual(out, "leaked key: [REDACTED:api_key] in the logs")

    def test_anthropic_api_key_redacted(self) -> None:
        token = "sk-ant-" + "Xy9" * 10
        out = redact(f"export ANTHROPIC_KEY_INLINE={token} # do not commit")
        self.assertNotIn(token, out)
        self.assertIn("[REDACTED:", out)

    def test_generic_openai_style_key_redacted(self) -> None:
        token = "sk-" + "b" * 25
        out = redact(f"the api key is {token} for this account")
        self.assertEqual(out, "the api key is [REDACTED:api_key] for this account")

    def test_resend_key_redacted(self) -> None:
        token = "re_" + "c" * 25
        out = redact(f"mail client configured with {token} today")
        self.assertEqual(out, "mail client configured with [REDACTED:api_key] today")

    def test_bearer_header_redacted(self) -> None:
        out = redact("Authorization: " + "Bearer " + "abcdef0123456789.notajwt")
        self.assertEqual(out, "Authorization: [REDACTED:bearer]")

    def test_jwt_redacted(self) -> None:
        # synthetic three-segment token assembled at runtime; only its shape matters
        jwt = ".".join(("eyJ" + "a" * 20, "eyJ" + "b" * 20, "c" * 24))
        out = redact(f"session token = {jwt} (expires soon)")
        self.assertEqual(out, "session token = [REDACTED:jwt] (expires soon)")

    def test_private_key_pem_block_redacted(self) -> None:
        label = "RSA " + "PRIVATE" + " KEY"
        pem = (
            f"-----BEGIN {label}-----\n"
            "fakekeymaterial\n"
            "moretotallyfakedatahere\n"
            f"-----END {label}-----"
        )
        out = redact(f"backup of the deploy key:\n{pem}\ndone")
        self.assertNotIn("fakekeymaterial", out)
        self.assertNotIn(f"BEGIN {label}", out)
        self.assertEqual(out, "backup of the deploy key:\n[REDACTED:private_key]\ndone")

    def test_discord_webhook_url_redacted(self) -> None:
        hook = "https://discord.com/api/webhooks/" + "1" * 18 + "/" + "x" * 36
        out = redact(f"post results to {hook} please")
        self.assertEqual(
            out,
            "post results to [REDACTED:webhook] please",
        )

    def test_discordapp_webhook_url_variant_redacted(self) -> None:
        out = redact("hook: https://discordapp.com/api/webhooks/1/abc")
        self.assertEqual(out, "hook: [REDACTED:webhook]")

    def test_telegram_bot_token_redacted_bare_and_in_api_url(self) -> None:
        token = "123456789:" + "x" * 35
        for text in (f"token {token}", f"https://api.telegram.org/bot{token}/sendMessage"):
            with self.subTest(text=text):
                result = redact(text)
                self.assertNotIn(token, result)
                self.assertEqual(redact(result), result)

    def test_env_snippet_keeps_names_hides_values(self) -> None:
        fake_key = "sk-or-v1-" + "notarealkeyvalue" + "XYZ123456"
        env = (
            f"OPENROUTER_API_KEY={fake_key}\n"
            "DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/1/abc\n"
            "DATABASE_PASSWORD=hunter2\n"
            "APP_ENV=production\n"
        )
        out = redact(env)
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith("OPENROUTER_API_KEY="))
        self.assertTrue(lines[1].startswith("DISCORD_WEBHOOK_URL="))
        self.assertTrue(lines[2].startswith("DATABASE_PASSWORD="))
        self.assertNotIn("hunter2", out)
        self.assertNotIn("notarealkeyvalueXYZ123456", out)
        self.assertNotIn("discord.com/api/webhooks", out)
        # a plain non-secret-shaped var is left completely untouched
        self.assertIn("APP_ENV=production", out)

    def test_export_form_and_midline_env_secret_redacted(self) -> None:
        # the bare `export KEY=...` shell form and a KEY=VALUE quoted mid-prose must both be
        # caught, not only a KEY=VALUE anchored at the start of a line
        out = redact("run 'export API_KEY=abcdef1234' first")
        self.assertNotIn("abcdef1234", out)
        self.assertIn("API_KEY=[REDACTED:env_secret]", out)
        out = redact("set MY_TOKEN=deadbeef99 in the shell")
        self.assertNotIn("deadbeef99", out)
        self.assertIn("MY_TOKEN=[REDACTED:env_secret]", out)


class RedactFalsePositiveTests(unittest.TestCase):
    def test_git_sha_not_redacted(self) -> None:
        sha = "abcdef0123456789abcdef0123456789abcdef01"
        self.assertEqual(len(sha), 40)
        text = f"fixed in commit {sha} on main"
        self.assertEqual(redact(text), text)

    def test_uuid_not_redacted(self) -> None:
        text = "trace id 123e4567-e89b-12d3-a456-426614174000 for this request"
        self.assertEqual(redact(text), text)

    def test_benign_prose_unchanged(self) -> None:
        text = (
            "We reviewed the scorer calibration today and agreed the digest cadence is fine. "
            "No secrets were mentioned in this excerpt at all."
        )
        self.assertEqual(redact(text), text)


class RedactIdempotencyTests(unittest.TestCase):
    def test_idempotent_on_mixed_content(self) -> None:
        token = "sk-or-v1-" + "d4e5f6" * 6
        env = "API_TOKEN=" + "abc123fakevalue" + "\n"
        label = "PRIVATE" + " KEY"
        pem = f"-----BEGIN {label}-----\nfakefakefake\n-----END {label}-----"
        text = (
            f"{env}"
            f"Authorization: Bearer {token}\n"
            f"key leaked: {token}\n"
            f"{pem}\n"
            "webhook: https://discord.com/api/webhooks/9/zz\n"
            "sha abcdef0123456789abcdef0123456789abcdef01 stays put"
        )
        once = redact(text)
        twice = redact(once)
        self.assertEqual(once, twice)

    def test_idempotent_on_already_clean_text(self) -> None:
        text = "nothing sensitive here, just a normal sentence."
        self.assertEqual(redact(text), redact(redact(text)))


if __name__ == "__main__":
    unittest.main()
