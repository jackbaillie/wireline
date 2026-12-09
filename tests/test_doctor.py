"""`wireline.py doctor` / intel.doctor: no-spend readiness checks with clear next steps."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import doctor

REPO = Path(__file__).resolve().parents[1]
SECRET = "sk-doctor-secret-456"


def by_name(checks: list[doctor.Check]) -> dict[str, doctor.Check]:
    return {check.name: check for check in checks}


class DoctorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = self.tmp / "wireline"
        self.configs = self.root / "configs"
        self.configs.mkdir(parents=True)
        for name in ("sources.example.json", "collections.json"):
            shutil.copy(REPO / "configs" / name, self.configs / name)
        (self.configs / "profile.md").write_text("# Interest Profile\n\n## Context for the scorer\nMe.\n")
        (self.configs / "about-me.md").write_text("# About me\nEngineer.\n")
        env = patch_env = mock.patch.dict(os.environ, {"PATH": "/usr/bin", "HOME": str(self.tmp)}, clear=True)
        patch_env.start()
        self.addCleanup(env.stop)

    def write_env(self, text: str) -> None:
        path = self.root / ".env"
        path.write_text(text)
        path.chmod(0o600)

    def diagnose(self, **kwargs) -> dict[str, doctor.Check]:
        kwargs.setdefault("which", lambda name: f"/usr/bin/{name}")
        return by_name(doctor.diagnose(self.root, **kwargs))

    def test_ready_api_setup(self) -> None:
        self.write_env(f"LLM_BACKEND=api\nLLM_PROVIDER=openrouter\nLLM_MODEL=vendor/m-1\n"
                       f"LLM_API_KEY={SECRET}\nBRIEFS_ENABLED=1\n")
        checks = self.diagnose()
        self.assertEqual({c.status for c in checks.values()}, {doctor.OK}, doctor.render(list(checks.values())))
        self.assertIn("starter example", checks["sources"].detail)
        feeds = json.loads((self.configs / "sources.example.json").read_text())["rss"]["feeds"]
        self.assertIn(f"rss ({len(feeds)})", checks["sources"].detail)
        self.assertIn("key present", checks["model (analysis)"].detail)
        self.assertNotIn(SECRET, doctor.render(list(checks.values())))

    def test_cli_subscription_and_missing_binary(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=claude\nBRIEFS_ENABLED=1\n")
        checks = self.diagnose()
        self.assertIn("subscription login", checks["model (analysis)"].detail)
        checks = self.diagnose(which=lambda name: None)
        self.assertEqual(checks["model (analysis)"].status, doctor.FAIL)
        self.assertIn("not found on PATH", checks["model (analysis)"].detail)

    def test_codex_is_configured_with_one_warning(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=codex\nLLM_MODEL=gpt-x\n")
        checks = self.diagnose()
        self.assertEqual(checks["model (analysis)"].status, doctor.OK)
        self.assertEqual(checks["codex"].status, doctor.WARN)
        self.assertIn("read any file this user can read", checks["codex"].detail)
        self.assertIn("LLM_CLI_ISOLATION_COMMAND", checks["codex"].fix)

    def test_missing_env_and_files_give_next_steps(self) -> None:
        (self.configs / "profile.md").unlink()
        (self.configs / "about-me.md").unlink()
        checks = self.diagnose()
        self.assertEqual(checks[".env"].status, doctor.OK)  # only keys and tokens live there
        self.assertIn("wireline.py setup", checks["settings"].detail)
        self.assertEqual(checks["profile.md"].status, doctor.WARN)
        self.assertEqual(checks["about-me.md"].status, doctor.FAIL)
        self.assertIn("wireline.py setup", checks["about-me.md"].fix)
        self.assertEqual(checks["model (analysis)"].status, doctor.FAIL)
        self.assertIn("LLM_MODEL", checks["model (analysis)"].detail)
        self.assertEqual(checks["briefs"].status, doctor.OK)  # full reads and model selection default on
        self.assertIn("model selection", checks["briefs"].detail)

    def test_env_readable_by_others_warns(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=omp\n")
        (self.root / ".env").chmod(0o644)
        self.assertEqual(self.diagnose()[".env"].status, doctor.WARN)

    def test_settings_file_then_dotenv_with_process_env_winning(self) -> None:
        self.write_env("LLM_BACKEND=api\nLLM_MODEL=from-dotenv\nOPENROUTER_API_KEY=" + SECRET + "\n")
        (self.configs / "settings.env").write_text("LLM_MODEL=vendor/from-settings\nSCORING_MODEL=s-1\n")
        with mock.patch.dict(os.environ, {"SCORING_MODEL": "vendor/explicit"}):
            checks = self.diagnose()
            self.assertEqual((os.environ["LLM_MODEL"], os.environ["SCORING_MODEL"]),
                             ("vendor/from-settings", "vendor/explicit"))
        self.assertIn("present", checks["settings"].detail)
        self.assertEqual(checks["secrets"].status, doctor.OK)
        self.assertIn("OPENROUTER_API_KEY (or LLM_API_KEY) set", checks["secrets"].detail)
        self.assertNotIn(SECRET, doctor.render(list(checks.values())))

    def test_missing_secrets_are_named_not_shown(self) -> None:
        (self.configs / "settings.env").write_text(
            "LLM_BACKEND=cli\nLLM_CLI=omp\nTELEGRAM_ENABLED=1\nTELEGRAM_CHAT_ID_PUSH=-1\n"
            "EMAIL_ENABLED=1\nEMAIL_TO=a@example.org\nEMAIL_PROVIDER=smtp\n")
        self.write_env(f"SMTP_PASSWORD={SECRET}\n")
        check = self.diagnose()["secrets"]
        self.assertEqual(check.status, doctor.FAIL)
        self.assertEqual(check.detail, "TELEGRAM_BOT_TOKEN missing; SMTP_PASSWORD set")
        self.assertIn("TELEGRAM_BOT_TOKEN=...", check.fix)

    def test_youtube_without_ytdlp_and_grok_results_repo(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=omp\n")
        (self.configs / "sources.json").write_text(
            '{"youtube": {"enabled": true, "channels": [{"channel": "@example"}]}}')
        checks = self.diagnose(which=lambda name: None if name == "yt-dlp" else f"/usr/bin/{name}")
        self.assertEqual(checks["youtube"].status, doctor.WARN)
        self.assertIn("docs/youtube.md", checks["youtube"].fix)
        self.assertNotIn("youtube", self.diagnose())
        self.assertNotIn("grok results", self.diagnose())
        repo = self.tmp / "results"
        repo.mkdir()
        with mock.patch.dict(os.environ, {"GROK_RESULTS_REPO": str(repo)}):
            self.assertEqual(self.diagnose()["grok results"].status, doctor.FAIL)
            (repo / ".git").mkdir()
            self.assertEqual(self.diagnose()["grok results"].status, doctor.OK)

    def test_invalid_sources_and_projects_fail(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=omp\n")
        (self.configs / "sources.json").write_text('{"rss": {"feeds": [{"name": "no url"}]}}')
        (self.configs / "projects.json").write_text("{not json")
        checks = self.diagnose()
        self.assertEqual(checks["sources"].status, doctor.FAIL)
        self.assertEqual(checks["projects"].status, doctor.FAIL)

    def test_projects_discovered_under_projects_dir(self) -> None:
        code = self.tmp / "code"
        (code / "orchard" / ".git").mkdir(parents=True)
        self.write_env(f"LLM_BACKEND=cli\nLLM_CLI=omp\nPROJECTS_DIR={code}\n")
        (self.configs / "projects.json").write_text('{"orchard": "Garden app.", "ghost": "Missing."}')
        (self.configs / "project-hosts.json").write_text(
            '{"hosts": {}, "canonical_hosts": {}, "excluded_repos": [], "directories": {}}')
        checks = self.diagnose()
        self.assertEqual(checks["projects"].status, doctor.WARN)
        self.assertIn("ghost not found", checks["projects"].detail)

    def test_telegram_enabled_without_token_fails(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=omp\nTELEGRAM_ENABLED=1\n")
        self.assertEqual(self.diagnose()["telegram"].status, doctor.FAIL)

    def test_delivery_line_names_where_alerts_go(self) -> None:
        base = "LLM_BACKEND=cli\nLLM_CLI=omp\n"
        for extra, alerts in (
            ("", "alerts to nowhere"),
            ("DIGEST_WEBHOOK_URL=https://discord.invalid/hook\n", "alerts to discord"),
            ("DIGEST_WEBHOOK_URL=https://discord.invalid/hook\nTELEGRAM_ENABLED=1\n"
             "TELEGRAM_BOT_TOKEN=t\nTELEGRAM_CHAT_ID_PUSH=-1\n", "alerts to telegram"),
        ):
            with self.subTest(alerts=alerts):
                self.write_env(base + extra)
                self.assertTrue(self.diagnose()["delivery"].detail.endswith(alerts))

    def test_state_dir_not_writable(self) -> None:
        locked = self.tmp / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        self.addCleanup(locked.chmod, 0o700)
        self.write_env(f"LLM_BACKEND=cli\nLLM_CLI=omp\nINTEL_STATE_DIR={locked / 'state'}\n")
        if os.access(locked, os.W_OK):
            self.skipTest("running as a user who can write anywhere")
        self.assertEqual(self.diagnose()["state dir"].status, doctor.FAIL)

    def test_ping_only_when_asked(self) -> None:
        self.write_env("LLM_BACKEND=cli\nLLM_CLI=omp\n")
        calls = []

        def fake(prompt, *, purpose, timeout):
            calls.append(purpose)
            return True, "OK", ""

        self.assertNotIn("ping", self.diagnose(complete=fake))
        self.assertEqual(calls, [])
        self.assertEqual(self.diagnose(do_ping=True, complete=fake)["ping"].status, doctor.OK)
        self.assertEqual(calls, ["doctor"])
        failed = self.diagnose(do_ping=True, complete=lambda *a, **k: (False, "", "401 unauthorized"))
        self.assertEqual(failed["ping"].status, doctor.FAIL)

    def test_ping_skipped_when_model_unconfigured(self) -> None:
        self.write_env("LLM_BACKEND=api\n")
        checks = self.diagnose(do_ping=True, complete=lambda *a, **k: self.fail("model called"))
        self.assertEqual(checks["ping"].status, doctor.FAIL)
        self.assertIn("skipped", checks["ping"].detail)


if __name__ == "__main__":
    unittest.main()
