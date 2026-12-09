"""Behavioral tests for the repository's mechanized lesson guards."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import lesson_guards


class LessonGuardTests(unittest.TestCase):
    """Exercise every guard against isolated, intentionally tiny repositories."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def write(self, relative: str, content: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_no_latest_model_ids_accepts_pinned_ids(self) -> None:
        self.write("src/models.py", 'MODEL = "vendor/model-v2"\n')
        self.write("configs/models.json", '{"models": ["vendor/model-v2"]}\n')
        self.write(".env.example", "MODEL=vendor/model-v2\n")

        self.assertEqual(lesson_guards.check_no_latest_model_ids(self.root), [])

    def test_no_latest_model_ids_catches_latest_id(self) -> None:
        self.write("src/models.py", 'MODEL = "vendor/model-latest"\n')

        violations = lesson_guards.check_no_latest_model_ids(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn("src/models.py:1", violations[0])

    def test_single_dotenv_parser_accepts_documented_homes(self) -> None:
        self.write("src/intel/envfile.py", "def load_dotenv_file(path):\n    pass\n")
        self.write("ui/src/centre/config.py", "def _load_dotenv(path):\n    pass\n")

        self.assertEqual(lesson_guards.check_single_dotenv_parser(self.root), [])

    def test_single_dotenv_parser_catches_third_home(self) -> None:
        self.write("scripts/job.py", "def load_dotenv_file(path):\n    pass\n")

        violations = lesson_guards.check_single_dotenv_parser(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn("scripts/job.py:1", violations[0])
        self.assertIn("src/intel/envfile.py", violations[0])
        self.assertIn("ui/src/centre/config.py", violations[0])

    def test_dotenv_before_argparse_accepts_correct_order(self) -> None:
        self.write(
            "scripts/job.py",
            "import argparse\nload_dotenv_file(path)\nparser = argparse.ArgumentParser()\n",
        )

        self.assertEqual(lesson_guards.check_dotenv_before_argparse(self.root), [])

    def test_dotenv_before_argparse_catches_wrong_order(self) -> None:
        self.write(
            "scripts/job.py",
            "import argparse\nparser = argparse.ArgumentParser()\n_load_dotenv(path)\n",
        )

        violations = lesson_guards.check_dotenv_before_argparse(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn("scripts/job.py:2", violations[0])

    def test_urllib_requests_accepts_headers_or_nearby_add_header(self) -> None:
        self.write(
            "src/intel/client.py",
            "import urllib.request\n"
            "def fetch(url):\n"
            "    first = urllib.request.Request(url, headers={'User-Agent': 'agent'})\n"
            "    second = urllib.request.Request(url)\n"
            "    second.add_header('User-Agent', 'agent')\n"
            "    return first, second\n",
        )

        self.assertEqual(lesson_guards.check_urllib_requests_set_user_agent(self.root), [])

    def test_urllib_requests_catches_headerless_request(self) -> None:
        self.write(
            "src/intel/client.py",
            "import urllib.request\ndef fetch(url):\n    return urllib.request.Request(url)\n",
        )

        violations = lesson_guards.check_urllib_requests_set_user_agent(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn("src/intel/client.py:3", violations[0])

    def test_env_example_accepts_data_hash_and_quoted_hash(self) -> None:
        self.write(
            ".env.example",
            "COLOR=#ff0000\nLABEL='words # kept as data'\n# NOTE=value # comment\n",
        )

        self.assertEqual(lesson_guards.check_env_example_has_no_inline_comments(self.root), [])

    def test_env_example_catches_inline_comment(self) -> None:
        self.write(".env.example", "LLM_MODEL=vendor/model-1  # do not ship\n")

        violations = lesson_guards.check_env_example_has_no_inline_comments(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn(".env.example:1", violations[0])

    def test_house_voice_guard_catches_a_prompt_that_drops_the_voice_block(self) -> None:
        self.write("src/intel/newsletter.py", "PROMPT = 'write a brief'\n")
        self.write("src/intel/brief_engine.py", "from .voice import HOUSE_VOICE\nPROMPT = HOUSE_VOICE\n")

        violations = lesson_guards.check_operator_prompts_use_house_voice(self.root)

        self.assertEqual(len(violations), 1)
        self.assertIn("src/intel/newsletter.py:1", violations[0])

    def test_live_repository_passes_every_guard(self) -> None:
        violations: dict[str, list[str]] = {}
        for name, check, _ in lesson_guards.CHECKS:
            found = check(lesson_guards.STACK_ROOT)
            if found:
                violations[name] = found

        self.assertEqual(violations, {})


if __name__ == "__main__":
    unittest.main()
