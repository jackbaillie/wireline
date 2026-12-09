"""Tests for the one settings loader (`intel.envfile`).

These pin the contract that a `.env` COMMENT can never leak into a value. A loader that took the
right-hand side verbatim would turn `LLM_MODEL=vendor/model-1  # cheaper` into a model name that
does not exist, and every model call would fail inside a run the scheduler still reports as fine.

    PYTHONPATH=src python3 -m unittest discover -s tests
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel.envfile import SETTINGS_FILE, load_settings, parse_env_value, read_env_file, resolve


class ParseEnvValue(unittest.TestCase):
    def test_inline_comment_is_cut(self):
        self.assertEqual(parse_env_value("vendor/model-1  # cheaper than the default"), "vendor/model-1")

    def test_tab_separated_comment_is_cut(self):
        self.assertEqual(parse_env_value("vendor/model-1\t# why"), "vendor/model-1")

    def test_hash_glued_to_value_is_data(self):
        # A colour or a URL fragment is a value, not a comment: no whitespace, no cut.
        self.assertEqual(parse_env_value("#ff0000"), "#ff0000")
        self.assertEqual(parse_env_value("https://example.test/page#frag"), "https://example.test/page#frag")

    def test_quoted_value_keeps_interior_hash(self):
        self.assertEqual(parse_env_value('"a # b"'), "a # b")
        self.assertEqual(parse_env_value("'a # b'"), "a # b")

    def test_quotes_stripped_only_as_a_matching_pair(self):
        self.assertEqual(parse_env_value('"quoted"'), "quoted")
        self.assertEqual(parse_env_value('"unbalanced'), '"unbalanced')

    def test_surrounding_whitespace_stripped(self):
        self.assertEqual(parse_env_value("   spaced   "), "spaced")

    def test_empty_value(self):
        self.assertEqual(parse_env_value(""), "")
        self.assertEqual(parse_env_value("   # only a comment"), "")


class ReadEnvFile(unittest.TestCase):
    def _write(self, body: str) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        p = d / ".env"
        p.write_text(body)
        return p

    def test_trailing_comment_never_reaches_the_value(self):
        p = self._write("LLM_MODEL=vendor/model-1  # switched to the cheaper model\n")
        self.assertEqual(read_env_file(p), {"LLM_MODEL": "vendor/model-1"})

    def test_whole_line_comments_and_blanks_and_non_kv_skipped(self):
        self.assertEqual(read_env_file(self._write("# heading\n\nnot a pair\nA=1\n")), {"A": "1"})

    def test_last_line_wins_equals_kept_and_keys_stripped(self):
        p = self._write("A=from_file\nA=later\nTOKEN=abc=def==\n  SPACED_KEY  =  v\n")
        self.assertEqual(read_env_file(p), {"A": "later", "TOKEN": "abc=def==", "SPACED_KEY": "v"})

    def test_missing_file_is_empty(self):
        self.assertEqual(read_env_file(Path(tempfile.mkdtemp()) / "absent.env"), {})

    def test_commented_knobs_in_a_typical_file_all_parse_clean(self):
        """No knob may carry a whitespace-preceded '#' into its value after parsing."""
        values = read_env_file(self._write(
            "# Model backend\n"
            "LLM_BACKEND=api  # or cli\n"
            "LLM_MODEL=vendor/model-1\t# pinned\n"
            "SCORER_CONCURRENCY=  # empty means the default\n"
            "DIGEST_COLOR=#336699\n"
            "LABEL='kept # as data'\n"
        ))
        self.assertEqual(values["LLM_BACKEND"], "api")
        self.assertEqual(values["SCORER_CONCURRENCY"], "")
        self.assertEqual(values["DIGEST_COLOR"], "#336699")
        self.assertEqual(values["LABEL"], "kept # as data")
        for key, val in values.items():
            if key not in {"DIGEST_COLOR", "LABEL"}:
                self.assertNotIn("#", val, f"{key} still carries a '#' after parsing")


class LoadSettings(unittest.TestCase):
    """Precedence: process environment, then configs/settings.env, then .env."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "configs").mkdir()
        (self.root / ".env").write_text("SHARED=dotenv\nONLY_DOTENV=key\nEXPLICIT=dotenv\n")
        (self.root / SETTINGS_FILE).write_text("SHARED=settings\nONLY_SETTINGS=1\nEXPLICIT=settings\n")

    def test_process_env_then_settings_then_dotenv(self):
        with mock.patch.dict(os.environ, {"EXPLICIT": "process"}, clear=True):
            load_settings(self.root)
            self.assertEqual(dict(os.environ), {"SHARED": "settings", "ONLY_DOTENV": "key",
                                                "ONLY_SETTINGS": "1", "EXPLICIT": "process"})

    def test_an_explicit_empty_value_still_wins(self):
        with mock.patch.dict(os.environ, {"SHARED": ""}, clear=True):
            load_settings(self.root)
            self.assertEqual(os.environ["SHARED"], "")

    def test_resolve_matches_load_without_touching_the_environment(self):
        with mock.patch.dict(os.environ, {"EXPLICIT": "process"}, clear=True):
            resolved = resolve(self.root)
            self.assertEqual(dict(os.environ), {"EXPLICIT": "process"})
            load_settings(self.root)
            self.assertEqual(resolved, dict(os.environ))

    def test_missing_files_are_a_noop(self):
        empty = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty)
        with mock.patch.dict(os.environ, {"KEEP": "me"}, clear=True):
            load_settings(empty)
            self.assertEqual(dict(os.environ), {"KEEP": "me"})


if __name__ == "__main__":
    unittest.main()
