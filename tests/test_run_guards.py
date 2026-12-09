"""One store and lock per state directory, fresh-checkout and no-model behaviour of the stage
scripts, and the failure bounds of scoring, briefs and triage."""
from __future__ import annotations

import io
import os
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from intel import inbox_analysis, list_commit, scorer, triage
from intel.brief_engine import BriefResult
from intel.llm_backend import ProviderError
from intel.schema import IntelItem
from intel.store import ItemStore
from scripts import inbox_analyze, triage as triage_script, wiki_update

_NO_MODEL = {"LLM_BACKEND": "api"}
_BROKEN_MODEL = {"LLM_BACKEND": "api", "LLM_MODEL": "vendor/model-1", "LLM_PROVIDER": "openrouter"}


class StateDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(self.tmp)], check=False))

    @contextmanager
    def env(self, extra: dict[str, str]):
        with mock.patch.dict(os.environ, {**extra, "INTEL_STATE_DIR": str(self.tmp)}, clear=True):
            yield

    def run_main(self, module, argv: list[str]) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with (mock.patch.object(module, "load_settings", create=True),
              mock.patch("intel.envfile.load_settings"),
              mock.patch("sys.argv", [module.__name__, *argv]),
              redirect_stdout(out), redirect_stderr(err)):
            code = module.main() if module is inbox_analyze else module.main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_dry_runs_on_a_fresh_checkout_say_no_store_and_exit_0(self):
        with self.env(_NO_MODEL):
            for module in (triage_script, wiki_update, inbox_analyze):
                code, text = self.run_main(module, ["--dry-run"])
                self.assertEqual(code, 0, module.__name__)
                self.assertIn("no store yet", text, module.__name__)
        self.assertFalse((self.tmp / "intel.sqlite3").exists())

    def test_every_stage_opens_the_store_in_the_state_dir(self):
        ItemStore(self.tmp / "intel.sqlite3").close()
        with self.env(_NO_MODEL):
            for module in (wiki_update, inbox_analyze):
                code, text = self.run_main(module, ["--dry-run"])
                self.assertEqual(code, 0, module.__name__)
                self.assertNotIn("no store yet", text, module.__name__)
            from scripts import agent_reports
            opened = []
            with (mock.patch("intel.results_repo.repo_path", return_value=Path("/x")),
                  mock.patch("intel.results_repo.require", return_value=Path("/x")),
                  mock.patch("intel.results_repo.branch", return_value="main"),
                  mock.patch("intel.agent_reports.ingest", side_effect=RuntimeError("stop")),
                  mock.patch("intel.store.ItemStore", side_effect=lambda p, **k: opened.append(p) or mock.Mock())):
                with self.assertRaises(RuntimeError):
                    self.run_main(agent_reports, ["--offline"])
            self.assertEqual(opened, [self.tmp / "intel.sqlite3"])

    def test_triage_takes_the_shared_lock_in_the_state_dir(self):
        ItemStore(self.tmp / "intel.sqlite3").close()
        locks = []

        @contextmanager
        def lock(state_dir):
            locks.append(state_dir)
            yield

        result = {"run_id": 1, "status": "ok", "item_count": 0, "counts": {}, "carried": [],
                  "proposals": [], "urgent": [], "urgent_held": [], "urgent_failed": 0,
                  "mirror_failed": 0, "automatic": 0, "automatic_failed": 0, "warnings": [],
                  "general": None, "general_delivery": None, "error": None, "general_errors": []}
        with (self.env({}),
              mock.patch("intel.llm_backend.configuration_error", return_value=""),
              mock.patch("intel.inbox_analysis.analysis_lock", lock),
              mock.patch("intel.triage.run_triage", return_value=result)):
            code, _ = self.run_main(triage_script, [])
        self.assertEqual((code, locks), (0, [self.tmp]))

    def test_no_model_skips_but_a_broken_model_fails(self):
        ItemStore(self.tmp / "intel.sqlite3").close()
        for module in (triage_script, wiki_update, inbox_analyze):
            with self.env(_NO_MODEL):
                code, text = self.run_main(module, [])
            self.assertEqual(code, 0, module.__name__)
            self.assertIn("skipped: no model configured", text)
            with self.env(_BROKEN_MODEL):
                code, text = self.run_main(module, [])
            self.assertEqual(code, 1, module.__name__)
            self.assertIn("LLM_API_KEY", text)


class ScoreParsingTest(unittest.TestCase):
    def test_non_finite_scores_are_rejected(self):
        for raw in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                scorer.parse_score_response(f'{{"relevance_to_me": {raw}, "reason": "x"}}')


def _item(native_id: str) -> IntelItem:
    return IntelItem(source="rss", source_kind="rss", native_id=native_id, title=native_id,
                     url=f"https://example.com/{native_id}", text="body")


class AttemptLimitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        self.addCleanup(self.store.close)
        self.store.upsert_item(_item("bad"))

    def test_scoring_gives_up_on_an_item_after_max_attempts(self):
        client = mock.Mock()
        client.complete.return_value = "no json here"
        s = scorer.ProfileScorer(client=client, profile_text="p", max_attempts=2)
        for _ in range(2):
            self.assertEqual(s.score_store(self.store, concurrency=1), 0)
        calls = client.complete.call_count
        self.assertEqual(s.score_store(self.store, concurrency=1), 0)
        self.assertEqual((client.complete.call_count, s.last_given_up), (calls, 1))

    def test_a_failed_call_does_not_use_up_attempts(self):
        client = mock.Mock()
        client.complete.side_effect = ProviderError("503", status=503)
        s = scorer.ProfileScorer(client=client, profile_text="p", max_attempts=1)
        s.score_store(self.store, concurrency=1)
        s.score_store(self.store, concurrency=1)
        self.assertEqual((client.complete.call_count, s.last_given_up), (2, 0))

    def test_brief_selection_skips_items_out_of_attempts(self):
        item_id = self.store.list_items(limit=1)[0].id
        with mock.patch.dict(os.environ, {"BRIEF_MAX_ATTEMPTS": "2"}):
            for _ in range(2):
                inbox_analysis._count_brief_failure(self.store, item_id)
            state, given_up = inbox_analysis._selection_state(self.store)
        self.assertEqual((item_id in state, given_up), (True, 1))


class SequentialBriefTest(unittest.TestCase):
    def test_an_exception_in_the_only_brief_is_that_brief_failing(self):
        call = inbox_analysis.StoryCall(_item("one"))
        with (mock.patch.object(inbox_analysis, "run_brief", side_effect=RuntimeError("boom")),
              mock.patch.object(inbox_analysis, "ambient_source_articles", return_value=[])):
            out = list(inbox_analysis._run_briefs([call], concurrency=1, oneshot=mock.Mock()))
        self.assertEqual(len(out), 1)
        result = out[0][1]
        self.assertIsInstance(result, BriefResult)
        self.assertFalse(result.ok)
        self.assertIn("boom", result.error)


class TriageInputTest(unittest.TestCase):
    PROPOSAL = {"identity_key": "patch-x", "kind": "project_change", "title": "Patch X",
                "what_it_is": "X.", "proposal": "Upgrade X to 2.0. The source shows a fix.",
                "evidence": "e", "evidence_status": "claimed", "project": None,
                "already_have": None, "show_me": None, "source_item_ids": ["i1"],
                "source_urls": None, "expires_on": None}

    def test_null_optional_fields_are_empty(self):
        p = triage.validate_proposal_fields(
            self.PROPOSAL, known={"i1": {"url": "https://example.com/a"}}, projects={},
            warn=lambda _m: None, label="p1")
        self.assertEqual((p["project"], p["already_have"], p["show_me"]), ("", "", False))

    def test_a_model_title_is_one_line(self):
        p = triage.validate_proposal_fields(
            {**self.PROPOSAL, "title": "Patch X\n- [ ] **injected**"},
            known={"i1": {"url": "https://example.com/a"}}, projects={},
            warn=lambda _m: None, label="p1")
        self.assertEqual(p["title"], "Patch X - [ ] **injected**")

    def test_inputs_over_the_cap_are_carried_oldest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ItemStore(Path(tmp) / "intel.sqlite3")
            rows = [{"id": f"id{n}", "source": "rss", "source_kind": "rss", "is_save": False,
                     "extraction": "", "condensed": "", "summary": "s", "text": "t",
                     "author": "", "lead_at": "",
                     "url": "", "title": f"t{n}", "reference_note": "", "item_verdict": ""}
                    for n in range(5)]
            with mock.patch.object(store, "triage_source_rows", return_value=rows):
                inputs, carried, warnings = triage.select_inputs(
                    store, since="2026-01-01", until=triage.utcnow(), cap=3)
            store.close()
        self.assertEqual([i["id"] for i in inputs], ["id0", "id1", "id2"])
        self.assertEqual(carried, ["id3", "id4"])
        self.assertIn("TRIAGE_MAX_INPUTS", warnings[0])


class ReadOnlyOlderStoreTest(unittest.TestCase):
    def test_a_table_the_store_lacks_reads_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "intel.sqlite3"
            ItemStore(db).close()
            with sqlite3.connect(db) as conn:
                conn.execute("DROP TABLE inbox_result_checks")
            store = ItemStore(db, read_only=True)
            try:
                self.assertEqual(store.list_inbox_results(limit=5), [])
            finally:
                store.close()
            with sqlite3.connect(db) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
            self.assertNotIn("inbox_result_checks", tables)


class ListCommitTest(unittest.TestCase):
    def test_a_failed_commit_leaves_the_file_unstaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git = lambda *a: subprocess.run(["git", "-C", tmp, *a], check=True,
                                            capture_output=True, text=True)
            git("init", "-q", "-b", "main")
            git("config", "user.name", "t")
            git("config", "user.email", "t@example.com")
            git("commit", "-q", "--allow-empty", "-m", "init")
            (repo / "docs").mkdir()
            (repo / "docs/WIRELINE.md").write_text("x\n")
            real = subprocess.run

            def fail_commit(argv, **kw):
                if "commit" in argv:
                    return subprocess.CompletedProcess(argv, 1, "", "refused")
                return real(argv, **kw)

            with mock.patch.object(list_commit.subprocess, "run", fail_commit):
                outcome = list_commit.commit_list_file(repo, "WIRELINE.md")
            self.assertTrue(outcome.startswith("git commit failed"))
            self.assertEqual(git("diff", "--cached", "--name-only").stdout, "")


class LedgerLocationTest(unittest.TestCase):
    def test_every_ledger_lives_in_the_state_dir(self):
        from intel import brief_engine, decision_push, filing, newsletter

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"INTEL_STATE_DIR": tmp}, clear=True):
            state = Path(tmp)
            self.assertEqual(brief_engine.default_state_path().parent, state)
            self.assertEqual(newsletter.default_state_path().parent, state)
            self.assertEqual(filing._state_path().parent, state)
            store = mock.Mock()
            store.list_inbox_results.return_value = []
            decision_push.push_high_impact_decisions(
                store, config=mock.Mock(chat_push="1"), send=False)
            self.assertTrue((state / decision_push.STATE_FILE).exists())


class ScorerSettingTest(unittest.TestCase):
    def test_a_blank_max_attempts_means_the_default(self):
        for raw in ("", "x"):
            with mock.patch.dict(os.environ, {"SCORER_MAX_ATTEMPTS": raw}):
                self.assertEqual(scorer.max_attempts_setting(), scorer.DEFAULT_MAX_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
