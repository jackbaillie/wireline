"""Read-only code check: snapshot, path audit, gates and the filing hook (offline).

    PYTHONPATH=src python3 -m unittest tests.test_code_check -v
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import code_check, project_delivery, result_actions
from intel.agent_turn import ToolCall, TurnResult
from intel.project_delivery import ProjectTarget
from intel.schema import InboxResultDraft, IntelItem
from intel.store import ItemStore

ACTIVE_PROJECTS_MAP = Path(__file__).parent / "fixtures" / "projects_active.json"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "src" / "app.py").write_text("def login():\n    pass\n")
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / ".env.example").write_text("KEY=\n")
    (repo / "big.bin").write_bytes(b"x" * (code_check.MAX_FILE_BYTES + 1))
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "init")
    (repo / ".env").write_text("KEY=secret\n")
    (repo / "ignored.txt").write_text("ignored\n")
    (repo / "untracked.md").write_text("untracked\n")
    (repo / "src" / "app.py").write_text("uncommitted change\n")
    return repo


def tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_snapshot_is_the_committed_tree_only(self):
        repo = make_repo(self.tmp)
        dest = self.tmp / "run" / "work"
        dest.mkdir(parents=True)
        skipped = code_check.snapshot(repo, dest)
        self.assertEqual(tree(dest), [".env.example", ".gitignore", "src/app.py"])
        self.assertEqual((dest / "src" / "app.py").read_text(), "def login():\n    pass\n")
        self.assertIn("big.bin", skipped)
        self.assertEqual(os.listdir(self.tmp / "run"), ["work"])

    def test_tracked_env_files_are_dropped(self):
        repo = make_repo(self.tmp)
        (repo / "deploy").mkdir()
        (repo / "deploy" / ".env.production").write_text("TOKEN=x\n")
        git(repo, "add", "-f", "deploy/.env.production")
        git(repo, "commit", "-qm", "oops")
        dest = self.tmp / "work"
        dest.mkdir()
        code_check.snapshot(repo, dest)
        self.assertFalse((dest / "deploy" / ".env.production").exists())

    def test_the_size_cap_counts_skipped_members_too(self):
        repo = make_repo(self.tmp)  # big.bin is skipped as too large, yet counts toward the cap
        dest = self.tmp / "work"
        dest.mkdir()
        with mock.patch.object(code_check, "MAX_SNAPSHOT_BYTES", code_check.MAX_FILE_BYTES):
            with self.assertRaisesRegex(code_check.CheckError, "larger than"):
                code_check.snapshot(repo, dest)

    def test_not_a_repo_raises(self):
        dest = self.tmp / "work"
        dest.mkdir()
        with self.assertRaises(code_check.CheckError):
            code_check.snapshot(self.tmp, dest)

    def test_the_repo_cli_config_stays_out_of_the_working_directory(self):
        repo = make_repo(self.tmp)
        for name, text in ((".omp/config.yml", "modelRoles: {}\n"),
                           (".claude/settings.json", "{}\n"), (".mcp.json", "{}\n")):
            (repo / name).parent.mkdir(exist_ok=True)
            (repo / name).write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "cli config")
        work = self.tmp / "run" / "work"
        work.mkdir(parents=True)
        code_check.prepare_snapshot(repo)(work)
        self.assertEqual(os.listdir(work), ["repo"])
        self.assertIn(".omp/config.yml", tree(work / "repo"))


def ok(tool: str, args: dict, *, resolved: list[str] | None = None) -> ToolCall:
    return ToolCall(tool, "", args, status="ok", resolved=list(resolved or []))


class AuditTests(unittest.TestCase):
    work = Path("/tmp/wireline-agent-0/run-x/work")
    root = work / "repo"

    def audit(self, *calls: ToolCall) -> str:
        return code_check.audit_paths(list(calls), self.root)

    def test_inside_paths_pass(self):
        self.assertEqual(self.audit(
            ok("Read", {"file_path": str(self.root / "src/app.py")}),
            ok("read", {"path": "repo/src/app.py:1-20"}),
            ok("read", {"path": "repo/README.md:2-4:raw"}),
            ok("read", {"path": "repo/README.md:raw:2-4"}),
            ok("read", {"path": "repo/README.md:5-16,960-973"}),
            ok("read", {"path": "repo/README.md:-5"}),
            ok("read", {"path": "repo/README.md:50+150"}),
            ok("grep", {"pattern": "login", "path": "repo/src;!repo/tests"}),
            ok("grep", {"pattern": "login"}),
            ok("Glob", {"pattern": "**/*.{py,ts}"}),
            ok("read", {"path": "repo/src/app.py"}, resolved=[str(self.root / "src/app.py")]),
        ), "")

    def test_out_of_snapshot_paths_fail(self):
        cases = [
            ok("Read", {"file_path": "/etc/passwd"}),
            ok("read", {"path": "../../home/user/.ssh/id_ed25519"}),
            ok("read", {"path": "repo/../../x"}),
            ok("read", {"path": "~/.bashrc"}),
            ok("grep", {"pattern": "x", "path": "repo;/etc"}),
            ok("Grep", {"pattern": "x", "path": "/etc"}),
            ok("Glob", {"pattern": "/etc/**"}),
            ok("Glob", {"pattern": "../**"}),
            ok("read", {"path": "https://example.com/"}),
            ok("read", {"path": str(self.work.parent / "home" / ".bashrc")}),
            # omp path grammar
            ok("read", {"path": "repo/README.md;/etc/hostname"}),
            ok("grep", {"pattern": "x", "path": "repo /etc"}),
            ok("glob", {"pattern": "*", "path": "repo /etc"}),
            ok("grep", {"pattern": "x", "path": "repo,/etc/passwd"}),
            ok("glob", {"pattern": "*", "path": "repo,/etc/passwd"}),
            ok("glob", {"pattern": "*", "path": "{/etc,repo}/*"}),
            ok("glob", {"pattern": "{/etc,repo}/*"}),
            ok("read", {"path": "x:/../../../../etc/passwd"}),
            ok("read", {"path": ":/etc/passwd"}),
            ok("read", {"path": "history:/abc"}),
            ok("read", {"path": "history://x"}),
            ok("read", {"path": "cfg:/a"}),
            ok("read", {"path": "pr:/host/o/r/1"}),
            ok("grep", {"pattern": "x", "path": "agent://a"}),
            ok("read", {"path": "repo/src/app.py"}, resolved=["/etc/passwd"]),
            ok("read", {"path": "repo/src/app.py"}, resolved=["memory://root"]),
        ]
        for call in cases:
            with self.subTest(tool=call.tool, args=call.args, resolved=call.resolved):
                self.assertTrue(self.audit(ok("read", {"path": "repo/a.py"}), call))

    def test_refused_calls_are_harmless_but_prove_nothing(self):
        refused = ToolCall("read", "", {"path": "/etc/passwd"}, status="refused")
        self.assertEqual(self.audit(refused, ok("read", {"path": "repo/a.py"})), "")
        self.assertTrue(self.audit(refused))
        self.assertTrue(self.audit())

    def test_a_call_without_a_result_fails_closed(self):
        missing = ToolCall("read", "", {"path": "repo/a.py"}, status="missing")
        self.assertTrue(self.audit(ok("read", {"path": "repo/a.py"}), missing))


class RunCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = make_repo(self.tmp)

    def run_check(self, *calls: ToolCall, text: str = '{"answer": "Yes, in src/app.py."}'):
        work = self.tmp / "run" / "work"

        def fake_turn(cli, step, prompt, *, system_prompt, timeout, prepare=None, **_):
            shutil.rmtree(work.parent, ignore_errors=True)  # each turn gets a fresh run folder
            work.mkdir(parents=True)
            prepare(work)
            return TurnResult(ok=True, cli=cli, step=step, text=text, calls=list(calls),
                              workdir=str(work))

        with mock.patch.object(code_check.agent_turn, "run_turn", side_effect=fake_turn):
            outcome = code_check.run_check("omp", self.repo, project="p", question="q",
                                           title="t", body="b", timeout_s=5)
        self.assertEqual(os.listdir(work), ["repo"])
        return outcome

    def test_answer_needs_a_successful_read_of_the_snapshot(self):
        outcome = self.run_check(ok("read", {"path": "repo/src/app.py"}))
        self.assertTrue(outcome.ok, outcome.error)
        self.assertEqual(outcome.answer, "Yes, in src/app.py.")
        self.assertFalse(self.run_check().ok)

    def test_audit_root_is_the_snapshot_folder(self):
        outside = ok("read", {"path": str(self.tmp / "run" / "work" / "notes.txt")})
        outcome = self.run_check(ok("read", {"path": "repo/src/app.py"}), outside)
        self.assertFalse(outcome.ok)
        self.assertIn("outside the snapshot", outcome.error)


class ParseAnswerTests(unittest.TestCase):
    def test_answer_is_cut_to_two_sentences(self):
        answer, error = code_check.parse_answer(
            '```json\n{"answer": "Yes, in src/a.py. It also logs. And more. Extra."}\n```')
        self.assertEqual((answer, error), ("Yes, in src/a.py. It also logs.", ""))

    def test_control_characters_are_removed(self):
        answer, _ = code_check.parse_answer('{"answer": "Yes\\u001b[31m in src/a.py\\u009b."}')
        self.assertEqual(answer, "Yes [31m in src/a.py .")

    def test_bad_replies(self):
        for text in ("not json", '{"answer": ""}', '["x"]', '{"answer": "\\u001b"}'):
            self.assertEqual(code_check.parse_answer(text)[0], "")


def _draft(destination: str, importance: str, subject: str) -> InboxResultDraft:
    draft = InboxResultDraft(
        category="method", domain="finance", subject_identity=f"subject-{subject}",
        title="Rate-limit the login endpoint", body="Add a limiter in front of login.",
        decision_question="Should we rate-limit login?",
        admission_reason="The source presents a concrete change for the project.",
        result_kind="new", route_mode="auto_candidate", suggested_destination=destination,
        claim_status="unverified", claim_text="A concrete claim.")
    draft.importance = importance
    return draft


class FilingHookTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP),
                                           "CODE_CHECK_ENABLED": "1", "CODE_CHECK_MAX_PER_RUN": "3"})
        env.start()
        self.addCleanup(env.stop)
        started = mock.patch.object(code_check, "_started", 0)
        started.start()
        self.addCleanup(started.stop)
        cli = mock.patch.object(code_check.agent_turn, "agent_cli", return_value=("omp", ""))
        cli.start()
        self.addCleanup(cli.stop)
        self.gate = mock.patch("intel.sandbox_canary.ensure", return_value="")
        self.gate.start()
        self.addCleanup(self.gate.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)
        self.item = IntelItem(source="rss", source_kind="rss", native_id="n", title="Source",
                              url="https://example.test/source")
        self.store.upsert_item(self.item)
        self.logs: list[str] = []

    def target(self, name: str = "wireline", *, ssh: str = "") -> ProjectTarget:
        root = self.tmp / "projects"
        (root / name / ".git").mkdir(parents=True, exist_ok=True)
        return ProjectTarget(key=f"{project_delivery.LOCAL_HOST}:{name}", name=name,
                             host=project_delivery.LOCAL_HOST, root=root, ssh_target=ssh)

    def card(self, importance: str = "high", subject: str = "s") -> dict:
        result_id = self.store.record_item_analysis(
            self.item.id, subject, [_draft("wireline", importance, subject)], brief_kind="brief",
            source_intent="curated_feed")["result_ids"][0]
        return self.store.get_inbox_result(result_id)

    def line(self, card: dict, target: ProjectTarget, outcome=None, **kw):
        outcome = outcome or code_check.CheckOutcome(ok=True, answer="Not yet; it fits in src/app.py.")
        with mock.patch.object(code_check, "run_check", return_value=outcome) as run:
            text = code_check.entry_line(self.store, card, target, log=self.logs.append, **kw)
        return text, run

    def test_disabled_by_default(self):
        with mock.patch.dict(os.environ, {"CODE_CHECK_ENABLED": ""}):
            text, run = self.line(self.card(), self.target())
        self.assertEqual(text, "")
        run.assert_not_called()

    def test_only_high_importance_cards_are_checked(self):
        text, run = self.line(self.card("medium"), self.target())
        self.assertEqual(text, "")
        run.assert_not_called()

    def test_ssh_projects_are_skipped_with_a_note(self):
        text, run = self.line(self.card(), self.target(ssh="dev@build-host"))
        self.assertEqual(text, "")
        run.assert_not_called()
        self.assertTrue(any("SSH-host" in line for line in self.logs))

    def test_one_check_per_card_ever_and_the_answer_is_stored(self):
        card, target = self.card(), self.target()
        first, run = self.line(card, target)
        self.assertEqual(first, "Check: Not yet; it fits in src/app.py.")
        run.assert_called_once()
        again, run = self.line(card, target)
        self.assertEqual(again, first)
        run.assert_not_called()
        self.assertEqual(self.store.get_inbox_result(card["id"])["check_answer"],
                         "Not yet; it fits in src/app.py.")

    def test_a_failed_check_stores_nothing_and_is_not_retried(self):
        card, target = self.card(), self.target()
        failed = code_check.CheckOutcome(ok=False, error="read outside the snapshot succeeded")
        text, _ = self.line(card, target, outcome=failed)
        self.assertEqual(text, "")
        self.assertEqual(self.store.get_inbox_result(card["id"])["check_answer"], "")
        again, run = self.line(card, target)
        self.assertEqual(again, "")
        run.assert_not_called()

    def test_a_failed_sandbox_self_test_claims_nothing(self):
        card = self.card()
        with mock.patch("intel.sandbox_canary.ensure",
                        return_value="the sandbox self-test failed for omp; the tool steps skip"):
            text, run = self.line(card, self.target())
        self.assertEqual(text, "")
        run.assert_not_called()
        self.assertIsNone(self.store.get_result_check(card["id"]))
        self.assertTrue(any("sandbox self-test failed" in line for line in self.logs))

    def test_a_stored_answer_is_not_reused_for_another_project(self):
        card = self.card()
        first, _ = self.line(card, self.target("wireline"))
        self.assertTrue(first)
        rerouted, run = self.line(card, self.target("other"))
        self.assertEqual(rerouted, "")
        run.assert_not_called()

    def test_per_run_cap(self):
        target = self.target()
        with mock.patch.dict(os.environ, {"CODE_CHECK_MAX_PER_RUN": "1"}):
            self.line(self.card(subject="a"), target)
            text, run = self.line(self.card(subject="b"), target)
        self.assertEqual(text, "")
        run.assert_not_called()

    def test_check_line_lands_in_the_filed_entry_and_a_crash_never_blocks_filing(self):
        target = self.target()
        checked = self.card(subject="checked")
        with mock.patch.object(code_check, "run_check", return_value=code_check.CheckOutcome(
                ok=True, answer="Already done in src/limits.py.")):
            outcome = result_actions.send_project_candidate(self.store, checked["id"], target=target)
        self.assertTrue(outcome.ok, outcome.message)
        crashed = self.card(subject="crashed")
        with mock.patch.object(code_check, "run_check", side_effect=RuntimeError("boom")):
            outcome = result_actions.send_project_candidate(self.store, crashed["id"], target=target)
        self.assertTrue(outcome.ok, outcome.message)
        text = (target.checkout / "docs" / "WIRELINE.md").read_text()
        self.assertIn("  Check: Already done in src/limits.py.", text)
        self.assertEqual(text.count("Check:"), 1)


if __name__ == "__main__":
    unittest.main()
