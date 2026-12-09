"""Tests for scheduled web-agent reports: results repo -> agent_report items, once each.

    PYTHONPATH=src python3 -m unittest tests.test_agent_reports
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from intel import agent_reports, results_repo
from intel.store import ItemStore

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 3)
GIT_ID = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]


def git(cwd, *args) -> str:
    return subprocess.run(["git", *GIT_ID, *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def commit_file(repo: Path, relative: str, data) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    git(repo, "add", relative)
    git(repo, "commit", "-q", "-m", relative)


def report(findings, *, producer="grok", topic="scout", day="2026-12-03", tail="") -> str:
    block = json.dumps({"findings": findings}, indent=1)
    return (f"---\nproducer: {producer}\ntopic: {topic}\ndate: {day}\n"
            f"window_start: 2026-12-02T07:00Z\nwindow_end: 2026-12-03T07:00Z\n---\n\n"
            f"# Scout report\n\nOne strong finding today.\n\n```json\n{block}\n```\n{tail}")


FINDING = {
    "title": "Tiny sync engine", "url": "https://x.com/alice/status/111", "author": "@alice",
    "posted_at": "2026-12-02T14:03:00Z", "links": ["https://github.com/alice/sync", "ftp://no"],
    "project": "Notes-App", "what": "A small sync engine.", "why": "Fits offline mode.",
    "evidence": "verified: repo exists", "trial": "Run its demo.",
}


class IngestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.repo, self.state = base / "results", base / "state" / "agent_reports.json"
        git(base, "init", "-q", "-b", "main", str(self.repo))
        self.store = ItemStore(base / "intel.sqlite3")
        self.alerts: list[str] = []

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def write(self, name, text, day="2026-12-03"):
        commit_file(self.repo, f"reports/{day}/{name}", text)

    def run_ingest(self, *, alert_ok=True, dry_run=False):
        def alert(message):
            self.alerts.append(message)
            return alert_ok

        return agent_reports.ingest(
            self.store, self.repo, self.state, ref="main", today=TODAY,
            report_url=lambda rel: f"https://github.com/me/results/blob/main/{rel}",
            alert=alert, log=lambda line: None, dry_run=dry_run)

    def test_findings_become_scoreable_items_once(self):
        self.write("grok-scout.md", report([FINDING, {"what": "Untitled but useful idea."}, {}]))
        first = self.run_ingest()
        self.assertEqual(len(first.created), 2)
        self.assertEqual(len(first.skipped), 1)
        items = {it.title: it for it in self.store.list_items(source_kind="agent_report",
                                                              for_model=True)}
        self.assertEqual(set(items), {"Tiny sync engine", "Untitled but useful idea."})
        item = items["Tiny sync engine"]
        self.assertEqual((item.source, item.url, item.author),
                         ("agent-report:grok", "https://x.com/alice/status/111", "@alice"))
        self.assertIn("suggested project: notes-app", item.text)
        self.assertEqual(item.provenance["agent_report"]["links"], ["https://github.com/alice/sync"])
        # No link at all: the item points at the report itself.
        self.assertEqual(items["Untitled but useful idea."].url,
                         "https://github.com/me/results/blob/main/reports/2026-12-03/grok-scout.md")

        again = self.run_ingest()
        self.assertEqual((again.reports, again.created), ([], []))

    def test_changed_report_keeps_stored_items_untouched(self):
        self.write("grok-scout.md", report([FINDING]))
        self.run_ingest()
        self.write("grok-scout.md", report([FINDING, {**FINDING, "title": "Second thing"}]))
        result = self.run_ingest()
        self.assertEqual([it.title for it in result.created], ["Second thing"])
        self.assertEqual(result.existing, 1)

    def test_invalid_report_alerts_once_per_version_and_retries(self):
        self.write("chatgpt-markets.md",
                   report([FINDING], producer="chatgpt", topic="markets", tail="Trailing."))
        result = self.run_ingest()
        self.assertIn("no ```json block at the end", result.invalid["reports/2026-12-03/chatgpt-markets.md"])
        self.assertEqual(len(self.alerts), 1)
        self.run_ingest()
        self.assertEqual(len(self.alerts), 1)
        self.write("chatgpt-markets.md", report([FINDING], producer="chatgpt", topic="markets"))
        fixed = self.run_ingest()
        self.assertEqual(len(fixed.created), 1)

    def test_unsent_alert_is_retried(self):
        self.write("grok-scout.md", "no frontmatter\n")
        self.assertTrue(self.run_ingest(alert_ok=False).alert_failed)
        self.run_ingest()
        self.assertEqual(len(self.alerts), 2)

    def test_dry_run_writes_nothing(self):
        self.write("grok-scout.md", report([FINDING]))
        result = self.run_ingest(dry_run=True)
        self.assertEqual(len(result.created), 1)
        self.assertEqual(self.store.list_items(source_kind="agent_report"), [])
        self.assertFalse(self.state.exists())

    def test_old_reports_fall_outside_the_lookback(self):
        self.write("grok-scout.md", report([FINDING], day="2026-11-20"), day="2026-11-20")
        self.assertEqual(self.run_ingest().reports, [])

    def test_non_utf8_report_is_an_invalid_report_not_a_crash(self):
        self.write("grok-scout.md", report([FINDING]).encode() + b"\xff\xfe broken")
        self.write("grok-notes.md", report([FINDING], topic="notes"))
        result = self.run_ingest()
        self.assertIn("UTF-8", result.invalid["reports/2026-12-03/grok-scout.md"])
        self.assertEqual(len(self.alerts), 1)
        self.assertEqual(result.reports, ["reports/2026-12-03/grok-notes.md"])

    def test_topic_ending_in_digits_and_its_rerun(self):
        self.write("grok-gpt-5.md", report([FINDING], topic="gpt-5"))
        self.write("grok-gpt-5-2.md", report([{**FINDING, "title": "Rerun"}], topic="gpt-5"))
        result = self.run_ingest()
        self.assertEqual(result.invalid, {})
        self.assertEqual(len(result.created), 2)

    def test_uncommitted_files_are_ignored(self):
        path = self.repo / "reports/2026-12-03/grok-scout.md"
        path.parent.mkdir(parents=True)
        path.write_text(report([FINDING]))
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "init")
        self.assertEqual(self.run_ingest().reports, [])


class BranchSafetyTest(unittest.TestCase):
    def test_reads_origin_without_touching_the_checked_out_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            git(base, "init", "-q", "--bare", "-b", "main", "origin.git")
            git(base, "clone", "-q", "origin.git", "agent")
            commit_file(base / "agent", "README.md", "results\n")
            git(base / "agent", "push", "-q", "origin", "HEAD:main")
            git(base, "clone", "-q", "origin.git", "local")
            local = base / "local"
            git(local, "checkout", "-q", "-b", "mine")
            commit_file(local, "notes.md", "my own work\n")
            head = git(local, "rev-parse", "HEAD")

            commit_file(base / "agent", "reports/2026-12-03/grok-scout.md", report([FINDING]))
            git(base / "agent", "push", "-q", "origin", "HEAD:main")
            self.assertIsNone(results_repo.fetch(local))
            result = agent_reports.ingest(
                None, local, base / "state.json", ref="main", today=TODAY,
                report_url=str, alert=lambda m: True, log=lambda line: None, dry_run=True)

            self.assertEqual(result.reports, ["reports/2026-12-03/grok-scout.md"])
            self.assertEqual(git(local, "rev-parse", "--abbrev-ref", "HEAD"), "mine")
            self.assertEqual(git(local, "rev-parse", "HEAD"), head)
            self.assertFalse((local / "reports").exists())


class ParseTest(unittest.TestCase):
    def test_frontmatter_must_match_name_and_folder(self):
        text = report([])
        self.assertEqual(agent_reports.parse_report("grok-scout-2.md", text, "2026-12-03")["topic"],
                         "scout")
        for name, day, reason in (("gpt-scout.md", "2026-12-03", "file name"),
                                  ("grok-scout.md", "2026-12-04", "folder date"),
                                  ("grok-scout-x.md", "2026-12-03", "file name"),
                                  ("Scout.md", "2026-12-03", "file name is not")):
            with self.subTest(name=name, day=day):
                with self.assertRaisesRegex(agent_reports.ReportError, reason):
                    agent_reports.parse_report(name, text, day)

    def test_out_of_range_times_are_invalid_not_a_crash(self):
        text = report([]).replace("2026-12-02T07:00Z", "0001-01-01T00:00+05:00")
        with self.assertRaisesRegex(agent_reports.ReportError, "ISO-8601"):
            agent_reports.parse_report("grok-scout.md", text, "2026-12-03")
        findings, _ = agent_reports.parse_findings(report([
            {"title": "x", "posted_at": "9999-12-31T23:00-05:00"}]))
        self.assertIsNone(findings[0]["posted_at"])

    def test_window_must_be_ordered(self):
        text = report([]).replace("2026-12-02T07:00Z", "2026-12-04T07:00Z")
        with self.assertRaisesRegex(agent_reports.ReportError, "window_start"):
            agent_reports.parse_report("grok-scout.md", text, "2026-12-03")

    def test_bad_fields_are_kept_not_dropped(self):
        findings, skipped = agent_reports.parse_findings(report([
            {"title": "x", "url": "not a url", "posted_at": "yesterday", "links": "nope"}]))
        self.assertEqual(skipped, [])
        self.assertEqual((findings[0]["url"], findings[0]["posted_at"], findings[0]["links"]),
                         ("", None, []))

    def test_block_must_hold_a_findings_list(self):
        with self.assertRaisesRegex(agent_reports.ReportError, "findings"):
            agent_reports.parse_findings('# r\n\n```json\n{"items": []}\n```\n')


class ScriptTest(unittest.TestCase):
    def test_unset_results_repo_is_a_quiet_no_op(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import agent_reports as script
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GROK_RESULTS_REPO": ""}), \
                contextlib.redirect_stdout(out):
            self.assertEqual(script.main([]), 0)
        self.assertIn("not set", out.getvalue())


if __name__ == "__main__":
    unittest.main()
