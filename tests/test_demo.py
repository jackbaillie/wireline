"""The offline demo runs the real pipeline end to end, deterministically, inside --out only."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "scripts" / "demo.py"
SCHEMA = REPO / "schemas" / "intelligence_item.schema.json"
ITEMS = REPO / "examples" / "demo" / "items.json"
ANSWERS = REPO / "examples" / "demo" / "answers.json"
SAMPLE_PROJECTS = REPO / "examples" / "demo" / "projects"
PROJECTS = ("software-factory", "detection-rules", "vuln-research")
OUTPUT_FILES = ("briefs.md", "digest.md", "mcp.json", "project-hosts.json", "projects.json",
                "telegram.md", "wiki.json", "wireline-demo.sqlite3")
OUTPUTS = OUTPUT_FILES + ("projects", "wiki")
#: Repo locations the pipeline's module-relative default paths write to (cwd-relative defaults are
#: covered by running the demo from an empty working directory).
WATCHED = ("state", "configs", "examples")


def _tree(root: Path) -> dict[str, int]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): path.stat().st_mtime_ns
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _repo_snapshot() -> dict[str, dict[str, int]]:
    return {name: _tree(REPO / name) for name in WATCHED}


class DemoTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wireline-demo-test-")
        self.tmp = Path(self._tmp.name)
        for name in ("cwd", "home", "tmp"):
            (self.tmp / name).mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_demo(self, out: Path) -> subprocess.CompletedProcess:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.tmp / "home"),
            "TMPDIR": str(self.tmp / "tmp"),
            "SQLITE_TMPDIR": str(self.tmp / "tmp"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        return subprocess.run(
            [sys.executable, str(DEMO), "--out", str(out)],
            cwd=self.tmp / "cwd", env=env, capture_output=True, text=True, timeout=120,
        )

    def test_demo_runs_deterministically_inside_out(self) -> None:
        before = _repo_snapshot()
        first, second = self.tmp / "out-1", self.tmp / "out-2"
        run = self.run_demo(first)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        second.mkdir()
        self.assertEqual(self.run_demo(second).returncode, 0)

        for name in OUTPUT_FILES:
            self.assertGreater((first / name).stat().st_size, 0, name)
        for name in ("briefs.md", "digest.md", "telegram.md"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        for out in (first, second):
            self.assertCountEqual((p.name for p in out.iterdir()), OUTPUTS)

        counts = {
            key: int(value)
            for key, value in re.findall(r"^([A-Za-z ]+):\s+(\d+)", run.stdout, re.MULTILINE)
        }
        items = json.loads(ITEMS.read_text(encoding="utf-8"))
        loaded, briefed = counts["items loaded"], counts["briefed"]
        self.assertEqual(loaded, len(items))
        self.assertIn(f"({sum(i['source_kind'].startswith('x_') for i in items)} from X;",
                      run.stdout)
        self.assertEqual(counts["items scored"], loaded)
        self.assertGreater(briefed, 0)
        self.assertLess(briefed, loaded)
        self.assertEqual(counts["selected"], briefed)
        # The default selection mode: auto-reads at the floor, judged picks and saves add up.
        auto = int(re.search(r"^auto-read:\s+(\d+)", run.stdout, re.MULTILINE).group(1))
        judged = int(re.search(r"^judged:\s+(\d+) of", run.stdout, re.MULTILINE).group(1))
        self.assertGreater(auto, 0)
        self.assertGreater(judged, 0)
        self.assertEqual(auto + judged + counts["saves"], briefed)
        self.assertEqual(counts["triaged"], briefed)
        self.assertEqual(run.stdout.count("(0 failed)"), 2)
        self.assertIn(str(first / "digest.md"), run.stdout)
        briefs = (first / "briefs.md").read_text(encoding="utf-8")
        self.assertEqual(briefs.count("\n## "), briefed)
        self.assertEqual(briefs.count("- why briefed: auto-read:"), auto)
        self.assertEqual(briefs.count("- why briefed: judged worth a read"), judged)

        # Every sample project is indexed from its files and routed on this machine only.
        config = json.loads((first / "projects.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(config["_index"]), sorted(PROJECTS))
        for name in PROJECTS:
            self.assertTrue(config[name])
            record = config["_index"][name]
            self.assertTrue(record["description"] and record["stack"] and record["dependencies"])
            self.assertEqual(record["activity"]["commits_30d"], 1)
        hosts = json.loads((first / "project-hosts.json").read_text(encoding="utf-8"))
        self.assertEqual(hosts["hosts"], {})

        # Triage files every proposal into its project's list, by importance.
        filed, proposals = counts["filed"], counts["proposals"]
        self.assertEqual(filed, proposals)
        answers = json.loads((first / "mcp.json").read_text(encoding="utf-8"))
        lists = {entry["project"]: entry for entry in answers["list_proposals"]}
        self.assertEqual(sorted(lists), sorted(PROJECTS))
        high = 0
        for name in PROJECTS:
            listed = lists[name]["counts"]
            self.assertGreater(listed["high"] + listed["medium"], 0, name)
            wireline_md = (first / "projects" / name / "docs" / "WIRELINE.md").read_text(
                encoding="utf-8")
            self.assertEqual(wireline_md.count("<!-- inbox-result:"),
                             listed["high"] + listed["medium"], name)
            self.assertEqual(listed["low"], 0, name)
            high += listed["high"]
        self.assertEqual(sum(lists[n]["counts"]["medium"] + lists[n]["counts"]["high"]
                             for n in PROJECTS), filed)
        self.assertEqual(lists["software-factory"]["counts"]["high"], 1)
        self.assertEqual(lists["detection-rules"]["counts"]["high"], 1)
        self.assertEqual(lists["vuln-research"]["counts"]["high"], 0)
        self.assertIn(f"({high} high, {filed - high} medium)", run.stdout)
        self.assertIn("nginx 1.30.7", lists["software-factory"]["open"]["high"][0]["title"])

        # Each urgent alert was recorded once, printed, stored as sent, and never left --out.
        alerts = counts["alerts"]
        self.assertEqual(alerts, 2)
        telegram = (first / "telegram.md").read_text(encoding="utf-8")
        self.assertEqual(telegram.count("## Topic: urgent"), alerts)
        db = sqlite3.connect(f"file:{first / 'wireline-demo.sqlite3'}?mode=ro", uri=True)
        try:
            states = [row[0] for row in db.execute("SELECT state FROM triage_urgent_pushes")]
            editions = db.execute("SELECT title, body_md FROM newsletters").fetchall()
        finally:
            db.close()
        self.assertEqual(states, ["sent"] * alerts)

        # One daily brief, stored for the UI: a numbered story per briefed feed item, no saves.
        self.assertEqual(len(editions), 1)
        title, body = editions[0]
        self.assertEqual(title, "Daily Brief — 2026-11-21")
        self.assertEqual(len(re.findall(r"^\d+\. \*\*", body, re.MULTILINE)),
                         counts["daily brief"])
        saves = [i for i in items
                 if i["source_kind"] in ("x_bookmark", "youtube_save")]
        self.assertEqual(counts["daily brief"], briefed - len(saves))
        for save in saves:
            self.assertNotIn(save["url"], body)
        for text in telegram.split("## Topic: urgent")[1:]:
            self.assertIn(text.strip().splitlines()[0], run.stdout)
        self.assertIn("software-factory", telegram)
        self.assertIn("detection-rules", telegram)

        # The wiki and the MCP answers cover the same items.
        self.assertGreater(counts["write ups"], 0)
        self.assertEqual(len(list((first / "wiki" / "sources").rglob("*.md"))), counts["write ups"])
        self.assertGreater(counts["topic pages"], 0)
        self.assertIn("topic", {hit["kind"] for hit in answers["search_wiki"]})
        self.assertIn("demo-nginx-http2-rce",
                      {hit["item_id"] for hit in answers["search_items"]})
        self.assertEqual(sorted(p["name"] for p in answers["list_projects"]), sorted(PROJECTS))

        # Nothing outside --out: no cwd-relative files, no home or temp files, no repo writes.
        for name in ("cwd", "home", "tmp"):
            self.assertEqual(list((self.tmp / name).iterdir()), [], name)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()),
                         ["cwd", "home", "out-1", "out-2", "tmp"])
        self.assertEqual(_repo_snapshot(), before)

    def test_refuses_to_reuse_demo_output(self) -> None:
        out = self.tmp / "out"
        self.assertEqual(self.run_demo(out).returncode, 0)
        before = _tree(out)
        run = self.run_demo(out)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("choose a new or empty directory", run.stderr)
        self.assertEqual(_tree(out), before)
        self.assertCountEqual((p.name for p in out.iterdir()), OUTPUTS)

    def test_refuses_nonempty_directories_even_with_a_demo_marker(self) -> None:
        out = self.tmp / "out"
        out.mkdir()
        notes = out / "notes.txt"
        notes.write_text("keep me", encoding="utf-8")
        marker = out / ".wireline-demo"
        for marked in (False, True):
            with self.subTest(marked=marked):
                if marked:
                    marker.write_text("Output of scripts/demo.py; safe to delete.\n", encoding="utf-8")
                run = self.run_demo(out)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("is not empty", run.stderr)
                self.assertEqual(notes.read_text(encoding="utf-8"), "keep me")
                self.assertEqual(set(out.iterdir()), {notes, marker} if marked else {notes})

    def test_refuses_symlink_output_without_touching_targets(self) -> None:
        target = self.tmp / "target"
        target.mkdir()
        alias = self.tmp / "alias"
        alias.symlink_to(target, target_is_directory=True)
        missing = self.tmp / "missing"
        dangling = self.tmp / "dangling"
        dangling.symlink_to(missing, target_is_directory=True)
        for out in (alias, alias / "nested", dangling):
            with self.subTest(out=out):
                run = self.run_demo(out)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("symlink", run.stderr)
                self.assertEqual(list(target.iterdir()), [])
                self.assertFalse(missing.exists())

    def test_refuses_existing_database_and_scratch_symlinks(self) -> None:
        out = self.tmp / "out"
        out.mkdir()
        target_db = self.tmp / "elsewhere.sqlite3"
        target_db.write_bytes(b"do not open or replace")
        target_tmp = self.tmp / "tmp"
        db = out / "wireline-demo.sqlite3"
        scratch = out / "tmp"
        db.symlink_to(target_db)
        scratch.symlink_to(target_tmp, target_is_directory=True)
        run = self.run_demo(out)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("is not empty", run.stderr)
        self.assertEqual(set(out.iterdir()), {db, scratch})
        self.assertEqual(db.readlink(), target_db)
        self.assertEqual(scratch.readlink(), target_tmp)
        self.assertEqual(target_db.read_bytes(), b"do not open or replace")
        self.assertEqual(list(target_tmp.iterdir()), [])

    def test_sample_items_follow_the_public_schema(self) -> None:
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        allowed = set(schema["properties"])
        statuses = set(schema["properties"]["status"]["enum"])
        source_rules = schema["properties"]["source"]["anyOf"]
        sources = set(source_rules[0]["enum"])
        source_pattern = source_rules[1]["pattern"]
        items = json.loads(ITEMS.read_text(encoding="utf-8"))
        self.assertTrue(12 <= len(items) <= 20)
        self.assertGreaterEqual(len({item["source_kind"] for item in items}), 3)
        self.assertEqual(len({item["id"] for item in items}), len(items))
        for item in items:
            self.assertLessEqual(set(item), allowed, item["id"])
            for key in schema["required"]:
                self.assertTrue(item.get(key), f"{item['id']}: {key}")
            self.assertIn(item["status"], statuses)
            if not re.fullmatch(source_pattern, item["source"]):
                self.assertIn(item["source"], sources)
            self.assertRegex(item["url"], r"^https://[^/\s]+/")
            self.assertTrue(item.get("published_at"), item["id"])

    def test_canned_answers_cite_sample_items_and_projects(self) -> None:
        """The stand-in's answers only name items in items.json and the sample project repos."""
        ids = {item["id"] for item in json.loads(ITEMS.read_text(encoding="utf-8"))}
        answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
        self.assertEqual(sorted(p.name for p in SAMPLE_PROJECTS.iterdir()), sorted(PROJECTS))
        self.assertEqual(sorted(answers["index"]), sorted(PROJECTS))
        self.assertLessEqual(set(answers["reader_projects"]), ids)
        self.assertLessEqual(set(answers["reader_projects"].values()), set(PROJECTS))
        triage = answers["triage"]
        self.assertLessEqual(set(triage["items"]), ids)
        for entry in (*triage["proposals"], *triage["urgent"]):
            self.assertLessEqual(set(entry["source_item_ids"]), set(triage["items"]))
        for proposal in triage["proposals"]:
            self.assertIn(proposal["project"], PROJECTS)
            self.assertIn(proposal["importance"], ("high", "medium"))


class DemoUiWiringTest(unittest.TestCase):
    """``wireline.py demo --ui`` hands the UI process the demo's paths; no server is started."""

    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("wireline_cli", REPO / "wireline.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wireline-demo-ui-test-")
        self.out = Path(self._tmp.name).resolve() / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def main(self, *argv: str, demo_code: int = 0) -> tuple[int, list]:
        calls: list = []

        def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, demo_code if len(calls) == 1 else 0)

        environ = dict(os.environ)
        with mock.patch.object(self.cli.subprocess, "run", run), \
                mock.patch.object(self.cli.shutil, "which", return_value="/usr/bin/uv"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            code = self.cli.main(["demo", "--out", str(self.out), *argv])
        self.assertEqual(dict(os.environ), environ)  # the demo's settings reach the child only
        return code, calls

    def test_ui_reads_and_writes_only_the_demo_output(self) -> None:
        code, calls = self.main("--ui", "--port", "9123")
        self.assertEqual(code, 0)
        (demo, _), (ui, kwargs) = calls
        self.assertEqual(demo[1:], [str(DEMO), "--out", str(self.out)])
        self.assertEqual(ui[-3:], ["python", "-m", "centre.serve"])
        env = kwargs["env"]
        self.assertEqual(env["INTEL_DB"], str(self.out / "wireline-demo.sqlite3"))
        self.assertEqual(env["WIKI_DIR"], str(self.out / "wiki"))
        self.assertEqual(env["CENTRE_PROJECTS_MAP"], str(self.out / "projects.json"))
        self.assertEqual(env["PROJECTS_ROOT"], str(self.out / "projects"))
        for key in ("INTEL_STATE_DIR", "PROJECTS_MAP", "PROJECTS_DIR", "PROJECT_HOSTS_CONFIG",
                    "CENTRE_DB", "CENTRE_PROFILE_PATH", "CENTRE_SOURCES_CONFIG"):
            self.assertTrue(Path(env[key]).is_relative_to(self.out), key)
        self.assertEqual(env["CENTRE_PORT"], "9123")
        self.assertEqual(env["CENTRE_BIND_EXTRA"], "")

    def test_default_port_sits_beside_the_ui_command(self) -> None:
        _, calls = self.main("--ui")
        self.assertEqual(calls[1][1]["env"]["CENTRE_PORT"], str(self.cli.DEMO_UI_PORT))
        self.assertNotEqual(self.cli.DEMO_UI_PORT, 8300)

    def test_failed_demo_or_no_ui_starts_no_server(self) -> None:
        code, calls = self.main("--ui", demo_code=1)
        self.assertEqual((code, len(calls)), (1, 1))
        self.assertEqual(len(self.main()[1]), 1)
        self.assertEqual(self.main("--port", "9123"), (2, []))


if __name__ == "__main__":
    unittest.main()
