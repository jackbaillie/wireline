"""Tests for X search through Grok Bot: one webhook POST, then the result read from the results repo.

    PYTHONPATH=src python3 -m unittest tests.test_grok_bot
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from intel import grok_bot
from intel.store import ItemStore

ROOT = Path(__file__).resolve().parents[1]
GIT_ID = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]


def git(cwd, *args):
    subprocess.run(["git", *GIT_ID, *args], cwd=cwd, check=True, capture_output=True, text=True)


def results_repos(base: Path) -> tuple[Path, Path]:
    """A bare 'GitHub' origin, the agent's clone that pushes to it, and Wireline's clone."""
    origin, agent, local = base / "origin.git", base / "agent", base / "local"
    git(base, "init", "-q", "--bare", "-b", "main", str(origin))
    git(base, "clone", "-q", str(origin), str(agent))
    (agent / "README.md").write_text("results\n")
    git(agent, "add", "README.md")
    git(agent, "commit", "-q", "-m", "init")
    git(agent, "push", "-q", "origin", "HEAD:main")
    git(base, "clone", "-q", str(origin), str(local))
    return agent, local


def commit_result(agent: Path, request_id: str, result: dict) -> None:
    path = agent / "x-search" / f"{request_id}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result))
    git(agent, "add", ".")
    git(agent, "commit", "-q", "-m", f"x-search: {request_id}")
    git(agent, "push", "-q", "origin", "HEAD:main")


def result_for(request_id: str) -> dict:
    return {
        "request_id": request_id, "query": "sqlite sync", "summary": "Two posts.",
        "posts": [
            {"url": "https://x.com/alice/status/111", "author_handle": "alice",
             "posted_at": "2026-12-01T10:00:00Z", "excerpt": "We shipped SQLite sync."},
            {"url": "https://x.com/bob/status/222", "author_handle": "@bob",
             "posted_at": None, "excerpt": None},
            {"url": "https://example.com/not-a-post", "author_handle": "eve"},
        ],
        "notes": [],
    }


class FakeWebhook(BaseHTTPRequestHandler):
    calls: list = []
    status = 200
    reply = {"success": True, "runUuid": "run-1"}

    def do_POST(self):  # noqa: N802 - http.server API
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).calls.append({"auth": self.headers["Authorization"], "body": json.loads(body)})
        data = json.dumps(self.reply).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class SendTest(unittest.TestCase):
    def setUp(self):
        FakeWebhook.calls, FakeWebhook.status = [], 200
        FakeWebhook.reply = {"success": True, "runUuid": "run-1"}
        self.server = HTTPServer(("127.0.0.1", 0), FakeWebhook)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_one_authenticated_post_returns_run_id(self):
        body = grok_bot.build_body("x-search-1", " sqlite sync ", since_hours=24, max_posts=5)
        run = grok_bot.send(body, url=self.url, key="s3cret")
        self.assertEqual(run, "run-1")
        self.assertEqual(len(FakeWebhook.calls), 1)
        self.assertEqual(FakeWebhook.calls[0]["auth"], "Bearer s3cret")
        self.assertEqual(FakeWebhook.calls[0]["body"], {
            "request_id": "x-search-1", "kind": "x_search", "query": "sqlite sync",
            "since_hours": 24, "max_posts": 5})

    def test_refusal_is_not_retried_and_hides_the_key(self):
        FakeWebhook.status = 401
        with self.assertRaises(grok_bot.GrokBotError) as caught:
            grok_bot.send({"q": 1}, url=self.url, key="s3cret")
        self.assertIn("HTTP 401", str(caught.exception))
        self.assertNotIn("s3cret", str(caught.exception))
        self.assertEqual(len(FakeWebhook.calls), 1)
        self.assertFalse(caught.exception.may_have_started)

    def test_server_error_may_have_started_a_run(self):
        FakeWebhook.status = 502
        with self.assertRaises(grok_bot.GrokBotError) as caught:
            grok_bot.send({"q": 1}, url=self.url, key="k")
        self.assertTrue(caught.exception.may_have_started)
        self.assertEqual(len(FakeWebhook.calls), 1)

    def test_cli_names_the_request_before_sending_and_on_doubtful_failure(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import grok_x_search
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        with tempfile.TemporaryDirectory() as tmp:
            _, local = results_repos(Path(tmp))
            env = {"GROK_RESULTS_REPO": str(local), "GROK_RESULTS_BRANCH": ""}
            err = io.StringIO()
            failure = grok_bot.GrokBotError("webhook send failed: TimeoutError",
                                            may_have_started=True)
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(grok_bot, "send", side_effect=failure) as send, \
                    contextlib.redirect_stderr(err):
                self.assertEqual(grok_x_search.main(["sqlite sync"]), 1)
        send.assert_called_once()
        request_id = send.call_args.args[0]["request_id"]
        lines = err.getvalue().splitlines()
        self.assertEqual(lines[0], f"[grok] sending {request_id}")
        self.assertIn(f"--wait-only {request_id}", lines[-1])

    def test_unaccepted_run_raises(self):
        FakeWebhook.reply = {"success": False}
        with self.assertRaises(grok_bot.GrokBotError):
            grok_bot.send({"q": 1}, url=self.url, key="k")

    def test_missing_config_sends_nothing(self):
        with mock.patch.dict(os.environ, {"GROK_WEBHOOK_URL": "", "GROK_WEBHOOK_KEY": ""}):
            with self.assertRaises(grok_bot.GrokBotError):
                grok_bot.send({"q": 1})
        self.assertEqual(FakeWebhook.calls, [])

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            grok_bot.build_body("x-search-1", "  ")


class ResultTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.agent, self.local = results_repos(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_result_pushed_after_the_clone_is_found_and_validated(self):
        commit_result(self.agent, "x-search-1", result_for("x-search-1"))
        result = grok_bot.wait_for_result("x-search-1", repo=self.local, ref="main",
                                          timeout=0, sleep=lambda s: None)
        self.assertEqual([p["url"] for p in result["posts"]],
                         ["https://x.com/alice/status/111", "https://x.com/bob/status/222"])
        self.assertIn("1 post(s) without a valid x.com status URL dropped", result["notes"])

    def test_waits_until_the_result_lands(self):
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            commit_result(self.agent, "x-search-2", result_for("x-search-2"))

        result = grok_bot.wait_for_result("x-search-2", repo=self.local, ref="main",
                                          timeout=60, interval=1, sleep=sleep)
        self.assertEqual(sleeps, [1])
        self.assertEqual(result["request_id"], "x-search-2")

    def test_timeout_says_not_to_resend(self):
        clock = iter([0, 5, 11]).__next__
        with self.assertRaises(grok_bot.GrokBotError) as caught:
            grok_bot.wait_for_result("x-search-9", repo=self.local, ref="main", timeout=10,
                                     interval=5, sleep=lambda s: None, clock=clock)
        self.assertIn("--wait-only", str(caught.exception))

    def test_result_for_another_request_is_rejected(self):
        commit_result(self.agent, "x-search-3", result_for("x-search-other"))
        with self.assertRaises(grok_bot.GrokBotError):
            grok_bot.wait_for_result("x-search-3", repo=self.local, ref="main", timeout=0)

    def test_local_only_repo_is_read_from_its_branch(self):
        commit_result(self.agent, "x-search-4", result_for("x-search-4"))
        git(self.agent, "remote", "remove", "origin")
        result = grok_bot.fetch_result("x-search-4", repo=self.agent, ref="main")
        self.assertEqual(result["request_id"], "x-search-4")

    def test_ingest_stores_each_post_once(self):
        result = grok_bot.validate_result(result_for("x-search-5"), "x-search-5")
        store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        try:
            self.assertEqual(grok_bot.ingest_posts(store, result), 2)
            self.assertEqual(grok_bot.ingest_posts(store, result), 0)
            items = {it.url: it for it in store.list_items(source_kind="x_search", for_model=True)}
        finally:
            store.close()
        alice = items["https://x.com/alice/status/111"]
        self.assertEqual((alice.author, alice.title), ("@alice", "We shipped SQLite sync."))
        self.assertEqual(alice.published_at.isoformat(), "2026-12-01T10:00:00+00:00")
        self.assertEqual(items["https://x.com/bob/status/222"].title, "X post by @bob")

    def test_cli_wait_only_prints_posts_without_sending(self):
        commit_result(self.agent, "x-search-6", result_for("x-search-6"))
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import grok_x_search
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        out = io.StringIO()
        env = {"GROK_RESULTS_REPO": str(self.local), "GROK_RESULTS_BRANCH": "",
               "GROK_WEBHOOK_URL": "", "GROK_WEBHOOK_KEY": ""}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(grok_bot, "send") as send, contextlib.redirect_stdout(out):
            code = grok_x_search.main(["--wait-only", "x-search-6", "--wait", "0"])
        self.assertEqual(code, 0)
        send.assert_not_called()
        self.assertEqual(len(json.loads(out.getvalue())["posts"]), 2)

    def test_cli_refuses_to_send_without_a_results_repo(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import grok_x_search
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        env = {"GROK_RESULTS_REPO": "", "GROK_WEBHOOK_URL": "http://x", "GROK_WEBHOOK_KEY": "k"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(grok_bot, "send") as send, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(grok_x_search.main(["sqlite sync"]), 1)
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
