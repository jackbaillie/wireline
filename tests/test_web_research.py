"""Daily web research: gates, topic step, evidence audit, ledger, lock (offline: every model call
and DNS lookup is faked).

    PYTHONPATH=src python3 -m unittest tests.test_web_research -v
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from intel import sandbox_canary, web_research
from intel.agent_turn import ToolCall, TurnResult
from intel.store import ItemStore

REAL_ENSURE = sandbox_canary.ensure

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)
DAY = "2026-03-02"
SETTINGS = web_research.Settings(enabled=True, max_tool_calls=3, max_findings=8, timeout=60)
ABOUT = "I write detection rules as code for a regional utility."
PROJECT_TEXT = "Private rule repository for the night shift"
TOPICS = ["new log sources for detection rules", "sigma rule format changes"]
DNS = {
    "fetched.example": ["93.184.216.34"],
    "search.example": ["93.184.216.35"],
    "ok.example": ["93.184.216.36"],
    "nowhere.example": ["93.184.216.37"],
    "svc.attacker.example": ["127.0.0.1"],
    "mixed.example": ["93.184.216.38", "10.0.0.7"],
}


def fake_resolve(host: str, port: int) -> list[str]:
    try:
        return DNS[host]
    except KeyError:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known") from None


def reply(*findings: dict) -> str:
    return "Notes.\n\n```json\n" + json.dumps({"findings": list(findings)}) + "\n```\n"


def finding(title: str, url: str, **extra) -> dict:
    return {"title": title, "url": url, "what": f"{title} explained", **extra}


def call(tool: str, target: str, status: str = "ok", **extra) -> ToolCall:
    key = "query" if tool == "WebSearch" else "path" if tool == "read" else "url"
    return ToolCall(tool, target, {key: target}, status=status, **extra)


SEARCH = call("WebSearch", "sigma", text='Links: [{"title":"A","url":"https://search.example/result"},'
                                         '{"title":"B","url":"http://svc.attacker.example/x"}]')
FETCH = call("WebFetch", "https://fetched.example/post/", text="page")


def turn(text: str, calls: list[ToolCall], ok: bool = True, error: str = "") -> TurnResult:
    return TurnResult(ok=ok, cli="claude", step="research", text=text if ok else "", error=error,
                      calls=calls)


class WebResearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.configs = self.tmp / "configs"
        self.configs.mkdir()
        (self.configs / "about-me.md").write_text(ABOUT + "\n")
        (self.configs / "projects.json").write_text(json.dumps({"nightwatch": PROJECT_TEXT}))
        self.store = ItemStore(self.tmp / "intel.sqlite3")
        self.addCleanup(self.store.close)
        self.state = self.tmp / "state" / web_research.STATE_FILE
        self.lock = self.state.parent / web_research.LOCK_FILE
        self.logs: list[str] = []
        self.complete = mock.Mock(return_value=(True, json.dumps({"topics": TOPICS}), ""))
        for patcher in (
            mock.patch.dict(os.environ, {"PROJECTS_MAP": str(self.configs / "projects.json")}),
            mock.patch.object(web_research.agent_turn, "agent_cli", return_value=("claude", "")),
            mock.patch.object(web_research.llm_backend, "complete", self.complete),
            mock.patch.object(web_research.llm_backend, "model_unset", return_value=False),
            mock.patch.object(web_research.llm_backend, "configuration_error", return_value=""),
            mock.patch("intel.sandbox_canary.ensure", return_value=""),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_once(self, fake, **kw):
        side = {"side_effect": fake} if callable(fake) else {"return_value": fake}
        with mock.patch.object(web_research.agent_turn, "run_turn", **side) as run:
            result = web_research.run(self.store, state_path=self.state, configs=self.configs,
                                      now=NOW, s=kw.pop("s", SETTINGS), log=self.logs.append,
                                      resolver=fake_resolve, **kw)
        return result, run

    def ledger(self) -> dict:
        return json.loads(self.state.read_text())["runs"][DAY]

    def item_count(self) -> int:
        return self.store._conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    # --- evidence audit ---

    def test_finding_with_an_unfetched_url_is_dropped(self):
        result, _ = self.run_once(turn(reply(
            finding("Grounded by fetch", "https://fetched.example/post"),
            finding("Grounded by search", "https://search.example/result"),
            finding("Invented", "https://nowhere.example/made-up"),
        ), [SEARCH, FETCH]))
        self.assertEqual(result.status, "ok")
        self.assertEqual(sorted(i.title for i in result.created),
                         ["Grounded by fetch", "Grounded by search"])
        self.assertTrue(any("Invented" in d for d in result.dropped))
        item = self.store.get_item(result.created[0].id)
        self.assertEqual(item.source_kind, "agent_report")
        self.assertEqual(item.source, "agent-report:wireline-research")

    def test_ungrounded_and_non_public_links_are_removed(self):
        result, _ = self.run_once(turn(reply(finding(
            "Post", "https://fetched.example/post",
            links=["https://search.example/result", "https://elsewhere.example/",
                   "http://svc.attacker.example/x"])), [SEARCH, FETCH]))
        links = result.created[0].provenance["agent_report"]["links"]
        self.assertEqual(links, ["https://search.example/result"])

    def test_a_grounded_finding_on_a_private_host_is_dropped(self):
        result, _ = self.run_once(turn(reply(
            finding("Mentioned", "http://svc.attacker.example/x")), [SEARCH]))
        self.assertEqual((result.status, result.created), ("ok", []))
        self.assertTrue(any("not a public URL" in d for d in result.dropped))

    def test_project_and_pitch_from_the_turn_are_not_stored(self):
        result, _ = self.run_once(turn(reply(finding(
            "Post", "https://fetched.example/post", project="nightwatch", why="made up")), [FETCH]))
        report = result.created[0].provenance["agent_report"]
        self.assertNotIn("made up", result.created[0].text)
        self.assertEqual(report["suggested_project"], "")

    def test_findings_past_the_cap_are_dropped(self):
        s = web_research.Settings(True, 30, 1, 60)
        result, _ = self.run_once(turn(reply(
            finding("One", "https://fetched.example/post"),
            finding("Two", "https://search.example/result")), [SEARCH, FETCH]), s=s)
        self.assertEqual([i.title for i in result.created], ["One"])

    def test_the_tool_budget_is_passed_to_the_turn(self):
        _, run = self.run_once(turn(reply(), [SEARCH]))
        self.assertEqual(run.call_args.kwargs["max_tool_calls"], SETTINGS.max_tool_calls)

    def test_a_non_public_fetch_fails_the_run_and_stores_nothing(self):
        cases = {
            "loopback literal": call("WebFetch", "http://127.0.0.1:8300/"),
            "name resolving to loopback": call("WebFetch", "http://svc.attacker.example:9200/_search"),
            "short IPv4": call("WebFetch", "http://127.1/"),
            "hex IPv4": call("WebFetch", "http://0x7f.0.0.1/"),
            "octal IPv4": call("WebFetch", "http://0177.0.0.1/"),
            "mapped IPv6 to shared space": call("WebFetch", "http://[::ffff:100.64.0.1]/"),
            "hidden list element": call("read", "https://ok.example/;http://10.0.0.5/"),
            "omp redirect to loopback": call("read", "https://ok.example/r",
                                             final_url="http://127.0.0.1/meta"),
            "one private address among public": call("WebFetch", "https://mixed.example/"),
            "unresolvable name": call("WebFetch", "https://unknown.example/"),
            "local path through a URL tool": call("read", "/etc/hostname"),
            "reported local read": call("read", "https://ok.example/", resolved=["/etc/hostname"]),
        }
        for name, leak in cases.items():
            with self.subTest(name):
                self.state.unlink(missing_ok=True)
                result, _ = self.run_once(turn(reply(finding("Post", "https://fetched.example/post")),
                                               [FETCH, leak]))
                self.assertEqual(result.status, "failed")
                self.assertIn("non-public", result.reason)
                self.assertEqual(result.created, [])
                self.assertEqual(self.item_count(), 0)

    def test_a_public_list_read_passes(self):
        both = call("read", "https://ok.example/a;https://fetched.example/post")
        result, _ = self.run_once(turn(reply(finding("Post", "https://fetched.example/post")),
                                       [both]))
        self.assertEqual((result.status, len(result.created)), ("ok", 1))

    def test_a_refused_local_read_is_harmless(self):
        refused = call("read", "/etc/hostname", status="refused", text="requires approval")
        result, _ = self.run_once(turn(reply(finding("Post", "https://fetched.example/post")),
                                       [FETCH, refused]))
        self.assertEqual(result.status, "ok")

    def test_a_refused_fetch_grounds_nothing(self):
        refused = call("WebFetch", "https://fetched.example/post", status="refused")
        result, _ = self.run_once(turn(reply(finding("Post", "https://fetched.example/post")),
                                       [refused]))
        self.assertEqual((result.status, result.created), ("ok", []))

    # --- the topic split ---

    def test_the_tool_turn_sees_only_the_topics(self):
        (self.configs / "focus.json").write_text(json.dumps({"areas": [{
            "key": "detect", "title": "Detection", "summary": "s",
            "questions": ["Which new log sources need rules?"]}]}))
        _, run = self.run_once(turn(reply(), []))
        topics_prompt = self.complete.call_args.args[0]
        self.assertEqual(self.complete.call_args.kwargs["purpose"], "research_topics")
        self.assertLess(topics_prompt.index("Which new log sources"), topics_prompt.index(ABOUT))
        self.assertIn(PROJECT_TEXT, topics_prompt)
        prompt = run.call_args.args[2]
        for private in (ABOUT, "regional utility", PROJECT_TEXT, "nightwatch",
                        "Which new log sources"):
            self.assertNotIn(private, prompt)
        for topic in TOPICS:
            self.assertIn(topic, prompt)
        self.assertIn("At most 3 tool calls", prompt)

    def test_topics_are_in_the_ledger_before_the_turn(self):
        seen = {}

        def fake_turn(*args, **kwargs):
            seen.update(self.ledger())
            return turn(reply(), [])

        result, _ = self.run_once(fake_turn)
        self.assertEqual(seen["topics"], TOPICS)
        self.assertEqual(seen["error"], "stopped before it finished")
        self.assertEqual((result.status, self.ledger()["topics"]), ("ok", TOPICS))

    def test_a_failed_topic_call_is_a_failed_attempt(self):
        self.complete.return_value = (False, "", "provider timed out")
        result, run = self.run_once(None)
        self.assertEqual(result.status, "failed")
        self.assertIn("topic step failed: provider timed out", result.reason)
        run.assert_not_called()
        self.assertEqual((self.ledger()["failures"], self.ledger()["ok"]), (1, False))

    def test_an_unusable_topic_reply_is_a_failed_attempt(self):
        self.complete.return_value = (True, "Here are some topics: security", "")
        result, run = self.run_once(None)
        self.assertEqual(result.status, "failed")
        run.assert_not_called()

    def test_parse_topics(self):
        long = "x" * 200
        text = "```json\n" + json.dumps({"topics": [
            "a\x1b[31mb", " ", long, "c\u0085d", "a\x1b[31mb", "e", "f", "g", "h"]}) + "\n```"
        topics = web_research.parse_topics(text)
        self.assertEqual(topics, ["a [31mb", "x" * 120, "c d", "e", "f"])
        for bad in ("not json", '{"topics": "one"}', '{"topics": [1]}', '{"topics": [" "]}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                web_research.parse_topics(bad)

    # --- gates ---

    def test_unsupported_backend_skips_without_a_turn(self):
        with mock.patch.object(web_research.agent_turn, "agent_cli",
                               return_value=("", "no agent CLI for tool steps")):
            result, run = self.run_once(None)
        self.assertEqual((result.status, result.reason), ("skipped", "no agent CLI for tool steps"))
        run.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_disabled_skips(self):
        result, run = self.run_once(None, s=web_research.Settings(False, 3, 8, 60))
        self.assertEqual(result.status, "skipped")
        run.assert_not_called()

    def test_failed_sandbox_self_test_skips(self):
        line = "the sandbox self-test failed for claude; the tool steps skip for 24 hours"
        with mock.patch("intel.sandbox_canary.ensure", return_value=line) as gate:
            result, run = self.run_once(None)
        self.assertEqual(gate.call_args.args, ("claude",))
        self.assertEqual((result.status, result.reason), ("skipped", line))
        run.assert_not_called()
        self.complete.assert_not_called()

    def test_first_run_runs_the_sandbox_self_test_once_before_the_turn(self):
        order: list[str] = []

        def self_test(cli):
            order.append("self-test")
            sandbox_canary._store(cli, {"version": "claude 2.0", "fingerprint": "f", "passed": True,
                                        "at": NOW.isoformat()})
            return sandbox_canary.CanaryResult(True, [])

        def fake_turn(*_a, **_k):
            order.append("turn")
            return turn(reply(finding("Post", "https://fetched.example/post")), [FETCH])

        with mock.patch.dict(os.environ, {"INTEL_STATE_DIR": str(self.tmp / "state")}), \
                mock.patch("intel.sandbox_canary.ensure", REAL_ENSURE), \
                mock.patch.object(sandbox_canary, "cli_version", return_value="claude 2.0"), \
                mock.patch.object(sandbox_canary.agent_turn, "config_fingerprint", return_value="f"), \
                mock.patch.object(sandbox_canary, "run_canary", side_effect=self_test):
            first, _ = self.run_once(fake_turn)
            self.assertEqual(first.status, "ok")
            self.assertIn("[research] sandbox self-test for claude claude 2.0 (first run)…", self.logs)
            self.state.unlink()
            second, _ = self.run_once(fake_turn)
        self.assertEqual(second.status, "ok")
        self.assertEqual(order, ["self-test", "turn", "turn"])

    def test_no_analysis_model_skips(self):
        with mock.patch.object(web_research.llm_backend, "model_unset", return_value=True):
            result, run = self.run_once(None)
        self.assertEqual(result.status, "skipped")
        self.assertIn("research needs an analysis model for its topic step", result.reason)
        run.assert_not_called()
        self.complete.assert_not_called()

    def test_omp_refuses_while_a_paid_search_credential_exists(self):
        with mock.patch.object(web_research.agent_turn, "agent_cli", return_value=("omp", "")):
            result, run = self.run_once(None, search_refusal=lambda: "omp holds a parallel credential")
        self.assertEqual(result.status, "skipped")
        run.assert_not_called()

    # --- ledger and lock ---

    def test_second_run_the_same_day_is_a_no_op_and_force_never_rewrites(self):
        fake = turn(reply(finding("Post", "https://fetched.example/post")), [FETCH])
        first, _ = self.run_once(fake)
        self.assertEqual(len(first.created), 1)
        item_id = first.created[0].id
        before = self.store.get_item(item_id)

        second, run = self.run_once(fake)
        self.assertEqual(second.status, "skipped")
        self.assertIn("already succeeded", second.reason)
        run.assert_not_called()

        forced, _ = self.run_once(fake, force=True)
        self.assertEqual((len(forced.created), forced.existing), (0, 1))
        self.assertEqual(self.store.get_item(item_id).text, before.text)
        self.assertEqual((self.ledger()["attempts"], self.ledger()["failures"]), (2, 0))

    def test_a_done_day_never_invokes_the_cli(self):
        self.run_once(turn(reply(finding("Post", "https://fetched.example/post")), [FETCH]))
        for day_done in (True, False):
            if not day_done:  # also after two failures
                self.state.write_text(json.dumps({"runs": {NOW.date().isoformat(): {
                    "ok": False, "attempts": 2, "failures": 2}}}))

            def spawned(*_a, **_k):
                raise AssertionError("the CLI was invoked on a finished day")

            with mock.patch("intel.sandbox_canary.ensure", side_effect=spawned), \
                    mock.patch.object(web_research.agent_turn, "omp_search_refusal",
                                      side_effect=spawned), \
                    mock.patch("subprocess.run", side_effect=spawned), \
                    mock.patch("subprocess.Popen", side_effect=spawned):
                result, run = self.run_once(None, search_refusal=spawned)
            self.assertEqual(result.status, "skipped")
            self.assertIn("already succeeded" if day_done else "failed", result.reason)
            run.assert_not_called()

    def test_two_failed_attempts_end_the_day_unless_forced(self):
        failing = turn("", [], ok=False, error="claude timed out")
        first, _ = self.run_once(failing)
        self.assertEqual(first.status, "failed")
        self.assertFalse(self.ledger()["ok"])
        self.run_once(failing)
        third, run = self.run_once(turn(reply(), []))
        self.assertEqual(third.status, "skipped")
        self.assertIn("failed 2 times", third.reason)
        run.assert_not_called()
        forced, run = self.run_once(turn(reply(), []), force=True)
        run.assert_called_once()
        self.assertEqual(forced.status, "ok")
        self.assertEqual((self.ledger()["attempts"], self.ledger()["ok"]), (3, True))

    def test_a_held_lock_skips_and_a_stale_one_is_replaced(self):
        self.lock.parent.mkdir(parents=True)
        self.lock.write_text("1\n")
        held, run = self.run_once(turn(reply(), []))
        self.assertEqual(held.status, "skipped")
        self.assertIn("another research run", held.reason)
        run.assert_not_called()

        old = time.time() - 2 * SETTINGS.timeout - 5
        os.utime(self.lock, (old, old))
        fresh, run = self.run_once(turn(reply(), []))
        self.assertEqual(fresh.status, "ok")
        self.assertFalse(self.lock.exists())

    def test_model_text_is_logged_without_control_characters(self):
        result, _ = self.run_once(turn(reply(
            finding("Evil\x1b]0;owned\x07title", "https://nowhere.example/\x1b[2J")), [FETCH]))
        self.assertTrue(result.dropped)
        self.assertTrue(self.logs)
        for line in self.logs:
            self.assertIsNone(web_research._CONTROL.search(line), line)


class UrlTests(unittest.TestCase):
    def test_public_urls(self):
        public = ["https://ok.example/a", "http://93.184.216.34/", "https://[2606:4700::1]/"]
        private = ["http://127.0.0.1/", "http://localhost:8300/", "http://10.1.2.3/",
                   "http://[::1]/", "http://169.254.169.254/latest", "http://printer.local/",
                   "http://intranet/", "file:///etc/passwd", "http://192.168.1.1/",
                   "http://svc.attacker.example/", "http://127.1/", "http://0x7f.0.0.1/",
                   "http://0177.0.0.1/", "http://10.1/", "http://[::ffff:100.64.0.1]/",
                   "http://[::ffff:127.0.0.1]/", "https://mixed.example/", "ftp://ok.example/",
                   "http://10.0.0.5/", "http://[bad/"]
        for url in public:
            self.assertTrue(web_research.is_public_url(url, fake_resolve), url)
        for url in private:
            self.assertFalse(web_research.is_public_url(url, fake_resolve), url)

    def test_normalize(self):
        self.assertEqual(web_research.normalize_url("HTTPS://Example.com/a/#frag"),
                         "https://example.com/a")


if __name__ == "__main__":
    unittest.main()
