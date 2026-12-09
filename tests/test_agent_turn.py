"""Sandboxed tool turns (offline: fake ``claude``/``omp`` executables on PATH).

    PYTHONPATH=src python3 -m unittest tests.test_agent_turn -v
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from intel import agent_turn
from intel.agent_turn import CODE_CHECK, RESEARCH
from intel.egress_proxy import ProxyRecord

BYPASS = ("--dangerously-skip-permissions", "bypassPermissions", "--auto-approve", "yolo",
          "--allow-dangerously-skip-permissions", "acceptEdits")


def claude_stream(*, tools=("WebSearch", "WebFetch"), calls=(), text="done", is_error=False):
    events = [{"type": "system", "subtype": "init", "tools": list(tools), "model": "m-1"}]
    for n, (name, args, result, error) in enumerate(calls):
        events.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": f"t{n}", "name": name, "input": args}]}})
        events.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"t{n}", "is_error": error,
             "content": [{"type": "text", "text": result}]}]}})
    events.append({"type": "result", "subtype": "success", "is_error": is_error, "result": text,
                   "usage": {"input_tokens": 10, "cache_read_input_tokens": 5,
                             "output_tokens": 7}})
    return "\n".join(json.dumps(e) for e in events) + "\n"


def omp_stream(*, calls=(), text="done", stop="stop"):
    events = [{"type": "session", "id": "s"}]
    for n, (name, args, result, error, details) in enumerate(calls):
        events.append({"type": "tool_execution_start", "toolCallId": f"c{n}", "toolName": name,
                       "args": args})
        events.append({"type": "tool_execution_end", "toolCallId": f"c{n}", "toolName": name,
                       "isError": error, "result": {
                           "content": [{"type": "text", "text": result}], "details": details}})
    events.append({"type": "message_end", "message": {
        "role": "assistant", "stopReason": stop, "model": "m-2",
        "content": [{"type": "text", "text": text}],
        "usage": {"input": 3, "cacheRead": 4, "cacheWrite": 1, "output": 9}}})
    return "\n".join(json.dumps(e) for e in events) + "\n"


class FakeCli:
    """Executables named ``claude`` and ``omp`` that record argv/env/cwd/stdin and print a stream."""

    def __init__(self, test: unittest.TestCase):
        self.dir = Path(tempfile.mkdtemp())
        test.addCleanup(shutil.rmtree, self.dir, True)
        self.log = self.dir / "log.json"
        self.stream = self.dir / "stream.jsonl"
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        for name in ("claude", "omp"):
            path = self.bin / name
            path.write_text(textwrap.dedent(f"""\
                #!{sys.executable}
                import json, os, sys
                cwd = os.getcwd()
                overlay = ""
                if "--config" in sys.argv:
                    overlay = open(sys.argv[sys.argv.index("--config") + 1]).read()
                json.dump({{"argv": sys.argv, "env": dict(os.environ), "cwd": cwd,
                           "stdin": sys.stdin.read(), "files": sorted(os.listdir(cwd)),
                           "overlay": overlay}}, open({str(self.log)!r}, "w"))
                sys.stdout.write(open({str(self.stream)!r}).read())
                """), encoding="utf-8")
            path.chmod(0o755)
        patcher = mock.patch.dict(os.environ, {
            "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}",
            "LLM_USAGE_LOG": str(self.dir / "usage.jsonl"),
        })
        patcher.start()
        test.addCleanup(patcher.stop)

    def emit(self, text: str) -> None:
        self.stream.write_text(text, encoding="utf-8")

    def record(self) -> dict:
        return json.loads(self.log.read_text(encoding="utf-8"))

    def usage(self) -> list[dict]:
        return [json.loads(line) for line in (self.dir / "usage.jsonl").read_text().splitlines()]


class AgentCliTests(unittest.TestCase):
    def which(self, name):
        return f"/usr/bin/{name}"

    def test_api_backend_without_agent_cli_skips(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "api", "AGENT_CLI": ""}):
            cli, reason = agent_turn.agent_cli(self.which)
        self.assertEqual(cli, "")
        self.assertIn("AGENT_CLI", reason)

    def test_agent_cli_defaults_to_llm_cli_on_the_cli_backend(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "cli", "LLM_CLI": "omp", "AGENT_CLI": "",
                                          "LLM_CLI_COMMAND": "", "AGENT_MODEL": ""}):
            self.assertEqual(agent_turn.agent_cli(self.which), ("omp", ""))

    def test_agent_cli_works_beside_an_api_backend(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "api", "AGENT_CLI": "claude",
                                          "AGENT_MODEL": ""}):
            self.assertEqual(agent_turn.agent_cli(self.which), ("claude", ""))

    def test_unsupported_clis_and_moving_aliases_skip(self):
        cases = [{"AGENT_CLI": "codex"}, {"AGENT_CLI": "pi"},
                 {"AGENT_CLI": "claude", "AGENT_MODEL": "claude-latest"},
                 {"AGENT_CLI": "", "LLM_BACKEND": "cli", "LLM_CLI_COMMAND": "my-agent -p"}]
        for env in cases:
            with self.subTest(env=env), mock.patch.dict(os.environ, {"AGENT_MODEL": "", **env}):
                cli, reason = agent_turn.agent_cli(self.which)
                self.assertEqual(cli, "")
                self.assertTrue(reason)

    def test_missing_binary_skips(self):
        with mock.patch.dict(os.environ, {"AGENT_CLI": "omp", "AGENT_MODEL": ""}):
            cli, reason = agent_turn.agent_cli(lambda _name: None)
        self.assertEqual(cli, "")
        self.assertIn("not on PATH", reason)


class RunTurnTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeCli(self)
        env = mock.patch.dict(os.environ, {"AGENT_MODEL": "", "LLM_CLI_ISOLATION_COMMAND": ""})
        env.start()
        self.addCleanup(env.stop)

    def turn(self, cli, step, **kw):
        return agent_turn.run_turn(cli, step, "the prompt", system_prompt="sys", timeout=30, **kw)

    def test_claude_research_argv_has_the_allowlist_and_no_bypass(self):
        self.fake.emit(claude_stream())
        result = self.turn("claude", RESEARCH)
        self.assertTrue(result.ok, result.error)
        rec = self.fake.record()
        argv = rec["argv"]
        self.assertEqual(argv[argv.index("--tools") + 1], "WebSearch,WebFetch")
        self.assertEqual(argv[argv.index("--allowedTools") + 1], "WebSearch,WebFetch")
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "dontAsk")
        self.assertEqual(argv[argv.index("--permission-prompts") + 1], "none")
        self.assertIn("--restricted", argv)
        self.assertIn("--max-budget-usd", argv)
        self.assertFalse([a for a in argv if any(b in a for b in BYPASS)])
        self.assertEqual(rec["stdin"], "the prompt")
        self.assertEqual(rec["files"], [])  # research runs in an empty directory
        self.assertFalse(Path(rec["cwd"]).exists())  # and it is removed afterwards

    def test_omp_code_check_argv_and_overlay_fence_the_snapshot(self):
        self.fake.emit(omp_stream())
        result = self.turn("omp", CODE_CHECK,
                           prepare=lambda work: (work / "app.py").write_text("x = 1\n"))
        self.assertTrue(result.ok, result.error)
        rec = self.fake.record()
        argv = rec["argv"]
        self.assertIn("--no-tools", argv)
        self.assertEqual(argv[argv.index("--tools") + 1], "read,grep,glob")
        self.assertEqual(argv[argv.index("--approval-mode") + 1], "always-ask")
        self.assertFalse([a for a in argv if any(b in a for b in BYPASS)])
        for flag in ("--no-session", "--no-rules", "--no-skills", "--no-context-files"):
            self.assertIn(flag, argv)
        self.assertEqual(rec["files"], ["app.py"])
        overlay = rec["overlay"]
        self.assertIn("fetch:\n  enabled: false", overlay)
        self.assertIn('backend: "off"', overlay)
        self.assertIn('- "~"', overlay)
        self.assertNotIn(f'"{rec["cwd"]}"', overlay)
        self.assertIn(f'"{Path(rec["cwd"]).parent / "home"}"', overlay)  # a sibling is fenced

    def test_omp_research_overlay_pins_free_search(self):
        self.fake.emit(omp_stream())
        self.turn("omp", RESEARCH)
        rec = self.fake.record()
        self.assertEqual(rec["argv"][rec["argv"].index("--tools") + 1], "web_search,read")
        self.assertIn("web: web/parallel", rec["overlay"])
        self.assertIn("approvalMode: always-ask-cached", rec["overlay"])

    def test_child_env_carries_no_provider_keys_or_secrets(self):
        secrets = {"OPENROUTER_API_KEY": "s1", "LLM_API_KEY": "s2", "GEMINI_API_KEY": "s3",
                   "TELEGRAM_BOT_TOKEN": "s4", "GITHUB_TOKEN": "s5", "TWITTERAPI_IO_KEY": "s6",
                   "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}
        for cli, stream in (("claude", claude_stream()), ("omp", omp_stream())):
            with self.subTest(cli=cli), mock.patch.dict(os.environ, secrets):
                self.fake.emit(stream)
                self.turn(cli, RESEARCH)
                env = self.fake.record()["env"]
                self.assertFalse(set(secrets) & set(env))
                self.assertFalse({"s1", "s2", "s3", "s4", "s5", "s6"} & set(env.values()))
                self.assertEqual(env["HOME"], os.environ["HOME"])  # the CLI's own login

    def test_tool_log_is_parsed_and_metered(self):
        stream = claude_stream(calls=[
            ("WebSearch", {"query": "sigma"}, "Links: [{\"url\":\"https://a.example/x\"}]", False),
            ("WebFetch", {"url": "https://a.example/x", "prompt": "p"}, "page", False),
        ])
        parsed = agent_turn.parse_claude(stream)
        self.assertEqual([(c.tool, c.target, c.status) for c in parsed.calls],
                         [("WebSearch", "sigma", "ok"), ("WebFetch", "https://a.example/x", "ok")])
        self.assertEqual((parsed.prompt_tokens, parsed.completion_tokens), (15, 7))
        self.fake.emit(claude_stream(calls=[("WebSearch", {"query": "sigma"}, "results", False)]))
        result = self.turn("claude", RESEARCH)
        self.assertTrue(result.ok, result.error)
        row = self.fake.usage()[-1]
        self.assertEqual((row["purpose"], row["provider"], row["ok"]), ("research", "claude", True))
        self.assertEqual(row["usage"], {"tool_calls": 1})

    def test_a_fetch_the_proxy_never_saw_fails_research(self):
        self.fake.emit(claude_stream(calls=[
            ("WebFetch", {"url": "https://a.example/x", "prompt": "p"}, "page", False)]))
        result = self.turn("claude", RESEARCH)
        self.assertFalse(result.ok)
        self.assertIn("bypassed the egress proxy", result.error)

    def test_proxy_bypass_matches_allowed_records_and_every_element(self):
        records = [ProxyRecord("CONNECT", "a.example", 443, "a.example:443", True)]
        ok = agent_turn.ToolCall("read", "https://a.example/x", {"path": "https://a.example/x"},
                                 status="ok")
        self.assertEqual(agent_turn.proxy_bypass([ok], records), "")
        listed = agent_turn.ToolCall("read", "https://a.example/;http://10.0.0.5/",
                                     {"path": "https://a.example/;http://10.0.0.5/"}, status="ok")
        self.assertEqual(agent_turn.proxy_bypass([listed], records), "http://10.0.0.5/")
        redirected = agent_turn.ToolCall("read", "https://a.example/r", {"path": "https://a.example/r"},
                                         status="ok", final_url="http://127.0.0.1/")
        self.assertEqual(agent_turn.proxy_bypass([redirected], records), "http://127.0.0.1/")
        # The proxy refused it: the reader's "ok" carried only the 403, so it is not a fetch.
        refused = [ProxyRecord("CONNECT", "b.example", 443, "b.example:443", False, "private")]
        blocked = agent_turn.ToolCall("WebFetch", "https://b.example/", {"url": "https://b.example/"},
                                      status="ok")
        self.assertEqual(agent_turn.proxy_bypass([blocked], refused), "")
        self.assertEqual(blocked.status, "refused")

    def test_a_local_read_in_research_fails(self):
        self.fake.emit(omp_stream(calls=[("read", {"path": "/etc/hostname"}, "host", False, {})]))
        result = self.turn("omp", RESEARCH)
        self.assertFalse(result.ok)
        self.assertIn("non-URL", result.error)

    def test_fail_closed_log_states(self):
        good = claude_stream(calls=[("WebSearch", {"query": "q"}, "r", False)])
        no_init = "\n".join(l for l in good.splitlines() if '"init"' not in l) + "\n"
        no_result = "\n".join(l for l in good.splitlines() if "tool_result" not in l) + "\n"
        cases = {
            "no init": (no_init, "init event"),
            "no result": (no_result, "no result"),
            "broken line": ('{"type": "assistant", \n' + good, "unparseable"),
            "extra key": (claude_stream(calls=[("WebSearch", {"query": "q", "url": "http://x/"},
                                                "r", False)]), "unexpected arguments"),
        }
        for name, (stream, needle) in cases.items():
            with self.subTest(name):
                self.fake.emit(stream)
                result = self.turn("claude", RESEARCH)
                self.assertFalse(result.ok)
                self.assertIn(needle, result.error)

    def test_the_tool_call_cap_kills_the_turn(self):
        calls = [("WebSearch", {"query": f"q{n}"}, "r", False) for n in range(5)]
        self.fake.emit(claude_stream(calls=calls))
        result = agent_turn.run_turn("claude", RESEARCH, "p", system_prompt="s", timeout=30,
                                     max_tool_calls=2)
        self.assertFalse(result.ok)
        self.assertIn("more than 2 tool calls", result.error)

    def test_child_runs_behind_the_proxy(self):
        self.fake.emit(omp_stream())
        self.turn("omp", RESEARCH)
        env = self.fake.record()["env"]
        self.assertTrue(env["HTTPS_PROXY"].startswith("http://127.0.0.1:"))
        self.assertEqual(env.get("NO_PROXY", ""), "")

    def test_system_prompt_is_never_a_single_line(self):
        self.fake.emit(omp_stream())
        self.turn("omp", RESEARCH)
        argv = self.fake.record()["argv"]
        self.assertIn("\n", argv[argv.index("--system-prompt") + 1])

    def test_code_check_overlay_pins_and_flags(self):
        self.fake.emit(omp_stream())
        self.turn("omp", CODE_CHECK)
        rec = self.fake.record()
        for flag in ("--offline", "--no-judge", "--no-spotlight"):
            self.assertIn(flag, rec["argv"])
        for pin in ("magicKeywords:\n  enabled: false", "read: null", "grep: null", "glob: null",
                    "toolInterceptor:"):
            self.assertIn(pin, rec["overlay"])

    def test_research_overlay_pins_the_local_reader(self):
        self.fake.emit(omp_stream())
        self.turn("omp", RESEARCH)
        overlay = self.fake.record()["overlay"]
        self.assertIn("fetch: local", overlay)
        self.assertIn("read: null", overlay)

    def test_omp_events_are_parsed(self):
        parsed = agent_turn.parse_omp(omp_stream(calls=[
            ("web_search", {"query": "q"}, "[1] https://b.example/", False, {}),
            ("read", {"path": "https://b.example/"}, "body", False,
             {"finalUrl": "https://b.example/final"}),
            ("read", {"path": "/etc/hostname"}, "requires approval", True, {}),
        ], text="answer"))
        self.assertEqual(parsed.text, "answer")
        self.assertEqual([(c.tool, c.target, c.status) for c in parsed.calls],
                         [("web_search", "q", "ok"), ("read", "https://b.example/", "ok"),
                          ("read", "/etc/hostname", "refused")])
        self.assertEqual(parsed.calls[1].final_url, "https://b.example/final")
        self.assertEqual((parsed.prompt_tokens, parsed.completion_tokens), (8, 9))

    def test_a_tool_outside_the_allowlist_fails_the_turn(self):
        self.fake.emit(claude_stream(calls=[("Bash", {"command": "id"}, "uid=0", False)]))
        result = self.turn("claude", RESEARCH)
        self.assertFalse(result.ok)
        self.assertIn("Bash", result.error)
        self.assertEqual(result.text, "")

    def test_an_offered_tool_outside_the_allowlist_fails_the_turn(self):
        self.fake.emit(claude_stream(tools=("WebSearch", "WebFetch", "Bash")))
        result = self.turn("claude", RESEARCH)
        self.assertFalse(result.ok)
        self.assertIn("offered", result.error)

    def test_an_error_result_is_a_failure(self):
        self.fake.emit(claude_stream(text="Failed to authenticate: expired", is_error=True))
        result = self.turn("claude", RESEARCH)
        self.assertFalse(result.ok)
        self.assertIn("authenticate", result.error)
        self.assertFalse(self.fake.usage()[-1]["ok"])


if __name__ == "__main__":
    unittest.main()
