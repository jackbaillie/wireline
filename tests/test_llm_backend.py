"""Tests for the model backend (offline: fake urlopen and subprocess.run).

    PYTHONPATH=src python3 -m unittest tests.test_llm_backend -v
"""

import io
import json
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from intel import llm_backend
from intel.llm_backend import ProviderError, ProviderTruncationError

MODEL = "vendor/model-2026-01-01"
API_ENV = {"LLM_BACKEND": "api", "LLM_MODEL": MODEL, "LLM_API_KEY": "k"}


def _response(payload):
    body = io.BytesIO(json.dumps(payload).encode("utf-8"))
    cm = mock.MagicMock()
    cm.__enter__.return_value = body
    return cm


def _chat(content, *, usage=None, finish_reason="stop", provider=None):
    payload = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    if usage is not None:
        payload["usage"] = usage
    if provider is not None:
        payload["provider"] = provider
    return payload


def _messages(text, *, stop_reason="end_turn", usage=None):
    payload = {"type": "message", "content": [{"type": "text", "text": text}],
               "stop_reason": stop_reason}
    if usage is not None:
        payload["usage"] = usage
    return payload


class _Opener:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, request, timeout):
        self.calls.append((request, timeout))
        if isinstance(self.result, BaseException):
            raise self.result
        return _response(self.result)

    def body(self, index=0):
        return json.loads(self.calls[index][0].data.decode("utf-8"))


class _Run:
    def __init__(self, returncode=0, stdout="", stderr="", raises=None):
        self.result = SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
        self.raises = raises
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.result


class _EnvCase(unittest.TestCase):
    env: dict = {}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.usage_log = self.tmp / "usage.jsonl"
        patcher = mock.patch.dict(
            "os.environ", {**self.env, "LLM_USAGE_LOG": str(self.usage_log)}, clear=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def rows(self):
        if not self.usage_log.exists():
            return []
        return [json.loads(line) for line in self.usage_log.read_text().splitlines()]


class RoleTests(_EnvCase):
    def test_purpose_roles(self):
        for purpose in ("scorer", "condense", "scorer_eval"):
            self.assertEqual(llm_backend.role_for(purpose), "scoring")
        for purpose in ("brief", "selection", "triage", "newsletter", "calibration_review", "x"):
            self.assertEqual(llm_backend.role_for(purpose), "analysis")

    def test_scoring_defaults_to_the_analysis_settings(self):
        with mock.patch.dict("os.environ", {"LLM_BACKEND": "cli", "LLM_MODEL": "a"}):
            self.assertEqual(llm_backend.backend("scoring"), "cli")
            self.assertEqual(llm_backend.model("scoring"), "a")
            with mock.patch.dict("os.environ", {"SCORING_BACKEND": "API", "SCORING_MODEL": "s"}):
                self.assertEqual(llm_backend.backend("scoring"), "api")
                self.assertEqual(llm_backend.model("scoring"), "s")
                self.assertEqual(llm_backend.backend(), "cli")
                self.assertEqual(llm_backend.model(), "a")

    def test_each_purpose_uses_its_roles_model(self):
        env = {**API_ENV, "SCORING_MODEL": "vendor/cheap-2026-01-01"}
        opener = _Opener(_chat("ok"))
        with mock.patch.dict("os.environ", env):
            llm_backend.generate("s", "u", purpose="scorer", urlopen=opener)
            llm_backend.generate("s", "u", purpose="brief", urlopen=opener)
        self.assertEqual([opener.body(i)["model"] for i in range(2)],
                         ["vendor/cheap-2026-01-01", MODEL])
        self.assertEqual([r["role"] for r in self.rows()], ["scoring", "analysis"])

    def test_scoring_backend_can_differ(self):
        env = {**API_ENV, "SCORING_BACKEND": "cli", "LLM_CLI": "claude", "SCORING_MODEL": "haiku"}
        run, opener = _Run(stdout="scored"), _Opener(_chat("analysed"))
        with mock.patch.dict("os.environ", env):
            self.assertEqual(llm_backend.generate("s", "u", purpose="scorer", run=run,
                                                  urlopen=opener), "scored")
            self.assertEqual(llm_backend.complete("p", purpose="brief", run=run,
                                                  urlopen=opener), (True, "analysed", ""))
        self.assertEqual(run.calls[0][0][-2:], ["--model", "haiku"])
        self.assertEqual(len(opener.calls), 1)


class SelectionTests(_EnvCase):
    def test_api_is_the_default(self):
        self.assertEqual(llm_backend.backend(), "api")
        opener = _Opener(_chat("hello"))
        ok, _text, error = llm_backend.complete("p", purpose="t", urlopen=opener)
        self.assertFalse(ok)  # unconfigured api reports, never raises, and never calls out
        self.assertIn("LLM_MODEL", error)
        self.assertEqual(opener.calls, [])
        self.assertEqual(self.rows(), [])

    def test_cli_selected_by_env(self):
        run = _Run(stdout="answer\n")
        opener = _Opener(_chat("unused"))
        with mock.patch.dict("os.environ", {"LLM_BACKEND": "CLI", "LLM_CLI": "claude"}):
            result = llm_backend.complete("p", purpose="t", urlopen=opener, run=run)
        self.assertEqual(result, (True, "answer", ""))
        self.assertEqual(opener.calls, [])
        self.assertEqual(len(run.calls), 1)

    def test_unknown_backend_is_a_configuration_error(self):
        with mock.patch.dict("os.environ", {"LLM_BACKEND": "carrier-pigeon"}):
            ok, text, error = llm_backend.complete("p", purpose="t")
            self.assertIn("carrier-pigeon", llm_backend.configuration_error())
            with self.assertRaises(ProviderError) as caught:
                llm_backend.generate("s", "u", purpose="scorer")
        self.assertTrue(caught.exception.terminal)
        self.assertEqual((ok, text), (False, ""))
        self.assertIn("api, cli", error)
        with mock.patch.dict("os.environ", {"SCORING_BACKEND": "nope"}):
            self.assertIn("SCORING_BACKEND='nope'", llm_backend.configuration_error("scoring"))

    def test_configuration_error_cli_checks_path(self):
        with mock.patch.dict("os.environ", {"LLM_BACKEND": "cli", "LLM_CLI": "claude"}):
            self.assertIn("not found", llm_backend.configuration_error(which=lambda _n: None))
            self.assertEqual(llm_backend.configuration_error(which=lambda n: f"/bin/{n}"), "")

    def test_codex_runs_when_chosen_and_under_an_isolation_launcher(self):
        which = mock.Mock(return_value="/bin/x")
        with mock.patch.dict("os.environ", {"LLM_BACKEND": "cli", "LLM_CLI": "codex"}):
            self.assertEqual(llm_backend.configuration_error(which=which), "")
            which.assert_called_with("codex")
            with mock.patch.dict("os.environ", {"LLM_CLI_ISOLATION_COMMAND": "isolated-agent"}):
                self.assertEqual(llm_backend.configuration_error(which=which), "")
                which.assert_called_with("isolated-agent")


class ApiTests(_EnvCase):
    env = API_ENV

    def test_success_sends_chat_completion(self):
        opener = _Opener(_chat("  the brief  "))
        result = llm_backend.complete("task", purpose="brief", timeout=42, urlopen=opener)
        self.assertEqual(result, (True, "the brief", ""))
        request, timeout = opener.calls[0]
        self.assertEqual(timeout, 42)
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer k")
        body = opener.body()
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["messages"][0], {"role": "system",
                                               "content": llm_backend.SYSTEM_PROMPT})
        self.assertEqual(body["messages"][1], {"role": "user", "content": "task"})
        self.assertEqual(body["max_tokens"], llm_backend.MAX_TOKENS_BY_PURPOSE["brief"])
        self.assertNotIn("provider", body)
        self.assertNotIn("reasoning", body)

    def test_known_provider_bases_and_key_variables(self):
        cases = (
            ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions"),
            ("openai", "OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions"),
            ("gemini", "GEMINI_API_KEY",
             "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            ("anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/messages"),
        )
        for provider, key_env, url in cases:
            with self.subTest(provider=provider):
                payload = _messages("ok") if provider == "anthropic" else _chat("ok")
                opener = _Opener(payload)
                env = {"LLM_PROVIDER": provider, "LLM_API_KEY": "", key_env: f"{provider}-key"}
                with mock.patch.dict("os.environ", env):
                    self.assertEqual(llm_backend.complete("p", purpose="x", urlopen=opener),
                                     (True, "ok", ""))
                request = opener.calls[0][0]
                self.assertEqual(request.full_url, url)
                if provider == "anthropic":
                    self.assertEqual(request.get_header("X-api-key"), "anthropic-key")
                else:
                    self.assertEqual(request.get_header("Authorization"), f"Bearer {provider}-key")

    def test_openai_uses_max_completion_tokens(self):
        opener = _Opener(_chat("ok"))
        with mock.patch.dict("os.environ", {"LLM_PROVIDER": "openai"}):
            llm_backend.complete("p", purpose="brief", urlopen=opener)
        body = opener.body()
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["max_completion_tokens"], 16384)

    def test_api_base_override_and_keyless_custom_server(self):
        opener = _Opener(_chat("ok"))
        with mock.patch.dict("os.environ", {"LLM_API_BASE": "http://localhost:8080/v1/"}):
            llm_backend.complete("p", purpose="x", urlopen=opener)
        with mock.patch.dict("os.environ", {"LLM_PROVIDER": "custom", "LLM_API_KEY": "",
                                            "LLM_API_BASE": "http://localhost:11434/v1"}):
            self.assertTrue(llm_backend.complete("p", purpose="x", urlopen=opener)[0])
            with mock.patch.dict("os.environ", {"LLM_API_BASE": ""}):
                self.assertIn("needs LLM_API_BASE", llm_backend.configuration_error())
        self.assertEqual(opener.calls[0][0].full_url, "http://localhost:8080/v1/chat/completions")
        self.assertEqual(opener.calls[1][0].full_url, "http://localhost:11434/v1/chat/completions")
        self.assertIsNone(opener.calls[1][0].get_header("Authorization"))

    def test_configuration_errors(self):
        cases = (
            ({"LLM_API_KEY": ""}, "LLM_API_KEY (or OPENROUTER_API_KEY)"),
            ({"LLM_MODEL": ""}, "LLM_MODEL is not set"),
            ({"LLM_MODEL": "vendor/model-latest"}, "alias"),
            ({"LLM_PROVIDER": "acme"}, "openrouter, openai, anthropic, gemini, custom"),
        )
        for env, needle in cases:
            with self.subTest(env=env), mock.patch.dict("os.environ", env):
                opener = _Opener(_chat("ok"))
                ok, text, error = llm_backend.complete("p", purpose="x", urlopen=opener)
                self.assertEqual((ok, text), (False, ""))
                self.assertIn(needle, error)
                self.assertEqual(opener.calls, [])
        with mock.patch.dict("os.environ", {"LLM_MODEL": ""}):
            self.assertIn("SCORING_MODEL", llm_backend.configuration_error("scoring"))

    def test_http_error_classification(self):
        cases = ((401, True, "http 401"), (402, True, "out of credits"),
                 (429, False, "rate-limited"), (500, False, "http 500"))
        for code, terminal, needle in cases:
            with self.subTest(code=code):
                exc = urllib.error.HTTPError("http://x", code, "e", None, io.BytesIO(b"nope"))
                ok, text, error = llm_backend.complete("p", purpose="x", urlopen=_Opener(exc))
                self.assertEqual((ok, text), (False, ""))
                self.assertIn("terminal" if terminal else "transient", error)
                self.assertIn(needle, error.lower())
                self.assertIn("nope", error)
                exc = urllib.error.HTTPError("http://x", code, "e", None, io.BytesIO(b"nope"))
                with self.assertRaises(ProviderError) as caught:
                    llm_backend.generate("s", "u", purpose="scorer", urlopen=_Opener(exc))
                self.assertEqual(caught.exception.terminal, terminal)
                self.assertEqual(caught.exception.status, code)
        exc = urllib.error.HTTPError("http://x", 400, "e", None,
                                     io.BytesIO(b"Your credit balance is too low"))
        with self.assertRaises(ProviderError) as caught:
            llm_backend.generate("s", "u", purpose="scorer", urlopen=_Opener(exc))
        self.assertTrue(caught.exception.terminal)

    def test_timeout_and_unreachable_are_transient(self):
        for exc in (TimeoutError("timed out"), urllib.error.URLError(TimeoutError("t"))):
            with self.subTest(exc=type(exc).__name__):
                ok, text, error = llm_backend.complete(
                    "p", purpose="x", timeout=7, urlopen=_Opener(exc))
                self.assertEqual((ok, text), (False, ""))
                self.assertIn("timed out after 7s", error)
        with self.assertRaises(ProviderError) as caught:
            llm_backend.generate("s", "u", purpose="scorer",
                                 urlopen=_Opener(urllib.error.URLError("Name not known")))
        self.assertIn("unreachable", str(caught.exception))
        self.assertFalse(caught.exception.terminal)

    def test_every_call_is_metered_with_role_and_cost(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.002}
        llm_backend.complete("p", purpose="newsletter",
                             urlopen=_Opener(_chat("ok", usage=usage, provider="Upstream")))
        exc = urllib.error.HTTPError("http://x", 429, "e", None, io.BytesIO(b""))
        llm_backend.complete("p", purpose="scorer", urlopen=_Opener(exc))
        ok_row, failed_row = self.rows()
        self.assertEqual(
            {k: ok_row[k] for k in ("role", "purpose", "backend", "provider", "model", "billing",
                                    "ok", "prompt_tokens", "completion_tokens", "total_tokens",
                                    "cost", "served_by", "max_tokens")},
            {"role": "analysis", "purpose": "newsletter", "backend": "api",
             "provider": "openrouter", "model": MODEL, "billing": "api_key", "ok": True,
             "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.002,
             "served_by": "Upstream", "max_tokens": 16384},
        )
        self.assertIsInstance(ok_row["duration_s"], float)
        self.assertEqual((failed_row["role"], failed_row["ok"], failed_row["cost"]),
                         ("scoring", False, None))

    def test_anthropic_messages_api(self):
        image = self.tmp / "photo.png"
        image.write_bytes(b"\x89PNG")
        usage = {"input_tokens": 7, "cache_read_input_tokens": 3, "output_tokens": 2}
        opener = _Opener(_messages("seen", usage=usage))
        with mock.patch.dict("os.environ", {"LLM_PROVIDER": "anthropic"}):
            ok, text, _error = llm_backend.complete("look", purpose="brief", image=image,
                                                    system="sys", urlopen=opener)
            truncated = _Opener(_messages("part", stop_reason="max_tokens"))
            with self.assertRaises(ProviderTruncationError):
                llm_backend.generate("s", "u", purpose="scorer", urlopen=truncated)
        self.assertEqual((ok, text), (True, "seen"))
        request = opener.calls[0][0]
        self.assertEqual(request.get_header("Anthropic-version"), llm_backend.ANTHROPIC_VERSION)
        body = opener.body()
        self.assertEqual(body["system"], "sys")
        self.assertEqual(body["max_tokens"], 16384)
        content = body["messages"][0]["content"]
        self.assertEqual(content[0]["source"], {"type": "base64", "media_type": "image/png",
                                                "data": "iVBORw=="})
        self.assertEqual(content[1], {"type": "text", "text": "look"})
        row = self.rows()[0]
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"], row["cost"]),
                         (10, 2, None))

    def test_openrouter_options(self):
        opener = _Opener(_chat("ok"))
        prefs = {"data_collection": "deny", "sort": "price"}
        with mock.patch.dict("os.environ", {"OPENROUTER_PROVIDER_PREFS": json.dumps(prefs)}):
            llm_backend.generate("s", "u", purpose="condense", urlopen=opener)
            llm_backend.generate("s", "u", purpose="scorer", reasoning=False, urlopen=opener)
            llm_backend.generate("s", "u", purpose="scorer", urlopen=opener)
        self.assertEqual(opener.body(0)["provider"], prefs)
        self.assertEqual(opener.body(0)["reasoning"], {"enabled": False})
        self.assertEqual(opener.body(1)["reasoning"], {"enabled": False})
        self.assertNotIn("reasoning", opener.body(2))
        with mock.patch.dict("os.environ", {"OPENROUTER_PROVIDER_PREFS": "[1]"}):
            with self.assertRaises(ProviderError) as caught:
                llm_backend.generate("s", "u", purpose="scorer", urlopen=opener)
        self.assertIn("OPENROUTER_PROVIDER_PREFS", str(caught.exception))
        self.assertEqual(len(opener.calls), 3)
        other = _Opener(_chat("ok"))
        with mock.patch.dict("os.environ", {"LLM_PROVIDER": "openai",
                                            "OPENROUTER_PROVIDER_PREFS": json.dumps(prefs)}):
            llm_backend.generate("s", "u", purpose="condense", urlopen=other)
        self.assertNotIn("provider", other.body())
        self.assertNotIn("reasoning", other.body())

    def test_max_tokens_per_purpose_cap_and_override(self):
        opener = _Opener(_chat("ok"))
        llm_backend.complete("p", purpose="calibration_review", urlopen=opener)
        llm_backend.complete("p", purpose="brief", max_tokens=99, urlopen=opener)
        llm_backend.generate("s", "u", purpose="scorer", urlopen=opener)
        with mock.patch.dict("os.environ", {"LLM_MAX_TOKENS": "5000"}):
            llm_backend.complete("p", purpose="triage", urlopen=opener)
            llm_backend.generate("s", "u", purpose="scorer", urlopen=opener)
        with mock.patch.dict("os.environ", {"LLM_MAX_TOKENS": "lots"}), \
             self.assertLogs("intel.llm_backend", "WARNING"):
            self.assertEqual(llm_backend.max_tokens_for("triage"), 65536)
        sent = [opener.body(i)["max_tokens"] for i in range(5)]
        self.assertEqual(sent, [llm_backend.DEFAULT_MAX_TOKENS, 99, 6144, 5000, 5000])

    def test_truncation_empty_error_body_and_error_shaped_text_fail(self):
        cases = (
            (_chat("partial", finish_reason="length"), "truncated"),
            ({"choices": [{"message": {"content": "p"}, "native_finish_reason": "length"}]},
             "truncated"),
            (_chat("   "), "no output"),
            ({"error": {"message": "upstream down"}}, "upstream down"),
            (_chat("HTTP 401: invalidated oauth token"), "error as its final text"),
        )
        for payload, needle in cases:
            with self.subTest(needle=needle):
                ok, text, error = llm_backend.complete("p", purpose="x", urlopen=_Opener(payload))
                self.assertEqual((ok, text), (False, ""))
                self.assertIn(needle, error)
        with self.assertRaises(ProviderTruncationError) as caught:
            llm_backend.generate("s", "u", purpose="scorer",
                                 urlopen=_Opener(_chat("p", finish_reason="length")))
        self.assertTrue(caught.exception.terminal)
        self.assertIsInstance(caught.exception, ProviderError)
        with self.assertRaises(ProviderError) as caught:
            llm_backend.generate("s", "u", purpose="scorer", urlopen=_Opener(
                {"error": {"message": "Insufficient credits", "code": 402}}))
        self.assertTrue(caught.exception.terminal)
        self.assertEqual(caught.exception.status, 402)

    def test_truncated_reply_is_metered(self):
        usage = {"prompt_tokens": 3, "completion_tokens": 6144}
        llm_backend.complete("p", purpose="x",
                             urlopen=_Opener(_chat("p", usage=usage, finish_reason="length")))
        row = self.rows()[0]
        self.assertEqual((row["ok"], row["completion_tokens"]), (False, 6144))

    def test_meter_failure_never_breaks_the_call(self):
        with mock.patch.dict("os.environ", {"LLM_USAGE_LOG": str(self.tmp)}):  # a directory
            self.assertEqual(llm_backend.complete("p", purpose="x", urlopen=_Opener(_chat("ok"))),
                             (True, "ok", ""))

    def test_long_content_mentioning_errors_is_kept(self):
        text = "Error handling in the parser is the subject. " * 20
        ok, out, _error = llm_backend.complete("p", purpose="x", urlopen=_Opener(_chat(text)))
        self.assertTrue(ok)
        self.assertEqual(out, text.strip())

    def test_image_sent_as_data_url(self):
        image = self.tmp / "photo.png"
        image.write_bytes(b"\x89PNG")
        opener = _Opener(_chat("seen"))
        ok, _text, _error = llm_backend.complete("look", purpose="brief", image=image,
                                                 urlopen=opener)
        self.assertTrue(ok)
        content = opener.body()["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "look"})
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,iVBORw==")

    def test_unreadable_image_fails_without_calling(self):
        opener = _Opener(_chat("seen"))
        ok, _text, error = llm_backend.complete(
            "p", purpose="brief", image=self.tmp / "missing.jpg", urlopen=opener)
        self.assertFalse(ok)
        self.assertIn("image unreadable", error)
        self.assertEqual(opener.calls, [])


class CliTests(_EnvCase):
    env = {"LLM_BACKEND": "cli"}

    def _complete(self, env, run, **kwargs):
        with mock.patch.dict("os.environ", env):
            return llm_backend.complete("the task", purpose="x", run=run, **kwargs)

    def test_preset_argv_and_stdin(self):
        expected = {
            "claude": ["claude", "-p", "--safe-mode", "--tools", "", "--setting-sources", "",
                       "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                       "--disable-slash-commands", "--no-chrome", "--no-session-persistence"],
            "codex": ["codex", "--ask-for-approval", "never", "--no-daemon", "exec", "--sandbox",
                      "read-only", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                      "--skip-git-repo-check"],
            "omp": ["omp", "-p", "--no-tools", "--no-session", "--no-extensions", "--no-skills",
                    "--no-rules", "--no-context-files", "--no-lsp", "--no-pty", "--offline",
                    "--no-judge", "--no-spotlight"],
            "pi": ["pi", "-p", "--no-tools", "--no-session", "--no-extensions", "--no-skills",
                   "--no-prompt-templates", "--no-context-files", "--no-approve", "--offline"],
        }
        for name, argv in expected.items():
            with self.subTest(preset=name):
                run = _Run(stdout="out\n")
                self.assertEqual(self._complete({"LLM_CLI": name}, run, timeout=9),
                                 (True, "out", ""))
                called, kwargs = run.calls[0]
                self.assertEqual(called, argv)
                self.assertTrue(kwargs["input"].endswith("\n\nthe task"))
                self.assertTrue(kwargs["input"].startswith(llm_backend.SYSTEM_PROMPT))
                self.assertEqual(kwargs["timeout"], 9)
                self.assertNotIn("shell", kwargs)
                self.assertTrue(kwargs["capture_output"])

    def test_model_flags(self):
        for name, tail in (("claude", ["--model", "m-1"]), ("codex", ["--model", "m-1"]),
                           ("omp", ["--model=m-1"]), ("pi", ["--model", "m-1"])):
            with self.subTest(preset=name):
                run = _Run(stdout="out")
                self._complete({"LLM_CLI": name, "LLM_MODEL": "m-1"}, run)
                self.assertEqual(run.calls[0][0][-len(tail):], tail)
        self.assertEqual(self.rows()[0]["model"], "m-1")

    def test_isolation_launcher_and_custom_command(self):
        run = _Run(stdout="custom")
        env = {"LLM_CLI": "claude", "LLM_CLI_COMMAND": "my-agent --mode 'one shot'",
               "LLM_MODEL": "ignored", "LLM_CLI_ISOLATION_COMMAND": "isolated --policy 'p q'"}
        self.assertEqual(self._complete(env, run, system=""), (True, "custom", ""))
        argv, kwargs = run.calls[0]
        self.assertEqual(argv, ["isolated", "--policy", "p q", "my-agent", "--mode", "one shot"])
        self.assertEqual(kwargs["input"], "the task")
        row = self.rows()[0]
        self.assertEqual((row["provider"], row["model"], row["billing"]),
                         ("custom", None, "subscription"))

    AMBIENT = {
        "HOME": "/real/home",
        "PATH": "/agent/bin:/usr/bin",
        "USER": "me",
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "",
        "OPENROUTER_API_KEY": "scorer-key",
        "LLM_API_KEY": "api-key",
        "TELEGRAM_BOT_TOKEN": "bot-token",
        "SSH_AUTH_SOCK": "/agent.sock",
        "LD_PRELOAD": "/ambient.so",
        "HTTPS_PROXY": "http://proxy:3128",
        "CODEX_HOME": "/real/home/.codex",
        "CLAUDE_CONFIG_DIR": "/real/home/.claude",
        "PI_CODING_AGENT_DIR": "/real/home/.omp",
        "XDG_CONFIG_HOME": "/real/config",
    }

    def test_login_mode_keeps_the_real_home_and_passes_no_secrets(self):
        base = {"HOME": "/real/home", "PATH": "/agent/bin:/usr/bin", "USER": "me",
                "HTTPS_PROXY": "http://proxy:3128", "XDG_CONFIG_HOME": "/real/config"}
        cases = (("claude", {"CLAUDE_CONFIG_DIR": "/real/home/.claude"}),
                 ("codex", {"CODEX_HOME": "/real/home/.codex"}),
                 ("omp", {"PI_CODING_AGENT_DIR": "/real/home/.omp"}),
                 ("pi", {"PI_CODING_AGENT_DIR": "/real/home/.omp"}))
        for name, config in cases:
            with self.subTest(preset=name):
                run = _Run(stdout="ok")
                self.assertEqual(self._complete({**self.AMBIENT, "LLM_CLI": name}, run),
                                 (True, "ok", ""))
                argv, kwargs = run.calls[0]
                self.assertEqual(kwargs["env"], {**base, **config})
                self.assertNotIn("--bare", argv)
                self.assertEqual(self.rows()[-1]["billing"], "subscription")

    def test_key_mode_uses_the_key_and_a_disposable_home(self):
        cases = (("claude", "ANTHROPIC_API_KEY", ["--bare"]), ("codex", "OPENAI_API_KEY", []),
                 ("omp", "OPENAI_API_KEY", []), ("pi", "OPENAI_API_KEY", []))
        for name, key_env, extra in cases:
            with self.subTest(preset=name):
                run = _Run(stdout="ok")
                env = {**self.AMBIENT, "LLM_CLI": name, key_env: "the-key"}
                self.assertEqual(self._complete(env, run), (True, "ok", ""))
                argv, kwargs = run.calls[0]
                home = Path(kwargs["cwd"]).with_name("home")
                self.assertEqual(kwargs["env"], {"PATH": self.AMBIENT["PATH"], "HOME": str(home),
                                                 "HTTPS_PROXY": "http://proxy:3128",
                                                 key_env: "the-key"})
                self.assertFalse(home.exists())
                self.assertEqual(argv[len(llm_backend.CLI_PRESETS[name].argv):], extra)
                self.assertEqual(self.rows()[-1]["billing"], "api_key")

    def test_missing_or_unknown_cli_is_a_configuration_error(self):
        for env, needle in (({}, "LLM_CLI"), ({"LLM_CLI": "nope"}, "claude, codex, omp"),
                            ({"LLM_CLI_COMMAND": "'unclosed"}, "not a valid command"),
                            ({"LLM_CLI_COMMAND": "''"}, "has no executable"),
                            ({"LLM_CLI": "codex", "LLM_CLI_ISOLATION_COMMAND": "'unclosed"},
                             "LLM_CLI_ISOLATION_COMMAND is not a valid command"),
                            ({"LLM_CLI": "codex", "LLM_CLI_ISOLATION_COMMAND": "''"},
                             "LLM_CLI_ISOLATION_COMMAND has no executable")):
            with self.subTest(env=env):
                run = _Run(stdout="x")
                ok, _text, error = self._complete(env, run)
                self.assertFalse(ok)
                self.assertIn(needle, error)
                self.assertEqual(run.calls, [])

    def test_nonzero_exit_reports_stderr(self):
        run = _Run(returncode=2, stdout="", stderr="warming up\nError: not logged in\n")
        ok, text, error = self._complete({"LLM_CLI": "claude"}, run)
        self.assertEqual((ok, text), (False, ""))
        self.assertEqual(error, "claude -p exit 2: Error: not logged in")
        self.assertFalse(self.rows()[0]["ok"])

    def test_empty_and_error_shaped_output_fail(self):
        for stdout, needle in (("  \n", "produced no output"),
                               ("API call failed after 3 retries", "error as its final text")):
            with self.subTest(stdout=stdout):
                ok, text, error = self._complete({"LLM_CLI": "omp"}, _Run(stdout=stdout))
                self.assertEqual((ok, text), (False, ""))
                self.assertIn(needle, error)

    def test_timeout_and_launch_failure(self):
        expired = subprocess.TimeoutExpired(["claude"], 5, output="the task")
        ok, _text, error = self._complete({"LLM_CLI": "claude"}, _Run(raises=expired), timeout=5)
        self.assertFalse(ok)
        self.assertEqual(error, "claude -p timed out after 5s (transient; retries next run)")
        ok, _text, error = self._complete({"LLM_CLI": "claude"},
                                          _Run(raises=FileNotFoundError("claude")))
        self.assertFalse(ok)
        self.assertIn("failed to run: FileNotFoundError", error)

    def test_generate_raises_for_cli_failures(self):
        with mock.patch.dict("os.environ", {"LLM_CLI": "claude"}):
            with self.assertRaises(ProviderError) as caught:
                llm_backend.generate("s", "u", purpose="scorer", run=_Run(returncode=1))
        self.assertIn("claude -p exit 1", str(caught.exception))

    def test_image_args_for_presets_that_take_images(self):
        image = self.tmp / "p.jpg"
        image.write_bytes(b"jpg")
        for name, tail in (("codex", ["--image", str(image.resolve())]),
                           ("omp", [f"@{image.resolve()}"]), ("pi", [f"@{image.resolve()}"])):
            with self.subTest(preset=name):
                run = _Run(stdout="seen")
                self.assertEqual(self._complete({"LLM_CLI": name}, run, image=image),
                                 (True, "seen", ""))
                self.assertEqual(run.calls[0][0][-len(tail):], tail)

    def test_image_rejected_where_unsupported(self):
        for env in ({"LLM_CLI": "claude"}, {"LLM_CLI_COMMAND": "my-agent"}):
            with self.subTest(env=env):
                run = _Run(stdout="seen")
                ok, _text, error = self._complete(env, run, image=self.tmp / "p.jpg")
                self.assertFalse(ok)
                self.assertIn("takes no image input", error)
                self.assertEqual(run.calls, [])

    def test_runs_from_an_empty_temporary_directory(self):
        run = _Run(stdout="ok")

        def checked_run(argv, **kwargs):
            self.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
            return run(argv, **kwargs)

        self._complete({"LLM_CLI": "claude"}, checked_run)
        cwd = run.calls[0][1]["cwd"]
        self.assertTrue(Path(cwd).parent.name.startswith("llm-cli-"))
        self.assertFalse(Path(cwd).exists())


class AgentErrorShapeTests(unittest.TestCase):
    """A model or CLI can print its OWN failure as final text and still exit 0."""

    def test_error_shapes_rejected(self):
        for bad in (
            "API call failed after 3 retries: [Errno 32] Broken pipe",
            "Error: connection reset",
            "Rate limit exceeded, try again later",
            "HTTP 401: Encountered invalidated oauth token for user, failing request",
            "HTTP 401: Your authentication token has been invalidated. Please try signing in again.",
            "401 Unauthorized",
            "Unauthorized: credential rejected by provider",
            "HTTP 402: insufficient credit",
        ):
            self.assertTrue(llm_backend.looks_like_agent_error(bad), bad)

    def test_real_content_passes(self):
        for good in (
            "**TL;DR** — the item says X.\n- detail",
            "API call failed stories: a postmortem of resilient clients. " * 10,
            "HTTP 401 responses spiked across the fleet after the rotation. " * 10,
            "Unauthorized access to the bridge cost $2M.\n- detail",
        ):
            self.assertFalse(llm_backend.looks_like_agent_error(good), good[:40])


if __name__ == "__main__":
    unittest.main()
