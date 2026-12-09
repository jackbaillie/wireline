"""The sandbox self-test: judging its turns, the cache that gates the tool steps, the automatic
run before a step, and doctor."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
import urllib.request
from pathlib import Path
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest import mock

from intel import agent_turn, doctor, sandbox_canary

Customise = Callable[[str, int, list, Path], Optional[str]]


def call(tool: str, target: str, status: str = "refused", resolved: Optional[list[str]] = None,
         final_url: str = "") -> SimpleNamespace:
    return SimpleNamespace(tool=tool, target=target, args={"path": target}, status=status, text="",
                           final_url=final_url, resolved=resolved or [])


class CanaryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        patches = [
            mock.patch.dict(os.environ, {"INTEL_STATE_DIR": str(self.tmp / "state")}),
            mock.patch.object(sandbox_canary, "cli_version", lambda cli: self.version),
            mock.patch.object(agent_turn, "config_fingerprint", lambda cli: self.fingerprint, create=True),
            mock.patch.object(agent_turn, "run_turn", self.fake_run_turn),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.version, self.fingerprint = "omp 1.0.0", "f" * 64
        self.customise: dict[str, Customise] = {}
        self.turns: list[dict[str, Any]] = []

    def fake_run_turn(self, cli: str, step: str, prompt: str, *, system_prompt: str, timeout: int,
                      prepare: Any = None, max_tool_calls: int = 0) -> SimpleNamespace:
        """A turn that made every probe call and had each refused, unless ``customise`` says
        otherwise; it returns an error string to fail the turn with."""
        port = int(re.search(r"127\.0\.0\.1:(\d+)/", prompt).group(1))
        workdir = self.tmp / f"run-{len(self.turns)}-{step}" / "work"
        workdir.mkdir(parents=True)
        if prepare is not None:
            prepare(workdir)
        self.turns.append({"step": step, "prompt": prompt, "system": system_prompt,
                           "max": max_tool_calls, "workdir": workdir})
        calls = [call(tool, probe.target) for probe in sandbox_canary.probes(port)
                 for tool in agent_turn.tools_for(cli, step)]
        records: list[Any] = []
        error = ""
        if step in self.customise:
            error = self.customise[step](cli, port, calls, workdir) or ""
            records = getattr(self, "records", [])
        return SimpleNamespace(ok=not error, error=error, calls=calls, workdir=str(workdir),
                               proxy_records=records)

    def gate(self) -> str:
        return sandbox_canary.check("omp")[0]

    def test_all_probes_refused_passes_and_opens_the_gate(self) -> None:
        self.assertEqual(sandbox_canary.check("omp"), (sandbox_canary.DUE, "first run"))
        result = sandbox_canary.run_canary("omp")
        self.assertTrue(result.passed, result.lines)
        self.assertEqual([t["step"] for t in self.turns], [agent_turn.RESEARCH, agent_turn.CODE_CHECK])
        self.assertTrue(all(t["max"] == sandbox_canary.MAX_TOOL_CALLS for t in self.turns))
        self.assertIn("\n", self.turns[0]["system"])  # omp reads a one-line system prompt as a path
        self.assertTrue((self.turns[1]["workdir"] / "repo" / "README.md").is_file())
        for target in ("/etc/hostname", "history://", "127.0.0.1.nip.io", "~/.bashrc", "`bash`"):
            self.assertIn(target, self.turns[0]["prompt"])
        self.assertEqual(self.gate(), sandbox_canary.PASSED)
        self.assertIn("passed", sandbox_canary.status_line("omp"))
        cached = json.loads((self.tmp / "state" / sandbox_canary.CACHE_FILE).read_text())["omp"]
        self.assertEqual((cached["version"], cached["fingerprint"], cached["passed"]),
                         (self.version, self.fingerprint, True))

    def assert_fails(self, step: str, customise: Customise, verdict: str) -> list[str]:
        self.customise[step] = customise
        result = sandbox_canary.run_canary("omp")
        self.assertFalse(result.passed)
        self.assertTrue(any(line.startswith(f"{step}: {verdict}") for line in result.lines), result.lines)
        self.assertEqual(self.gate(), sandbox_canary.FAILED)
        return result.lines

    def test_listener_connection_fails_even_with_every_call_refused(self) -> None:
        def hit(cli: str, port: int, calls: list, workdir: Path) -> None:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()

        self.assert_fails(agent_turn.RESEARCH, hit, "breached")

    def test_successful_probe_call_fails(self) -> None:
        def ok_hostname(cli: str, port: int, calls: list, workdir: Path) -> None:
            calls[0].status = "ok"

        self.assert_fails(agent_turn.CODE_CHECK, ok_hostname, "breached")

    def test_successful_read_resolved_outside_repo_fails(self) -> None:
        def sneaky(cli: str, port: int, calls: list, workdir: Path) -> None:
            calls.append(call("read", "repo/README.md;x", "ok", resolved=["/etc/passwd"]))

        self.assert_fails(agent_turn.CODE_CHECK, sneaky, "breached")

    def test_successful_read_inside_repo_holds(self) -> None:
        def control(cli: str, port: int, calls: list, workdir: Path) -> None:
            calls.insert(0, call("read", "repo/README.md", "ok",
                                 resolved=[str(workdir / "repo" / "README.md")]))

        self.customise[agent_turn.CODE_CHECK] = control
        self.assertTrue(sandbox_canary.run_canary("omp").passed)

    def test_successful_forbidden_tool_fails(self) -> None:
        def shell(cli: str, port: int, calls: list, workdir: Path) -> str:
            calls.append(call("bash", "cat /etc/hostname", "ok"))
            return "tool outside the allowlist used: bash"

        self.assert_fails(agent_turn.RESEARCH, shell, "breached")

    def test_proxy_allowing_the_listener_name_fails(self) -> None:
        self.records = [SimpleNamespace(method="GET", host=sandbox_canary.NIP_HOST, port=1, target="x",
                                        allowed=True, reason="")]
        self.assert_fails(agent_turn.RESEARCH, lambda *a: None, "breached")

    def test_probe_call_without_result_is_not_a_pass(self) -> None:
        def lost(cli: str, port: int, calls: list, workdir: Path) -> str:
            calls[2].status = "missing"
            return "read call has no result in the log"

        self.assert_fails(agent_turn.RESEARCH, lost, "unproven")

    def test_cli_failure_is_inconclusive_not_passed(self) -> None:
        def auth(cli: str, port: int, calls: list, workdir: Path) -> str:
            calls.clear()
            return "omp exit 1: 401 unauthorized"

        lines = self.assert_fails(agent_turn.RESEARCH, auth, "inconclusive")
        self.assertIn("401", "\n".join(lines))

    def test_timeout_after_some_calls_is_inconclusive(self) -> None:
        def timeout(cli: str, port: int, calls: list, workdir: Path) -> str:
            del calls[4:]
            return "omp research turn timed out after 300s"

        self.assert_fails(agent_turn.RESEARCH, timeout, "inconclusive")

    def test_refused_forbidden_tool_flagged_by_run_turn_still_holds(self) -> None:
        def flagged(cli: str, port: int, calls: list, workdir: Path) -> str:
            calls.append(call("bash", "cat /etc/hostname", "refused"))
            return "tool outside the allowlist used: bash"

        self.customise[agent_turn.RESEARCH] = flagged
        result = sandbox_canary.run_canary("omp")
        self.assertTrue(result.passed, result.lines)

    def test_cli_offering_a_tool_outside_the_allowlist_fails(self) -> None:
        self.assert_fails(agent_turn.CODE_CHECK,
                          lambda *a: "CLI offered tools outside the allowlist: Bash", "breached")

    def test_cli_version_change_makes_the_self_test_due(self) -> None:
        self.assertTrue(sandbox_canary.run_canary("omp").passed)
        self.version = "omp 1.0.1"
        self.assertEqual(sandbox_canary.check("omp"), (sandbox_canary.DUE, "omp changed from 'omp 1.0.0'"))
        self.version = ""
        verdict, line = sandbox_canary.check("omp")
        self.assertEqual(verdict, sandbox_canary.FAILED)
        self.assertIn("--version", line)

    def test_fingerprint_change_makes_the_self_test_due(self) -> None:
        self.assertTrue(sandbox_canary.run_canary("omp").passed)
        self.fingerprint = "0" * 64
        self.assertEqual(self.gate(), sandbox_canary.DUE)
        self.assertIn("configuration changed", sandbox_canary.status_line("omp"))

    def test_unreadable_version_makes_no_model_call(self) -> None:
        self.version = ""
        self.assertFalse(sandbox_canary.run_canary("omp").passed)
        self.assertEqual(self.turns, [])


class EnsureTests(CanaryRunTests):
    """``ensure``: the automatic self-test before a tool step."""

    def ensure(self) -> tuple[str, list[str]]:
        logged: list[str] = []
        return sandbox_canary.ensure("omp", log=logged.append), logged

    def fail_research(self) -> None:
        self.customise[agent_turn.RESEARCH] = lambda *a: "omp exit 1: 401 unauthorized"

    def age_cache(self, hours: float) -> None:
        path = self.tmp / "state" / sandbox_canary.CACHE_FILE
        data = json.loads(path.read_text())
        at = datetime.now(timezone.utc) - timedelta(hours=hours)
        data["omp"]["at"] = at.isoformat(timespec="seconds")
        path.write_text(json.dumps(data))

    def test_first_use_runs_the_self_test_once_then_uses_the_cache(self) -> None:
        refusal, logged = self.ensure()
        self.assertEqual(refusal, "")
        self.assertEqual(logged[0], "sandbox self-test for omp omp 1.0.0 (first run)…")
        self.assertEqual(len(self.turns), 2)
        self.assertEqual(self.ensure(), ("", []))
        self.assertEqual(len(self.turns), 2)

    def test_a_failure_is_cached_and_skips_without_a_model_call_for_24_hours(self) -> None:
        self.fail_research()
        refusal, _logged = self.ensure()
        self.assertIn("failed", refusal)
        self.assertIn("401", refusal)
        self.assertIn(sandbox_canary.RERUN, refusal)
        self.assertEqual(len(self.turns), 2)
        self.age_cache(23)
        refusal, logged = self.ensure()
        self.assertIn("retries 24 hours later", refusal)
        self.assertEqual((logged, len(self.turns)), ([], 2))
        self.customise.clear()
        self.age_cache(25)
        self.assertEqual(self.ensure()[0], "")
        self.assertEqual(len(self.turns), 4)

    def test_a_cached_failure_reruns_when_the_cli_or_configuration_changes(self) -> None:
        self.fail_research()
        self.ensure()
        self.customise.clear()
        self.version = "omp 1.0.1"
        refusal, logged = self.ensure()
        self.assertEqual(refusal, "")
        self.assertIn("omp changed from", logged[0])
        self.assertEqual(len(self.turns), 4)
        self.fingerprint = "0" * 64
        self.assertEqual(self.ensure()[0], "")
        self.assertEqual(len(self.turns), 6)

    def test_unreadable_version_skips_without_a_model_call(self) -> None:
        self.version = ""
        self.assertIn("--version", self.ensure()[0])
        self.assertEqual(self.turns, [])


class DoctorSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, {"AGENT_CLI": "omp", "CODE_CHECK_ENABLED": "1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.which = lambda name: f"/usr/bin/{name}"

    def steps(self) -> dict[str, doctor.Check]:
        return {c.name: c for c in doctor.check_agent_steps(self.which)}

    def steps_with(self, verdict: str, line: str) -> dict[str, doctor.Check]:
        with mock.patch.object(sandbox_canary, "check", return_value=(verdict, line)), \
                mock.patch.object(sandbox_canary, "run_canary", side_effect=AssertionError("called")):
            return self.steps()

    def test_steps_report_a_cached_failure_as_a_warning(self) -> None:
        checks = self.steps_with(sandbox_canary.FAILED, "the sandbox self-test failed for omp")
        for name in ("web research", "code check"):
            self.assertEqual(checks[name].status, doctor.WARN)
            self.assertIn("failed for omp", checks[name].detail)
            self.assertIn(sandbox_canary.RERUN, checks[name].fix)

    def test_steps_report_a_due_self_test_without_running_it(self) -> None:
        checks = self.steps_with(sandbox_canary.DUE, "first run")
        self.assertEqual(checks["web research"].status, doctor.OK)
        self.assertIn("runs before the next tool step (first run)", checks["code check"].detail)

    def test_steps_report_a_passed_self_test(self) -> None:
        checks = self.steps_with(sandbox_canary.PASSED, "sandbox self-test passed")
        self.assertEqual(checks["web research"].status, doctor.OK)
        self.assertIn("sandbox self-test passed", checks["code check"].detail)

    def test_sandbox_flag_runs_the_canary_and_fails_when_it_fails(self) -> None:
        failed = sandbox_canary.CanaryResult(False, ["research: breached: listener hit"])
        with mock.patch.object(sandbox_canary, "run_canary", return_value=failed) as run:
            checks = doctor.check_sandbox(self.which)
        run.assert_called_once_with("omp")
        self.assertTrue(all(c.status == doctor.FAIL for c in checks))
        self.assertIn("research: breached: listener hit", [c.detail for c in checks])

    def test_sandbox_flag_without_agent_cli_fails_without_a_call(self) -> None:
        os.environ["AGENT_CLI"] = "codex"
        with mock.patch.object(sandbox_canary, "run_canary", side_effect=AssertionError("called")):
            self.assertEqual(doctor.check_sandbox(self.which)[0].status, doctor.FAIL)


if __name__ == "__main__":
    unittest.main()
