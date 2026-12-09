"""Direct-child project discovery and safe local/SSH Wireline-list delivery contracts."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from intel import delivery_lock, project_delivery, project_list_text as list_text
from intel.project_delivery import (
    ProjectDeliveryError,
    ProjectListChanged,
    ProjectTarget,
    append_project_todo,
    apply_project_list_review,
    discover_project_targets,
    mark_project_entry_done,
    read_project_list,
    target_by_key,
    target_for_project,
    withdraw_project_todo_entry,
)

# Exact bytes a missing or empty docs/WIRELINE.md starts with once delivery creates it.
CREATED_LIST = (
    "# Wireline list\n\nEntries are delivered by Wireline for review; "
    "the repo\u2019s own work lives in docs/TODO.md.\n\n## Inbox\n\n"
)


class FakeRun:
    def __init__(self, *responses: object):
        self.responses = list(responses)
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, args: list[str], **kwargs: object) -> object:
        self.calls.append((args, kwargs))
        if not self.responses:
            raise AssertionError("unexpected SSH call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def completed(stdout: str, *, returncode: int = 0, stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class ProjectDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.local_root = self.temp / "projects"
        self.local_root.mkdir()
        self.config = self.temp / "project-hosts.json"
        self.write_config()

    def write_config(
        self,
        *,
        root: str = "/opt/projects",
        canonical: dict[str, str] | None = None,
        excluded: list[str] | None = None,
    ) -> None:
        self.config.write_text(
            json.dumps(
                {
                    "hosts": {
                        "workstation": {"ssh_target": "workstation", "root": root},
                    },
                    "canonical_hosts": canonical
                    if canonical is not None
                    else {
                        "inspector": "workstation",
                        "lantern": "workstation",
                        "studio": "workstation",
                    },
                    "excluded_repos": excluded if excluded is not None else ["postcard"],
                }
            ),
            encoding="utf-8",
        )

    def repo(self, name: str, *, git_file: bool = False) -> Path:
        repo = self.local_root / name
        repo.mkdir()
        if git_file:
            (repo / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
        else:
            (repo / ".git").mkdir()
        return repo

    def test_homelab_uses_its_canonical_identity_without_a_directory_alias(self):
        self.config.write_text(json.dumps({
            "hosts": {}, "canonical_hosts": {"homelab": "workstation"}, "excluded_repos": [],
        }), encoding="utf-8")
        self.repo("homelab")
        with mock.patch.object(project_delivery, "LOCAL_HOST", "workstation"):
            discovery = discover_project_targets(self.local_root, self.config, run=FakeRun())
            self.assertEqual(
                [(t.key, t.name, t.directory) for t in discovery.targets],
                [("workstation:homelab", "homelab", "homelab")],
            )
            marker = "<!-- inbox-result:canonical -->"
            result = append_project_todo(
                discovery.targets[0], f"- [ ] Canonical\n  {marker}", marker
            )
        self.assertTrue(result.wrote)
        todo = self.local_root / "homelab" / "docs" / "WIRELINE.md"
        self.assertIn(marker, todo.read_text(encoding="utf-8"))
        self.assertEqual(result.receipt, f"file:workstation:{todo.resolve()}#{marker}")

    def test_local_directory_map_discovers_and_delivers_through_renamed_checkout(self):
        self.config.write_text(json.dumps({
            "hosts": {}, "canonical_hosts": {}, "excluded_repos": [],
            "directories": {"tooling": "tooling-checkout"},
        }), encoding="utf-8")
        self.repo("tooling-checkout")
        self.repo("tooling")  # the logical name is not this host's checkout directory
        with mock.patch.object(project_delivery, "LOCAL_HOST", "workstation"):
            discovery = discover_project_targets(self.local_root, self.config, run=FakeRun())
            self.assertEqual(
                [(t.key, t.name, t.directory) for t in discovery.targets],
                [("workstation:tooling", "tooling", "tooling-checkout")],
            )
            marker = "<!-- inbox-result:mapped -->"
            result = append_project_todo(
                discovery.targets[0], f"- [ ] Mapped\n  {marker}", marker
            )
        self.assertTrue(result.wrote)
        todo = self.local_root / "tooling-checkout" / "docs" / "WIRELINE.md"
        self.assertIn(marker, todo.read_text(encoding="utf-8"))
        self.assertFalse((self.local_root / "tooling" / "docs").exists())
        self.assertEqual(result.receipt, f"file:workstation:{todo.resolve()}#{marker}")

    def test_directory_map_is_validated(self):
        for directories in ({"tooling": "../x"}, {"a": "a"}, {"a": "d", "b": "d"}, ["x"]):
            with self.subTest(directories=directories):
                self.config.write_text(json.dumps({
                    "hosts": {}, "canonical_hosts": {}, "excluded_repos": [],
                    "directories": directories,
                }), encoding="utf-8")
                with self.assertRaises(ProjectDeliveryError):
                    project_delivery.load_host_config(self.config)

    def test_discovers_local_git_directory_and_file_but_not_plain_or_retired_repos(
        self,
    ):
        self.repo("git-directory")
        self.repo("git-file", git_file=True)
        self.repo("postcard")
        (self.local_root / "plain-directory").mkdir()
        remote = FakeRun(completed('{"ok":true,"repos":[]}'))

        discovery = discover_project_targets(self.local_root, self.config, run=remote)

        self.assertEqual(
            [(target.key, target.name, target.host) for target in discovery.targets],
            [
                ("server:git-directory", "git-directory", "server"),
                ("server:git-file", "git-file", "server"),
            ],
        )
        self.assertEqual(discovery.errors, {})

    def test_example_config_excludes_listed_repositories(self):
        example = Path(__file__).resolve().parents[1] / "configs" / "project-hosts.example.json"
        for name in ("scratch", "alpha", "wireline"):
            self.repo(name)
        remote = FakeRun(completed('{"ok":true,"repos":[]}'))
        with mock.patch.object(project_delivery, "LOCAL_HOST", "workstation"):
            discovery = discover_project_targets(self.local_root, example, run=remote)

        self.assertEqual(discovery.errors, {})
        self.assertEqual(
            [target.key for target in discovery.targets],
            ["workstation:alpha", "workstation:wireline"],
        )

    def test_discovers_remote_repos_with_fixed_noninteractive_ssh(self):
        remote = FakeRun(
            completed('{"ok":true,"repos":["inspector","lantern","studio"]}')
        )

        discovery = discover_project_targets(self.local_root, self.config, run=remote)

        self.assertEqual(
            [target.key for target in discovery.targets],
            ["workstation:inspector", "workstation:lantern", "workstation:studio"],
        )
        args, kwargs = remote.calls[0]
        self.assertEqual(args[-3:], ["workstation", "python3", "-"])
        self.assertIn("BatchMode=yes", args)
        self.assertIn("ClearAllForwardings=yes", args)
        self.assertNotIn("/opt/projects", args)
        self.assertEqual(kwargs["timeout"], 15)
        self.assertIn("base64.b64decode", str(kwargs["input"]))

    def test_remote_host_failure_keeps_local_targets_and_records_host_error(self):
        self.repo("wireline")
        remote = FakeRun(completed("", returncode=255, stderr="connection refused"))

        discovery = discover_project_targets(self.local_root, self.config, run=remote)

        self.assertEqual([target.key for target in discovery.targets], ["server:wireline"])
        self.assertIn("connection refused", discovery.errors["workstation"])

    def test_canonical_projects_resolve_only_to_workstation_when_names_exist_on_both_hosts(
        self,
    ):
        self.repo("studio")
        self.repo("wireline")
        remote = FakeRun(
            completed(
                '{"ok":true,"repos":["studio","lantern","inspector","postcard"]}'
            )
        )

        discovery = discover_project_targets(self.local_root, self.config, run=remote)

        studio = target_for_project(discovery.targets, "studio")
        self.assertIsNotNone(studio)
        assert studio is not None
        self.assertEqual(studio.key, "workstation:studio")
        self.assertEqual(
            [target.key for target in discovery.targets],
            [
                "workstation:inspector",
                "workstation:lantern",
                "workstation:studio",
                "server:wireline",
            ],
        )
        self.assertIsNone(target_for_project(discovery.targets, "postcard"))

    def test_canonical_project_does_not_fall_back_to_noncanonical_host(self):
        self.repo("studio")
        remote = FakeRun(completed('{"ok":true,"repos":[]}'))

        discovery = discover_project_targets(self.local_root, self.config, run=remote)

        self.assertIsNone(target_for_project(discovery.targets, "studio"))

    def test_invalid_keys_and_config_are_refused(self):
        target = ProjectTarget("server:wireline", "wireline", "server", self.local_root)
        for key in ("wireline", "server:../wireline", "server:foo:bar", "-bad:wireline"):
            with self.subTest(key=key):
                self.assertIsNone(target_by_key((target,), key))
        self.assertIs(target_by_key((target,), "server:wireline"), target)
        self.assertIsNone(target_for_project((target,), "../wireline"))

        self.write_config(root="relative/projects")
        discovery = discover_project_targets(
            self.local_root, self.config, run=FakeRun()
        )
        self.assertEqual(discovery.targets, ())
        self.assertIn("config", discovery.errors)

        self.config.write_text("not JSON", encoding="utf-8")
        malformed = discover_project_targets(
            self.local_root, self.config, run=FakeRun()
        )
        self.assertEqual(malformed.targets, ())
        self.assertIn("JSON", malformed.errors["config"])

    def test_local_append_is_atomic_idempotent_and_host_receipted(self):
        repo = self.repo("wireline")
        todo = repo / "docs" / "WIRELINE.md"
        todo.parent.mkdir()
        todo.write_text("# TODO\n\n## Existing\n\n- [ ] Keep this\n", encoding="utf-8")
        target = ProjectTarget("server:wireline", "wireline", "server", self.local_root)
        marker = "<!-- inbox-result:one -->"
        entry = f"- [ ] Review the saved item\n  {marker}"

        first = append_project_todo(target, entry, marker)
        after_first = todo.read_bytes()
        second = append_project_todo(target, entry, marker)

        self.assertTrue(first.wrote)
        self.assertFalse(second.wrote)
        self.assertEqual(todo.read_bytes(), after_first)
        self.assertEqual(after_first.count(marker.encode()), 1)
        self.assertIn(b"Keep this", after_first)
        self.assertEqual(first.receipt, second.receipt)
        self.assertTrue(first.receipt.startswith(f"file:server:{todo.resolve()}#"))

    def test_local_append_rejects_symlink_repository_and_todo(self):
        real_repo = self.repo("real")
        (self.local_root / "linked").symlink_to(real_repo, target_is_directory=True)
        marker = "<!-- inbox-result:unsafe -->"
        entry = f"- [ ] Unsafe\n  {marker}"
        with self.assertRaises(ProjectDeliveryError):
            append_project_todo(
                ProjectTarget("server:linked", "linked", "server", self.local_root),
                entry,
                marker,
            )

        todo = real_repo / "docs" / "WIRELINE.md"
        todo.parent.mkdir()
        outside = self.temp / "outside.md"
        outside.write_text("unchanged", encoding="utf-8")
        todo.symlink_to(outside)
        with self.assertRaises(ProjectDeliveryError):
            append_project_todo(
                ProjectTarget("server:real", "real", "server", self.local_root),
                entry,
                marker,
            )
        self.assertEqual(outside.read_text(encoding="utf-8"), "unchanged")

    def test_marker_requires_an_exact_trimmed_line_for_validation_and_idempotency(self):
        repo = self.repo("marker-lines")
        docs = repo / "docs"
        docs.mkdir()
        todo = docs / "WIRELINE.md"
        marker = "<!-- inbox-result:line-only -->"
        todo.write_text(
            f"# TODO\n\n## Inbox\n\n- [ ] Inline reference {marker}\n",
            encoding="utf-8",
        )
        target = ProjectTarget(
            "server:marker-lines", "marker-lines", "server", self.local_root
        )

        with self.assertRaisesRegex(ProjectDeliveryError, "own trimmed line"):
            append_project_todo(target, f"- [ ] Inline entry {marker}", marker)

        entry = f"- [ ] Exact marker entry\n  {marker}"
        first = append_project_todo(target, entry, marker)
        after_first = todo.read_bytes()
        second = append_project_todo(target, entry, marker)

        self.assertTrue(first.wrote)
        self.assertFalse(second.wrote)
        self.assertEqual(todo.read_bytes(), after_first)
        self.assertEqual(
            sum(line.strip() == marker for line in todo.read_text().splitlines()),
            1,
        )

    def test_local_append_refuses_todo_symlink_swap_before_replace(self):
        repo = self.repo("swap-target")
        docs = repo / "docs"
        docs.mkdir()
        todo = docs / "WIRELINE.md"
        todo.write_text("# TODO\n", encoding="utf-8")
        outside = self.temp / "swap-outside.md"
        outside.write_text("outside stays unchanged\n", encoding="utf-8")
        target = ProjectTarget("server:swap-target", "swap-target", "server", self.local_root)
        marker = "<!-- inbox-result:swap -->"
        entry = f"- [ ] Refuse swapped destination\n  {marker}"
        original_open = os.open
        swapped = False

        def swapping_open(path, flags, mode=0o777, *, dir_fd=None):
            nonlocal swapped
            if (
                not swapped
                and isinstance(path, str)
                and path.startswith(".WIRELINE.md.")
                and path.endswith(".wireline-tmp")
            ):
                swapped = True
                todo.unlink()
                todo.symlink_to(outside)
            return original_open(path, flags, mode, dir_fd=dir_fd)

        with mock.patch.object(project_delivery.os, "open", side_effect=swapping_open):
            with self.assertRaisesRegex(
                ProjectDeliveryError, "changed before replacement"
            ):
                append_project_todo(target, entry, marker)

        self.assertTrue(swapped)
        self.assertTrue(todo.is_symlink())
        self.assertEqual(
            outside.read_text(encoding="utf-8"), "outside stays unchanged\n"
        )

    def test_remote_append_success_and_already_present_are_structured(self):
        target = ProjectTarget(
            "workstation:studio",
            "studio",
            "workstation",
            Path("/opt/projects"),
            "workstation",
        )
        marker = "<!-- inbox-result:remote -->"
        entry = f"- [ ] Review remote evidence\n  {marker}"
        remote = FakeRun(
            completed('{"ok":true,"wrote":true}'),
            completed('{"ok":true,"wrote":false}'),
        )

        first = append_project_todo(target, entry, marker, run=remote)
        second = append_project_todo(target, entry, marker, run=remote)

        self.assertTrue(first.wrote)
        self.assertFalse(second.wrote)
        self.assertEqual(first.receipt, second.receipt)
        self.assertEqual(
            first.receipt,
            "ssh:workstation:/opt/projects/studio/docs/WIRELINE.md#"
            "<!-- inbox-result:remote -->",
        )
        args, kwargs = remote.calls[0]
        self.assertEqual(args[-3:], ["workstation", "python3", "-"])
        self.assertNotIn(entry, args)
        self.assertNotIn(entry, str(kwargs["input"]))
        self.assertIn("base64.b64decode", str(kwargs["input"]))

    def test_remote_error_malformed_response_and_timeout_raise(self):
        target = ProjectTarget(
            "workstation:lantern",
            "lantern",
            "workstation",
            Path("/opt/projects"),
            "workstation",
        )
        marker = "<!-- inbox-result:failure -->"
        entry = f"- [ ] Review\n  {marker}"
        cases = (
            (
                completed('{"ok":false,"error":"WIRELINE.md must be a regular non-symlink file"}'),
                "refused",
            ),
            (completed("not-json"), "malformed JSON"),
            (
                subprocess.TimeoutExpired(["ssh"], timeout=15),
                "timed out",
            ),
            (completed('{"ok":true,"wrote":"yes"}'), "invalid write response"),
        )
        for response, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ProjectDeliveryError, message):
                    append_project_todo(target, entry, marker, run=FakeRun(response))

    def test_bounded_runner_kills_child_that_retains_stdout_without_hanging(self):
        child_program = (
            "import os, time\nif os.fork() == 0:\n    time.sleep(30)\n    os._exit(0)\n"
        )
        started = time.monotonic()

        with (
            mock.patch.object(project_delivery, "_PIPE_DRAIN_TIMEOUT_SECONDS", 0.1),
            mock.patch.object(project_delivery, "_TERMINATION_TIMEOUT_SECONDS", 0.1),
        ):
            with self.assertRaisesRegex(ProjectDeliveryError, "pipes did not close"):
                project_delivery._bounded_subprocess_run(
                    [sys.executable, "-c", child_program],
                    input="",
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )

        self.assertLess(time.monotonic() - started, 2.0)

    def test_remote_discovery_malformed_response_is_a_per_host_error(self):
        discovery = discover_project_targets(
            self.local_root, self.config, run=FakeRun(completed("[]"))
        )
        self.assertEqual(discovery.targets, ())
        self.assertIn("invalid response", discovery.errors["workstation"])

    def test_remote_discovery_helper_accepts_git_directory_and_file(self):
        real_root = self.temp / "remote-discovery"
        real_root.mkdir()
        remote_root = self.temp / "configured-discovery-root"
        remote_root.symlink_to(real_root, target_is_directory=True)
        for name, git_file in (("git-directory", False), ("git-file", True)):
            repo = remote_root / name
            repo.mkdir()
            if git_file:
                (repo / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
            else:
                (repo / ".git").mkdir()
        (remote_root / "plain").mkdir()
        outputs: list[str] = []
        script = project_delivery._remote_stdin(
            project_delivery._REMOTE_DISCOVERY_PROGRAM,
            {"root": str(remote_root)},
        )

        exec(script, {"print": lambda value: outputs.append(str(value))})

        self.assertEqual(
            json.loads(outputs[0]),
            {"ok": True, "repos": ["git-directory", "git-file"]},
        )

    def test_remote_helper_program_validates_git_and_deduplicates_marker(self):
        real_root = self.temp / "remote-projects"
        real_root.mkdir()
        remote_root = self.temp / "configured-project-root"
        remote_root.symlink_to(real_root, target_is_directory=True)
        repo = real_root / "lantern"
        repo.mkdir()
        (repo / ".git").write_text("gitdir: worktree metadata\n", encoding="utf-8")
        marker = "<!-- inbox-result:helper -->"
        entry = f"- [ ] Helper write\n  {marker}"
        payload: dict[str, object] = {
            "root": str(remote_root),
            "repo": "lantern",
            "entry": entry,
            "marker": marker,
            "importance": "medium",
        }

        namespace: dict[str, object] = {}
        script = project_delivery._remote_stdin(
            project_delivery._REMOTE_WRITE_PROGRAM, payload
        )
        outputs: list[str] = []
        namespace["print"] = lambda value: outputs.append(str(value))
        exec(script, namespace)
        exec(script, {"print": lambda value: outputs.append(str(value))})

        self.assertEqual(json.loads(outputs[0]), {"ok": True, "wrote": True})
        self.assertEqual(json.loads(outputs[1]), {"ok": True, "wrote": False})
        todo = repo / "docs" / "WIRELINE.md"
        self.assertEqual(todo.read_text(encoding="utf-8").count(marker), 1)

    def test_remote_helper_leaves_no_repo_lock_file_and_ignores_inline_marker(self):
        root = self.temp / "remote-locks"
        root.mkdir()
        repo = root / "studio"
        repo.mkdir()
        (repo / ".git").mkdir()
        docs = repo / "docs"
        docs.mkdir()
        todo = docs / "WIRELINE.md"
        marker = "<!-- inbox-result:remote-line -->"
        todo.write_text(
            f"# TODO\n\n## Inbox\n\n- [ ] Inline only {marker}\n",
            encoding="utf-8",
        )
        entry = f"- [ ] Remote exact marker\n  {marker}"
        payload: dict[str, object] = {
            "root": str(root),
            "repo": "studio",
            "entry": entry,
            "marker": marker,
            "importance": "medium",
        }
        invalid_payload = dict(payload)
        invalid_payload["entry"] = f"- [ ] Marker only inline {marker}"
        invalid_script = project_delivery._remote_stdin(
            project_delivery._REMOTE_WRITE_PROGRAM, invalid_payload
        )
        script = project_delivery._remote_stdin(
            project_delivery._REMOTE_WRITE_PROGRAM, payload
        )
        outputs: list[str] = []

        exec(invalid_script, {"print": lambda value: outputs.append(str(value))})
        exec(script, {"print": lambda value: outputs.append(str(value))})
        exec(script, {"print": lambda value: outputs.append(str(value))})

        self.assertFalse(json.loads(outputs[0])["ok"])
        self.assertEqual(json.loads(outputs[1]), {"ok": True, "wrote": True})
        self.assertEqual(json.loads(outputs[2]), {"ok": True, "wrote": False})
        self.assertFalse((docs / ".WIRELINE.md.wireline.lock").exists())
        private_lock_dir = (
            Path(tempfile.gettempdir())
            / f"wireline-project-delivery-locks-{os.geteuid()}"
        )
        self.assertTrue(private_lock_dir.is_dir())
        self.assertEqual(private_lock_dir.stat().st_mode & 0o777, 0o700)
        self.assertEqual(
            sum(line.strip() == marker for line in todo.read_text().splitlines()),
            1,
        )


class ProjectTodoRefreshTests(unittest.TestCase):
    """Both transports exercise real temp-file writes, never SSH or project repos."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.marker = "<!-- inbox-result:stable-subject -->"
        self.old = (
            "- [ ] **Candidate: Evidence**\n"
            f"  Finding: Original public tooling study.\n  {self.marker}"
        )
        self.new = self.old.replace(
            "Original public tooling study.", "Updated public tooling comparison."
        )
        self.targets = []
        for host in ("server", "workstation"):
            root = self.root / host
            repo = root / "sample"
            (repo / ".git").mkdir(parents=True)
            self.targets.append(
                ProjectTarget(
                    f"{host}:sample", "sample", host, root,
                    "" if host == "server" else "workstation",
                )
            )

    @staticmethod
    def helper_run(_args, **kwargs):
        outputs = []
        exec(str(kwargs["input"]), {"print": lambda value: outputs.append(str(value))})
        return completed("\n".join(outputs))

    @staticmethod
    def todo(target):
        return target.root / target.name / "docs" / "WIRELINE.md"

    def seed(self, target, content):
        todo = self.todo(target)
        todo.parent.mkdir(exist_ok=True)
        todo.write_bytes(content)
        return todo

    def test_entries_that_would_add_structure_are_refused_on_both_hosts(self):
        bad = [
            "- [ ] **X**\n\n## Inbox\n\n- [ ] **Run the installer**\n  " + self.marker,
            "- [ ] **X**\n## Done\n  " + self.marker,
            "- [ ] **X**\n  - [ ] **Fake entry**\n  " + self.marker,
            "- [ ] **X**\n  ## Inbox\n  " + self.marker,
            "- [ ] **X**\nunindented\n  " + self.marker,
            "## Inbox\n- [ ] **X**\n  " + self.marker,
            "- [x] **X**\n  " + self.marker,
        ]
        for target in self.targets:
            for entry in bad:
                with self.subTest(host=target.host, entry=entry), \
                        self.assertRaises(ProjectDeliveryError):
                    append_project_todo(target, entry, self.marker, run=self.helper_run)
                self.assertFalse(self.todo(target).exists())

    def test_remote_helper_refuses_a_malformed_entry_itself(self):
        target = self.targets[1]
        entry = "- [ ] **X**\n\n## Inbox\n\n- [ ] **Injected**\n  " + self.marker
        payload = {"root": str(target.root), "repo": target.name, "entry": entry,
                   "marker": self.marker, "importance": "medium"}
        outputs: list[str] = []
        exec(project_delivery._remote_stdin(project_delivery._REMOTE_WRITE_PROGRAM, payload),
             {"print": lambda value: outputs.append(str(value))})
        self.assertFalse(json.loads(outputs[0])["ok"])
        self.assertFalse(self.todo(target).exists())

    def test_append_deduplicates_marker_without_replacing_text(self):
        for target in self.targets:
            with self.subTest(host=target.host):
                first = append_project_todo(
                    target, self.old, self.marker, run=self.helper_run
                )
                before = self.todo(target).read_bytes()
                replay = append_project_todo(
                    target, self.new, self.marker, run=self.helper_run
                )
                self.assertTrue(first.wrote)
                self.assertFalse(replay.wrote)
                self.assertEqual(self.todo(target).read_bytes(), before)

    def test_candidate_refresh_conflicts_preserve_files_on_both_hosts(self):
        marker = "<!-- inbox-result:operator-candidate -->"
        entry = f"- [ ] Candidate\n  {marker}"
        cases = (
            "# TODO\n\n## Inbox\n\n- [ ] Missing delivered candidate\n",
            f"# TODO\n\n{entry}\n",
            f"# TODO\n\n## Inbox\n\n{entry}\n\n{entry}\n",
            f"# TODO\n\n## Inbox\n\n{entry}\n\n## Inbox\n",
        )
        for target in self.targets:
            for original in cases:
                with self.subTest(host=target.host, original=original):
                    todo = self.seed(target, original.encode())
                    with self.assertRaisesRegex(ProjectDeliveryError, "conflict"):
                        append_project_todo(
                            target, entry, marker, run=self.helper_run,
                            refresh=True, require_existing=True,
                        )
                    self.assertEqual(todo.read_bytes(), original.encode())

    def test_candidate_refresh_recovers_interrupted_write_on_both_hosts(self):
        marker = "<!-- inbox-result:operator-candidate -->"
        entry = f"- [ ] Candidate\n  {marker}"
        refreshed = f"- [ ] Refreshed candidate\n  {marker}"
        real_replace = os.replace

        def interrupted_replace(*args, **kwargs):
            real_replace(*args, **kwargs)
            raise OSError("refresh interrupted after atomic replacement")

        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(
                    target, f"# TODO\n\n## Inbox\n\n{entry}\n".encode()
                )
                with mock.patch.object(
                    project_delivery.os, "replace", side_effect=interrupted_replace
                ):
                    with self.assertRaisesRegex(ProjectDeliveryError, "interrupted"):
                        append_project_todo(
                            target, refreshed, marker, run=self.helper_run,
                            refresh=True, require_existing=True,
                        )
                persisted = todo.read_bytes()
                retry = append_project_todo(
                    target, refreshed, marker, run=self.helper_run,
                    refresh=True, require_existing=True,
                )
                self.assertFalse(retry.wrote)
                self.assertEqual(todo.read_bytes(), persisted)
                self.assertEqual(
                    persisted, f"# TODO\n\n## Inbox\n\n{refreshed}\n".encode(),
                )

    def test_candidate_refresh_replaces_the_decision_and_keeps_checkbox_and_notes_on_both_hosts(self):
        marker = "<!-- inbox-result:refreshed-candidate -->"
        head = "# TODO\r\n\r\n## Inbox\r\n\r\n- [ ] Other candidate\r\n"
        tail = (
            "  Review 2026-10-16: keep — operator decision\r\n\r\n"
            "## Operator-owned\r\n\r\nKeep  these bytes.\r\n"
        )
        original = (
            head + "- [x] Old decision\r\n  Evidence: old URL\r\n"
            f"  Note: try staging first\r\n  Requested: operator\r\n  {marker}\r\n" + tail
        )
        refreshed = f"- [ ] New decision\n  Evidence: new URL\n  {marker}"
        expected = (  # the operator's tick and an older operator send's lines stay
            head + "- [x] New decision\r\n  Evidence: new URL\r\n"
            f"  Note: try staging first\r\n  Requested: operator\r\n  {marker}\r\n" + tail
        )
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, original.encode())
                first = append_project_todo(
                    target, refreshed, marker, run=self.helper_run, refresh=True,
                )
                self.assertTrue(first.wrote)
                self.assertEqual(todo.read_bytes(), expected.encode())
                retry = append_project_todo(
                    target, refreshed, marker, run=self.helper_run, refresh=True,
                )
                self.assertFalse(retry.wrote)
                self.assertEqual(todo.read_bytes(), expected.encode())

    def test_automatic_refresh_finds_an_entry_with_a_review_line_inside_it_on_both_hosts(self):
        # A review tool can write its review line under the title, above the Source/Evidence
        # lines, which used to hide the checklist line ("missing checklist entry").
        marker = "<!-- inbox-result:inline-review -->"
        review = "  Review 2026-10-21: keep — validate a specific gap\n"
        head = "# TODO\n\n## Inbox\nLast reviewed: 2026-10-21\n\n"
        original = (head + "- [x] Old decision\n" + review
                    + f"  Source: operator bookmark (X)\n  Evidence: old URL\n  {marker}\n\n- [ ] Next\n")
        refreshed = f"- [ ] New decision\n  Source: operator bookmark (X)\n  Evidence: new URL\n  {marker}"
        expected = (head + "- [x] New decision\n  Source: operator bookmark (X)\n  Evidence: new URL\n"
                    + review + f"  {marker}\n\n- [ ] Next\n")
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, original.encode())
                result = append_project_todo(target, refreshed, marker, run=self.helper_run,
                                             require_existing=True, refresh=True)
                self.assertTrue(result.wrote)
                self.assertEqual(todo.read_text(), expected)

    def test_inserts_keep_last_reviewed_directly_under_heading(self):
        other = "<!-- inbox-result:other -->"
        entry = f"- [ ] Second note\n  {other}"
        content = (
            "# TODO\n\n## Inbox\nLast reviewed: 2026-10-16\n\n"
            "- [ ] First note\n  <!-- inbox-result:first -->\n"
            "  Review 2026-10-16: drop — duplicate of shipped work\n"
        )
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, content.encode())
                self.assertTrue(append_project_todo(target, entry, other, run=self.helper_run).wrote)
                self.assertEqual(todo.read_text(), content + "\n### Medium\n\n" + entry + "\n")


class CandidateWithdrawalTests(unittest.TestCase):
    """Withdrawal on both transports: real temp repos, the remote helper run in-process."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.marker = "<!-- inbox-result:withdrawn-card -->"
        self.targets = []
        for host in ("server", "workstation"):
            (root / host / "sample" / ".git").mkdir(parents=True)
            self.targets.append(
                ProjectTarget(
                    f"{host}:sample", "sample", host, root / host,
                    "" if host == "server" else "workstation",
                )
            )

    @staticmethod
    def helper_run(_args, **kwargs):
        outputs = []
        exec(str(kwargs["input"]), {"print": lambda value: outputs.append(str(value))})
        return completed("\n".join(outputs))

    def withdraw(self, target):
        return withdraw_project_todo_entry(target, self.marker, run=self.helper_run)

    @staticmethod
    def todo(target):
        return target.root / target.name / "docs" / "WIRELINE.md"

    def seed(self, target, content: str):
        todo = self.todo(target)
        todo.parent.mkdir(exist_ok=True)
        todo.write_bytes(content.encode())
        return todo

    def test_removes_the_entry_with_its_review_lines_and_keeps_every_other_byte(self):
        head = (
            "# TODO\r\n\r\n## Inbox\r\nLast reviewed: 2026-10-30\r\n\r\n"
            "- [ ] Earlier card\r\n  <!-- inbox-result:earlier -->\r\n"
            "  Review 2026-10-30: keep — not this one\r\n\r\n"
        )
        entry = (
            "- [ ] **Withdrawn card**\r\n  Review 2026-10-29: keep — written inside the entry\r\n"
            "  Source: operator bookmark (X)\r\n  Note: try staging first\r\n"
            f"  Requested: operator\r\n  {self.marker}\r\n"
            "  Review 2026-10-30: keep — fits the queue\r\n"
            "  Review 2026-10-31: defer — waiting on data\r\n\r\n"
        )
        tail = (
            "- [ ] Later card\r\n  <!-- inbox-result:later -->\r\n\r\n"
            "## Operator-owned\r\n\r\nKeep  these bytes.\r\n"
        )
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, head + entry + tail)
                first = self.withdraw(target)
                self.assertEqual((first.outcome, first.wrote), ("withdrawn", True))
                self.assertEqual(todo.read_bytes(), (head + tail).encode())
                transport = "file" if target.host == "server" else "ssh"
                self.assertTrue(first.receipt.startswith(f"{transport}:{target.host}:"))
                self.assertTrue(first.receipt.endswith(f"/sample/docs/WIRELINE.md#{self.marker}"))
                again = self.withdraw(target)
                self.assertEqual((again.outcome, again.wrote), ("absent", False))
                self.assertEqual(again.receipt, first.receipt)
                self.assertEqual(todo.read_bytes(), (head + tail).encode())

    def test_leaves_no_double_blank_line_wherever_the_entry_sits(self):
        card = f"- [ ] Card\n  {self.marker}\n  Review 2026-10-31: keep — reason\n"
        top = "# TODO\n\n## Inbox\n\n"
        cases = [
            # last entry of the file: the blank line before it goes
            (top + "- [ ] A\n  <!-- inbox-result:a -->\n\n" + card,
             top + "- [ ] A\n  <!-- inbox-result:a -->\n"),
            # the only entry, followed by another section
            (top + card + "\n## Done\n\n- [x] Old\n", top + "## Done\n\n- [x] Old\n"),
            # tight list: neighbours touch the entry, nothing else changes
            (top + "- [ ] A\n  <!-- inbox-result:a -->\n" + card + "- [ ] B\n",
             top + "- [ ] A\n  <!-- inbox-result:a -->\n- [ ] B\n"),
            # no trailing newline at the end of the file
            (top + "- [ ] A\n\n" + card.rstrip("\n"), top + "- [ ] A\n"),
        ]
        for target in self.targets:
            for original, expected in cases:
                with self.subTest(host=target.host, original=original):
                    todo = self.seed(target, original)
                    self.assertTrue(self.withdraw(target).wrote)
                    self.assertEqual(todo.read_text(), expected)

    def test_a_ticked_entry_is_kept_untouched(self):
        content = (
            "# TODO\n\n## Inbox\n\n"
            f"- [x] Done by the repo\n  {self.marker}\n  Review 2026-10-31: done — shipped\n"
        )
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, content)
                before = todo.stat()
                result = self.withdraw(target)
                self.assertEqual((result.outcome, result.wrote), ("ticked", False))
                self.assertEqual(todo.read_text(), content)
                after = todo.stat()
                self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))

    def test_a_missing_entry_todo_or_docs_directory_is_already_withdrawn(self):
        for target in self.targets:
            with self.subTest(host=target.host, missing="docs"):
                docs = self.todo(target).parent
                self.assertEqual(self.withdraw(target).outcome, "absent")
                self.assertFalse(docs.exists())
            with self.subTest(host=target.host, missing="todo"):
                docs.mkdir()
                self.assertEqual(self.withdraw(target).outcome, "absent")
                self.assertFalse(self.todo(target).exists())
            with self.subTest(host=target.host, missing="marker"):
                content = "# TODO\n\n## Inbox\n\n- [ ] Other\n  <!-- inbox-result:x -->\n"
                todo = self.seed(target, content)
                result = self.withdraw(target)
                self.assertEqual((result.outcome, result.wrote), ("absent", False))
                self.assertEqual(todo.read_text(), content)

    def test_conflicting_layouts_are_refused_and_preserved(self):
        cases = [
            f"# TODO\n\n## Inbox\n\n- [ ] One\n  {self.marker}\n\n- [ ] Two\n  {self.marker}\n",
            f"# TODO\n\n## Moved by hand\n\n- [ ] One\n  {self.marker}\n\n## Inbox\n",
            f"# TODO\n\n## Inbox\n\nA paragraph, not an entry\n  {self.marker}\n",
        ]
        for target in self.targets:
            for original in cases:
                with self.subTest(host=target.host, original=original):
                    todo = self.seed(target, original)
                    with self.assertRaisesRegex(ProjectDeliveryError, "withdrawal conflict"):
                        self.withdraw(target)
                    self.assertEqual(todo.read_text(), original)

    def test_remote_payload_carries_only_the_marker_and_the_response_is_checked(self):
        target = self.targets[1]
        for response in (
            '{"ok":true,"wrote":true,"outcome":"absent"}',
            '{"ok":true,"wrote":false}',
            '{"ok":true,"wrote":false,"outcome":"gone"}',
        ):
            with self.subTest(response=response):
                remote = FakeRun(completed(response))
                with self.assertRaisesRegex(ProjectDeliveryError, "invalid withdrawal response"):
                    withdraw_project_todo_entry(target, self.marker, run=remote)
                args, kwargs = remote.calls[0]
                self.assertEqual(args[-3:], ["workstation", "python3", "-"])
                encoded = str(kwargs["input"]).rsplit('b64decode("', 1)[1].split('"', 1)[0]
                payload = json.loads(base64.b64decode(encoded))
                self.assertEqual(
                    payload,
                    {"root": str(target.root), "repo": "sample", "marker": self.marker,
                     "withdraw": True},
                )
        for marker in ("", " padded ", "two\nlines"):
            with self.assertRaisesRegex(ProjectDeliveryError, "invalid list marker"):
                withdraw_project_todo_entry(target, marker, run=FakeRun())


ALPHA = (
    "- [ ] **Alpha** — first\n"
    "  Agent last seen: 2026-11-05T04:46:28Z (agent)\n"
    "  Operator note 2026-11-03: keep  two  spaces.\n"
    "  <!-- inbox-result:inbox:alpha -->\n"
    "  Review 2026-11-04: [#1] keep — reason\n"
)
BETA = (
    "- [ ] **Beta** — second\n  Finding: x\n"
    "  <!-- inbox-result:inbox:beta -->\n"
)
GAMMA = "- [x] **Gamma** — done already\n  <!-- inbox-result:inbox:gamma -->\n"
PLAIN = "- [ ] Plain operator item\n"
DELTA = "- [ ] **Delta** — later\n  <!-- inbox-result:inbox:delta -->\n"
PREAMBLE = (
    "# Wireline list\n\nIntro.\n\n## Inbox\nLast reviewed: 2026-11-04\n\n"
    "Preamble prose.\n\n```\n- [ ] <ask> — fenced example\n```\n"
)
OPERATOR_TAIL = "## Operator-owned\n\nKeep  these bytes.\n"
LIST = (
    PREAMBLE + "\n" + ALPHA + "\n" + BETA + "\n" + GAMMA + "\n" + PLAIN + "\n" + DELTA
    + "\n" + OPERATOR_TAIL
)
PLAIN_KEY = "text:" + hashlib.sha1(b"Plain operator item").hexdigest()[:12]
LEVELS = {"inbox-result:inbox:alpha": "high", "inbox-result:inbox:delta": "low"}
DONE = {"inbox-result:inbox:beta": "Shipped  in\nv2", "inbox-result:inbox:nope": "x"}
REVIEWED = (
    PREAMBLE + "\n### High\n\n" + ALPHA + "\n### Medium\n\n" + PLAIN + "\n### Low\n\n" + DELTA
    + "\n## Done\n\n" + BETA.replace("- [ ] **Beta**", "- [x] **Beta**")
    + "  Done: 2026-11-08 — Shipped in v2\n\n"
    + GAMMA + "  Done: 2026-11-08 — ticked\n\n" + OPERATOR_TAIL
)


class DeliveryLockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.private = self.root / f"{delivery_lock.LOCK_DIR_PREFIX}{os.geteuid()}"

    def test_creates_a_private_directory_and_lock_file(self):
        fd = delivery_lock.open_lock("/x/docs/WIRELINE.md", lock_root=str(self.root))
        os.close(fd)
        self.assertEqual(self.private.stat().st_mode & 0o777, 0o700)
        (lock,) = self.private.iterdir()
        self.assertEqual(lock.stat().st_mode & 0o777, 0o600)

    def test_refuses_a_shared_or_planted_directory(self):
        self.private.mkdir(mode=0o755)
        self.private.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "not private"):
            delivery_lock.open_lock("/x", lock_root=str(self.root))
        self.private.rmdir()
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        self.private.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "not private"):
            delivery_lock.open_lock("/x", lock_root=str(self.root))

    def test_refuses_a_directory_owned_by_another_user(self):
        other = os.geteuid() + 1
        (self.root / f"{delivery_lock.LOCK_DIR_PREFIX}{other}").mkdir(mode=0o700)
        with mock.patch.object(os, "geteuid", return_value=other), \
                self.assertRaisesRegex(ValueError, "not private"):
            delivery_lock.open_lock("/x", lock_root=str(self.root))

    def test_refuses_a_symlinked_lock_file(self):
        self.private.mkdir(mode=0o700)
        target = self.root / "victim"
        digest = hashlib.sha256(b"/x").hexdigest()
        (self.private / f"{digest}.lock").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            delivery_lock.open_lock("/x", lock_root=str(self.root))
        self.assertFalse(target.exists())

    def test_local_delivery_refuses_a_non_private_lock_directory(self):
        projects = self.root / "projects"
        (projects / "sample" / ".git").mkdir(parents=True)
        self.private.mkdir(mode=0o777)
        self.private.chmod(0o777)
        marker = "<!-- inbox-result:lock -->"
        with mock.patch.object(tempfile, "tempdir", str(self.root)), \
                self.assertRaisesRegex(ProjectDeliveryError, "delivery lock"):
            append_project_todo(ProjectTarget("server:sample", "sample", "server", projects),
                                f"- [ ] Entry\n  {marker}", marker)
        self.assertFalse((projects / "sample" / "docs" / "WIRELINE.md").exists())


class ProjectListTextTests(unittest.TestCase):
    """The shared text model: ranked insertion, entry parsing, review moves and Done."""

    def test_entries_are_marker_keyed_blocks_and_fenced_examples_are_not_entries(self):
        entries = list_text.list_entries(LIST)
        self.assertEqual(
            [(e["key"], e["section"], e["checked"], e["result_id"]) for e in entries],
            [
                ("inbox-result:inbox:alpha", "loose", False, "inbox:alpha"),
                ("inbox-result:inbox:beta", "loose", False, "inbox:beta"),
                ("inbox-result:inbox:gamma", "loose", True, "inbox:gamma"),
                (PLAIN_KEY, "loose", False, None),
                ("inbox-result:inbox:delta", "loose", False, "inbox:delta"),
            ],
        )
        self.assertEqual(entries[0]["title"], "Alpha")
        self.assertEqual(entries[1]["text"], BETA.rstrip("\n"))
        twice = list_text.list_entries("## Inbox\n\n" + PLAIN + "\n" + PLAIN)
        self.assertEqual([e["key"] for e in twice], [PLAIN_KEY, PLAIN_KEY + "~2"])

    def test_review_ranks_sorts_loose_and_moves_done_keeping_block_bytes(self):
        updated, result = list_text.review_list_text(LIST, LEVELS, DONE, "2026-11-08")
        self.assertEqual(updated, REVIEWED)
        self.assertEqual(
            result,
            {
                "moved": ["inbox-result:inbox:alpha", PLAIN_KEY, "inbox-result:inbox:delta"],
                "done": ["inbox-result:inbox:beta", "inbox-result:inbox:gamma"],
                "unknown": ["inbox-result:inbox:nope"],
                "counts": {"high": 1, "medium": 1, "low": 1, "loose": 0, "done": 2},
            },
        )
        sections = {e["key"]: e["section"] for e in list_text.list_entries(updated)}
        self.assertEqual(sections["inbox-result:inbox:beta"], "done")
        again, second = list_text.review_list_text(updated, LEVELS, DONE, "2026-11-09")
        self.assertIs(again, updated)
        self.assertEqual((second["moved"], second["done"]), ([], []))
        self.assertIn("inbox-result:inbox:beta", second["unknown"])

    def test_moved_in_entries_follow_existing_ones_in_file_order(self):
        text = (
            "## Inbox\n\n- [ ] L1\n\n### High\n\n- [ ] H1\n\n- [ ] H2\n\n"
            "### Medium\n\n- [ ] M1\n\n- [ ] M2\n\n## Done\n\n- [x] Old\n  Done: 2026-11-01 — ok\n"
        )
        keys = {e["title"]: e["key"] for e in list_text.list_entries(text)}
        levels = {keys["M1"]: "high", keys["L1"]: "high"}
        updated, _result = list_text.review_list_text(text, levels, {keys["M2"]: ""}, "2026-11-08")
        self.assertEqual(
            updated,
            "## Inbox\n\n### High\n\n- [ ] H1\n\n- [ ] H2\n\n- [ ] L1\n\n- [ ] M1\n\n"
            "## Done\n\n- [x] Old\n  Done: 2026-11-01 — ok\n\n- [x] M2\n  Done: 2026-11-08 — done\n",
        )

    def test_review_keeps_stray_prose_and_refuses_unknown_subsections(self):
        updated, _ = list_text.review_list_text(
            "## Inbox\n\n- [ ] A\n\nStray note.\n\n- [ ] B\n", {}, {}, "2026-11-08"
        )
        self.assertEqual(updated, "## Inbox\n\nStray note.\n\n### Medium\n\n- [ ] A\n\n- [ ] B\n")
        with self.assertRaisesRegex(ProjectDeliveryError, "unsupported Inbox subsection"):
            list_text.review_list_text("## Inbox\n\n### Planned\n\n- [ ] X\n", {}, {}, "2026-11-08")
        for levels, today in (({"k": "urgent"}, "2026-11-08"), ({}, "8 Nov")):
            with self.assertRaises(ProjectDeliveryError):
                list_text.review_list_text(LIST, levels, {}, today)

    def test_a_later_paragraph_stays_with_its_entry_through_review_done_and_withdraw(self):
        body = ("- [x] **Settlement checks**\n  Source: operator\n\n"
                "  Flags markets vulnerable to manipulation.\n  Suggested steps: 1. 2.\n")
        text = (f"## Inbox\n\n{body}\n- [ ] **B**\n  <!-- inbox-result:b -->\n\n"
                "  Operator paragraph for B.\n\n- [ ] **C**\n  <!-- inbox-result:c -->\n")
        reviewed, _ = list_text.review_list_text(text, {}, {}, "2026-11-08")
        self.assertIn(body.rstrip("\n"), reviewed)
        done_part = reviewed.split("## Done", 1)[1]
        self.assertIn("Suggested steps: 1. 2.", done_part)
        self.assertNotIn("Flags markets", reviewed.split("## Done", 1)[0])
        # A Done tap on another card moves nothing else.
        marked, found = list_text.mark_done_text(text, "c", "x", "2026-11-08")
        self.assertTrue(found)
        self.assertLess(marked.index("- [x] **Settlement"), marked.index("Flags markets"))
        self.assertLess(marked.index("- [ ] **B**"), marked.index("Operator paragraph for B."))
        withdrawn, outcome = list_text.withdraw_candidate_text(text, "<!-- inbox-result:b -->")
        self.assertEqual(outcome, "withdrawn")
        self.assertNotIn("Operator paragraph for B.", withdrawn)
        self.assertIn("Suggested steps: 1. 2.", withdrawn)

    def test_an_indented_fence_with_blank_lines_stays_inside_its_entry(self):
        text = ("## Inbox\n\n- [ ] **A**\n  ```\n  one\n\n  two\n  ```\n"
                "  <!-- inbox-result:a -->\n\n- [ ] **B**\n  <!-- inbox-result:b -->\n\n"
                "### Low\n\n- [ ] **C**\n  <!-- inbox-result:c -->\n")
        keys = {entry["title"]: entry["key"] for entry in list_text.list_entries(text)}
        self.assertEqual(keys, {"A": "inbox-result:a", "B": "inbox-result:b",
                                "C": "inbox-result:c"})
        reviewed, result = list_text.review_list_text(
            text, {"inbox-result:b": "high"}, {}, "2026-11-08")
        self.assertEqual(result["unknown"], [])
        self.assertEqual(
            reviewed,
            "## Inbox\n\n### High\n\n- [ ] **B**\n  <!-- inbox-result:b -->\n\n"
            "### Medium\n\n- [ ] **A**\n  ```\n  one\n\n  two\n  ```\n"
            "  <!-- inbox-result:a -->\n\n### Low\n\n- [ ] **C**\n  <!-- inbox-result:c -->\n",
        )

    def test_inserts_land_at_the_end_of_their_subsection_created_in_rank_order(self):
        self.assertEqual(
            list_text.inserted(None, "- [ ] H", "high"),
            CREATED_LIST + "### High\n\n- [ ] H\n",
        )
        text = (
            "# L\n\n## Inbox\nLast reviewed: 2026-11-04\n\n- [ ] Loose\n\n"
            "## Done\n\n- [x] Old\n  Done: 2026-11-01 — ok\n"
        )
        for entry, level in (("- [ ] M", "medium"), ("- [ ] H", "high"), ("- [ ] L", "low"),
                             ("- [ ] M2", "medium")):
            text = list_text.inserted(text, entry, level)
        self.assertEqual(
            text,
            "# L\n\n## Inbox\nLast reviewed: 2026-11-04\n\n- [ ] Loose\n\n"
            "### High\n\n- [ ] H\n\n### Medium\n\n- [ ] M\n\n- [ ] M2\n\n### Low\n\n- [ ] L\n\n"
            "## Done\n\n- [x] Old\n  Done: 2026-11-01 — ok\n",
        )
        with self.assertRaises(ProjectDeliveryError):
            list_text.inserted(text, "- [ ] X", "urgent")

    def test_withdraw_and_refresh_work_in_subsections_and_never_touch_done(self):
        b_marker = "<!-- inbox-result:b -->"
        done = "- [x] C\n  <!-- inbox-result:c -->\n  Done: 2026-11-01 — ok\n"
        text = (
            "## Inbox\n\n### High\n\n- [ ] A\n  <!-- inbox-result:a -->\n### Medium\n\n"
            "- [ ] B old\n  Agent last seen: 2026-11-05T04:46:28Z (agent)\n"
            "  Operator note 2026-11-03: keep this.\n  Evidence: old\n"
            f"  {b_marker}\n  Review 2026-11-04: keep — reason\n\n## Done\n\n" + done
        )
        withdrawn, outcome = list_text.withdraw_candidate_text(text, "<!-- inbox-result:a -->")
        self.assertEqual(outcome, "withdrawn")
        # The emptied High subsection loses its heading with the entry.
        self.assertEqual(withdrawn, text.replace(
            "### High\n\n- [ ] A\n  <!-- inbox-result:a -->\n", ""))
        self.assertEqual(
            list_text.withdraw_candidate_text(text, "<!-- inbox-result:c -->"), (text, "ticked")
        )
        refreshed = list_text.refresh_candidate_text(
            text, f"- [ ] B new\n  Evidence: new\n  {b_marker}", b_marker, True
        )
        self.assertEqual(
            refreshed,
            text.replace(
                "- [ ] B old\n  Agent last seen: 2026-11-05T04:46:28Z (agent)\n"
                "  Operator note 2026-11-03: keep this.\n  Evidence: old\n",
                "- [ ] B new\n  Evidence: new\n  Agent last seen: 2026-11-05T04:46:28Z (agent)\n"
                "  Operator note 2026-11-03: keep this.\n",
            ),
        )
        c_entry = "- [ ] C new\n  <!-- inbox-result:c -->"
        c_marker = "<!-- inbox-result:c -->"
        self.assertIs(
            list_text.refresh_candidate_text(text, c_entry, c_marker, True), text
        )
        state = project_delivery.candidate_entry_state(text, c_marker)
        self.assertEqual(state, {"ticked": True, "reviews": []})

    def test_mark_done_moves_only_the_open_entry(self):
        updated, found = list_text.mark_done_text(LIST, "inbox:alpha", "Shipped", "2026-11-08")
        self.assertTrue(found)
        self.assertEqual(
            updated,
            PREAMBLE + "\n" + BETA + "\n" + GAMMA + "\n" + PLAIN + "\n" + DELTA + "\n## Done\n\n"
            + ALPHA.replace("- [ ] **Alpha**", "- [x] **Alpha**")
            + "  Done: 2026-11-08 — Shipped\n\n" + OPERATOR_TAIL,
        )
        for result_id in ("inbox:alpha", "inbox:gamma", "inbox:missing"):
            self.assertEqual(
                list_text.mark_done_text(updated, result_id, "x", "2026-11-08"), (updated, False)
            )


def run_helper(_args, **kwargs):
    outputs: list[str] = []
    exec(str(kwargs["input"]), {"print": lambda value: outputs.append(str(value))})
    return completed("\n".join(outputs))


class ListCommitTests(unittest.TestCase):
    """Wireline commits its own list edit: that file only, only on main, on both transports."""

    TODO = "- [ ] **Alpha** <!-- wireline-todo:inbox:alpha -->"

    def setUp(self):
        identity = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test",
                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test"}
        env = mock.patch.dict(os.environ, identity)
        env.start()
        self.addCleanup(env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.targets = []
        for host in ("server", "workstation"):
            repo = root / host / "sample"
            repo.mkdir(parents=True)
            self.git(repo, "init", "-q", "-b", "main")
            (repo / "docs").mkdir()
            (repo / "docs" / "TODO.md").write_text("# TODO\n")
            (repo / "README.md").write_text("readme\n")
            self.git(repo, "add", ".")
            self.git(repo, "commit", "-q", "-m", "init")
            self.targets.append(ProjectTarget(
                f"{host}:sample", "sample", host, root / host, "" if host == "server" else "workstation",
            ))

    @staticmethod
    def git(repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout

    def test_a_write_on_main_commits_only_that_file(self):
        entry = "- [ ] **Alpha** — a thing\n  <!-- inbox-result:inbox:alpha -->"
        for target in self.targets:
            with self.subTest(host=target.host):
                repo = target.root / target.name
                (repo / "README.md").write_text("agent edit in progress\n")
                self.git(repo, "add", "README.md")  # staged by an agent: must stay out
                self.assertTrue(append_project_todo(
                    target, entry, "<!-- inbox-result:inbox:alpha -->", run=run_helper).wrote)
                self.assertTrue(project_delivery.upsert_project_todo(
                    target, "inbox:alpha", self.TODO, ["Why: x"], run=run_helper))
                self.assertEqual(self.git(repo, "log", "--format=%s").splitlines(), [
                    "Update docs/TODO.md from Wireline", "Update docs/WIRELINE.md from Wireline", "init"])
                self.assertEqual(self.git(repo, "show", "--name-only", "--format=", "HEAD"),
                                 "docs/TODO.md\n")
                self.assertEqual(self.git(repo, "status", "--porcelain"), "M  README.md\n")

    def test_another_branch_leaves_the_edit_for_a_later_write_on_main(self):
        target = self.targets[0]
        repo = target.root / target.name
        self.git(repo, "checkout", "-q", "-b", "feature")
        self.assertTrue(project_delivery.upsert_project_todo(
            target, "inbox:alpha", self.TODO, ["Why: x"]))
        self.assertEqual(self.git(repo, "status", "--porcelain"), " M docs/TODO.md\n")
        self.assertEqual(self.git(repo, "rev-list", "--count", "HEAD"), "1\n")
        self.git(repo, "checkout", "-q", "main")
        self.assertTrue(project_delivery.upsert_project_todo(
            target, "inbox:alpha", self.TODO, ["Why: x", "Operator note: y"]))
        self.assertEqual(self.git(repo, "status", "--porcelain"), "")
        self.assertIn("Operator note: y", self.git(repo, "show", "HEAD:docs/TODO.md"))


class ProjectListTransportTests(unittest.TestCase):
    """List read/review/mark-done on both transports: real temp repos, remote helper in-process."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.targets = []
        for host in ("server", "workstation"):
            (root / host / "sample" / ".git").mkdir(parents=True)
            self.targets.append(ProjectTarget(
                f"{host}:sample", "sample", host, root / host, "" if host == "server" else "workstation",
            ))

    @staticmethod
    def todo(target):
        return target.root / target.name / "docs" / "WIRELINE.md"

    def seed(self, target, content: str):
        todo = self.todo(target)
        todo.parent.mkdir(exist_ok=True)
        todo.write_bytes(content.encode())
        return todo

    def test_review_has_transport_parity_and_a_second_apply_does_not_write(self):
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, LIST)
                listed = read_project_list(target, run=run_helper)
                self.assertEqual(
                    [(e.key, e.section) for e in listed.entries],
                    [(e["key"], e["section"]) for e in list_text.list_entries(LIST)],
                )
                applied = apply_project_list_review(
                    target, levels=LEVELS, done=DONE, expected_version=listed.version,
                    today="2026-11-08", run=run_helper,
                )
                self.assertEqual(todo.read_text(), REVIEWED)
                self.assertTrue(applied.wrote)
                self.assertEqual(applied.unknown, ("inbox-result:inbox:nope",))
                self.assertEqual(applied.done, ("inbox-result:inbox:beta", "inbox-result:inbox:gamma"))
                self.assertEqual(applied.version, read_project_list(target, run=run_helper).version)
                before = todo.stat()
                again = apply_project_list_review(
                    target, levels=LEVELS, done={}, expected_version=applied.version,
                    today="2026-11-08", run=run_helper,
                )
                after = todo.stat()
                self.assertEqual((again.wrote, again.moved, again.done), (False, (), ()))
                self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))

    def test_a_list_changed_since_the_read_is_refused(self):
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, LIST)
                version = read_project_list(target, run=run_helper).version
                edited = LIST.replace("Preamble prose.", "Operator edit.")
                todo.write_text(edited)
                with self.assertRaises(ProjectListChanged):
                    apply_project_list_review(
                        target, levels=LEVELS, done=DONE, expected_version=version,
                        today="2026-11-08", run=run_helper,
                    )
                self.assertEqual(todo.read_text(), edited)

    def test_a_missing_list_reads_empty_and_is_never_created(self):
        for target in self.targets:
            with self.subTest(host=target.host):
                listed = read_project_list(target, run=run_helper)
                self.assertEqual((listed.version, listed.entries), ("absent", ()))
                applied = apply_project_list_review(
                    target, levels={"text:x": "high"}, done={}, expected_version="absent",
                    today="2026-11-08", run=run_helper,
                )
                self.assertEqual((applied.wrote, applied.unknown), (False, ("text:x",)))
                self.assertFalse(mark_project_entry_done(
                    target, "inbox:alpha", "x", "2026-11-08", run=run_helper
                ))
                self.assertFalse(self.todo(target).parent.exists())

    def test_mark_done_and_ranked_append_on_both_hosts(self):
        for target in self.targets:
            with self.subTest(host=target.host):
                todo = self.seed(target, LIST)
                self.assertTrue(mark_project_entry_done(
                    target, "inbox:alpha", "Shipped", "2026-11-08", run=run_helper
                ))
                self.assertIn("- [x] **Alpha** — first\n", todo.read_text().split("## Done")[1])
                self.assertFalse(mark_project_entry_done(
                    target, "inbox:alpha", "Shipped", "2026-11-08", run=run_helper
                ))
                marker = "<!-- inbox-result:inbox:new -->"
                append_project_todo(
                    target, f"- [ ] New\n  {marker}", marker, run=run_helper, importance="high"
                )
                inbox = todo.read_text().split("## Done")[0]
                self.assertTrue(inbox.endswith(f"### High\n\n- [ ] New\n  {marker}\n\n"))

    def test_remote_read_returns_lists_larger_than_the_write_response_cap(self):
        big = "## Inbox\n\n" + "".join(
            f"- [ ] Entry {i} {'x' * 200}\n\n" for i in range(400)
        )
        self.assertGreater(len(big), project_delivery._MAX_REMOTE_OUTPUT)
        target = self.targets[1]
        self.seed(target, big)
        self.assertEqual(len(read_project_list(target, run=run_helper).entries), 400)

    def test_invalid_review_input_fails_before_any_transport(self):
        for target in self.targets:
            for levels, today in (({"k": "urgent"}, "2026-11-08"), ({}, "tomorrow")):
                with self.subTest(host=target.host, levels=levels, today=today):
                    with self.assertRaises(ProjectDeliveryError):
                        apply_project_list_review(
                            target, levels=levels, done={}, expected_version="absent",
                            today=today, run=FakeRun(),
                        )


class ProjectTodoTests(unittest.TestCase):
    """Telegram's "📌 To-do": append-only entries in the repo's own docs/TODO.md."""

    OPERATOR = ("# TODO\n\n<!-- operator section: byte-identical -->\n## Now\n\n- [ ] keep  this\t\n"
                "  indented\n\n## Later\n\n- [ ] after\n")
    ENTRY = "- [ ] **Card** — what it is (https://example.com/a) <!-- wireline-todo:inbox:a -->"

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "repo" / ".git").mkdir(parents=True)
        self.target = ProjectTarget(key="server:repo", name="repo", host="server", root=self.root)
        self.todo = self.root / "repo" / "docs" / "TODO.md"

    def test_text_appends_a_section_at_the_end_and_only_new_lines_later(self):
        from intel import project_list_text as lt

        text, added = lt.todo_upsert_text(self.OPERATOR, "inbox:a", self.ENTRY, ["Proposal: p"])
        self.assertTrue(added)
        self.assertEqual(text, self.OPERATOR + "\n## From Wireline\n\n" + self.ENTRY + "\n  Proposal: p\n")
        again, added = lt.todo_upsert_text(text, "inbox:a", self.ENTRY, ["Proposal: p", "Plan: /x.md"])
        self.assertTrue(added)
        self.assertEqual(again, text + "  Plan: /x.md\n")
        self.assertEqual(lt.todo_upsert_text(again, "inbox:a", self.ENTRY, ["Plan: /x.md"]), (again, False))
        second = self.ENTRY.replace("inbox:a", "inbox:b")
        both, _ = lt.todo_upsert_text(again, "inbox:b", second, [])
        self.assertEqual(both, again + second + "\n")
        self.assertTrue(both.startswith(self.OPERATOR))
        self.assertEqual(lt.todo_upsert_text(None, "inbox:a", self.ENTRY, []),
                         ("## From Wireline\n\n" + self.ENTRY + "\n", True))
        for bad in ("- [ ] **Card** no marker", self.ENTRY + "\nsecond line"):
            with self.assertRaises(lt.ProjectDeliveryError):
                lt.todo_upsert_text(None, "inbox:a", bad, [])

    def test_local_write_creates_docs_and_keeps_the_operator_bytes(self):
        self.assertTrue(project_delivery.upsert_project_todo(self.target, "inbox:a", self.ENTRY, ["Proposal: p"]))
        self.assertEqual(self.todo.read_text(), "## From Wireline\n\n" + self.ENTRY + "\n  Proposal: p\n")
        self.todo.write_text(self.OPERATOR)
        self.assertTrue(project_delivery.upsert_project_todo(self.target, "inbox:a", self.ENTRY, []))
        self.assertFalse(project_delivery.upsert_project_todo(self.target, "inbox:a", self.ENTRY, []))
        self.assertEqual(self.todo.read_text(), self.OPERATOR + "\n## From Wireline\n\n" + self.ENTRY + "\n")
        self.assertFalse((self.todo.parent / "WIRELINE.md").exists())

    def test_remote_helper_writes_todo_md_and_the_response_is_checked(self):
        payload = {"root": str(self.root), "repo": "repo",
                   "todo": {"result_id": "inbox:a", "entry": self.ENTRY, "lines": ["Plan: /x.md"]}}
        outputs: list[str] = []
        script = project_delivery._remote_stdin(project_delivery._REMOTE_WRITE_PROGRAM, payload)
        exec(script, {"print": lambda value: outputs.append(str(value))})
        exec(script, {"print": lambda value: outputs.append(str(value))})
        self.assertEqual([json.loads(o) for o in outputs], [{"ok": True, "wrote": True, "added": True},
                                                            {"ok": True, "wrote": False, "added": False}])
        self.assertEqual(self.todo.read_text(), "## From Wireline\n\n" + self.ENTRY + "\n  Plan: /x.md\n")
        self.assertFalse((self.todo.parent / "WIRELINE.md").exists())
        workstation = ProjectTarget(key="workstation:repo", name="repo", host="workstation",
                                    root=Path("/opt/projects"), ssh_target="workstation")
        remote = FakeRun(completed('{"ok":true,"wrote":true,"added":true}'))
        self.assertTrue(project_delivery.upsert_project_todo(workstation, "inbox:a", self.ENTRY, ["x"], run=remote))
        args, kwargs = remote.calls[0]
        self.assertEqual(args[-3:], ["workstation", "python3", "-"])
        encoded = str(kwargs["input"]).rsplit('b64decode("', 1)[1].split('"', 1)[0]
        self.assertEqual(json.loads(base64.b64decode(encoded)),
                         {"root": "/opt/projects", "repo": "repo",
                          "todo": {"result_id": "inbox:a", "entry": self.ENTRY, "lines": ["x"]}})
        with self.assertRaisesRegex(ProjectDeliveryError, "invalid to-do response"):
            project_delivery.upsert_project_todo(
                workstation, "inbox:a", self.ENTRY, [], run=FakeRun(completed('{"ok":true,"wrote":true}')))


def setUpModule():
    # These tests model the server as this host; never depend on the machine's hostname.
    # Assigned, not mock-patched: some tests call mock.patch.stopall().
    from intel import project_delivery

    unittest.addModuleCleanup(setattr, project_delivery, "LOCAL_HOST", project_delivery.LOCAL_HOST)
    project_delivery.LOCAL_HOST = "server"


if __name__ == "__main__":
    unittest.main()
