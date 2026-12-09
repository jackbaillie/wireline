"""`wireline.py setup` / intel.setup_wizard: answers -> configs/settings.env and config files the
loaders accept. Setup never reads, writes or asks for secrets, and never opens `.env`."""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import brief_engine, doctor, llm_backend, project_delivery, project_index, setup_wizard
from intel.envfile import SETTINGS_FILE, load_settings, parse_env_value, read_env_file
from intel.sources import load_config

REPO = Path(__file__).resolve().parents[1]
SECRET = "sk-test-secret-value-123"
#: What the user put in `.env` themselves; setup must leave it byte-identical and never open it.
USER_DOTENV = f"OPENROUTER_API_KEY={SECRET}\nTELEGRAM_BOT_TOKEN=123:telegram-secret\n"


def make_root(base: Path) -> Path:
    """A temp copy of the repo layout init writes into."""
    root = base / "wireline"
    (root / "configs").mkdir(parents=True)
    for name in ("sources.example.json", "profile.example.md", "about-me.example.md",
                 "collections.json", "project-hosts.example.json", "projects.example.json"):
        shutil.copy(REPO / "configs" / name, root / "configs" / name)
    shutil.copy(REPO / ".env.example", root / ".env.example")
    return root


def make_repo(parent: Path, name: str) -> Path:
    path = parent / name
    (path / ".git").mkdir(parents=True, exist_ok=True)
    return path


def git_repo(parent: Path, name: str, days_ago: list[int], files: dict[str, str] | None = None) -> Path:
    """A real Git checkout with one commit per entry of ``days_ago``."""
    path = parent / name
    path.mkdir(parents=True)
    for rel, text in (files or {}).items():
        (path / rel).write_text(text)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.org",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    now = datetime.now(timezone.utc)
    for days in sorted(days_ago, reverse=True):
        stamp = (now - timedelta(days=days)).isoformat()
        env = {**os.environ, "GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp}
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", f"{days}d"], check=True, env=env)
    return path


def tracked_repo(path: Path, tracked: dict[str, str | bytes], untracked: dict[str, str] | None = None,
                 links: dict[str, Path] | None = None) -> Path:
    """A Git checkout with ``tracked`` files (and ``links`` symlinks) committed, ``untracked`` not."""
    for rel, text in {**tracked, **(untracked or {})}.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text if isinstance(text, bytes) else text.encode())
    for rel, target in (links or {}).items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).symlink_to(target)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.org",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-f", "--", *tracked, *(links or {})], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "files"], check=True)
    return path


def answers(projects_dir: Path) -> dict:
    return {
        "model": {"access": "api", "provider": "openrouter", "model": "vendor/analysis-1",
                  "scoring": {"model": "vendor/cheap-1"}},
        "about": {"who": "Backend engineer who reads news in the morning.",
                  "working_on": ["orchard scheduler"], "interrupt": ["CVE in sqlite"],
                  "can_wait": ["conference talks"], "avoid": ["celebrity gossip"]},
        "interests": {"context": "Practical engineering signal.", "high": ["SQLite internals"],
                      "strong": ["Python packaging"], "low": ["hardware"], "noise": ["listicles"]},
        "projects": [{"path": str(make_repo(projects_dir, "orchard")),
                      "purpose": "Fruit-tree care scheduler; job queues and SQLite help."}],
        "sources": {"rss": ["https://example.org/feed.xml"]},
        "delivery": {"telegram": {"chat_id": "-100123"}},
    }


@contextlib.contextmanager
def dotenv_never_opened():
    """Fail the test if this process opens any file named `.env`."""
    real_open, real_os_open = builtins.open, os.open

    def is_dotenv(file) -> bool:
        return isinstance(file, (str, bytes, os.PathLike)) and Path(os.fsdecode(file)).name == ".env"

    def guarded_open(file, *args, **kwargs):
        if is_dotenv(file):
            raise AssertionError(f"setup opened {file}")
        return real_open(file, *args, **kwargs)

    def guarded_os_open(path, *args, **kwargs):
        if is_dotenv(path):
            raise AssertionError(f"setup opened {path}")
        return real_os_open(path, *args, **kwargs)

    with mock.patch("builtins.open", guarded_open), mock.patch("io.open", guarded_open), \
            mock.patch("os.open", guarded_os_open):
        yield


class Quiet(setup_wizard.Unattended):
    def __init__(self, force: bool = False) -> None:
        super().__init__(force=force, out=self._record)
        self.lines: list[str] = []

    def _record(self, text: str) -> None:
        self.lines.append(text)


class EnvValueTests(unittest.TestCase):
    def test_round_trip_through_the_stack_parser(self) -> None:
        for value in ("plain", "", "#ff0000", "a # b", " padded ", "'quoted'", 'say "hi"', "x=y"):
            with self.subTest(value=value):
                self.assertEqual(parse_env_value(setup_wizard.format_env_value(value)), value)

    def test_rejects_line_breaks(self) -> None:
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.format_env_value("a\nb")


class MergeSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.path = self.tmp / "configs" / "settings.env"

    def test_creates_with_header_and_appends_new_keys(self) -> None:
        setup_wizard.merge_settings(self.path, {"LLM_BACKEND": "cli", "NEW": "1"}, Quiet())
        self.assertEqual(read_env_file(self.path), {"LLM_BACKEND": "cli", "NEW": "1"})
        self.assertIn("Keys and tokens go in .env", self.path.read_text())

    def test_existing_values_need_confirmation_except_the_approved_model_keys(self) -> None:
        self.path.parent.mkdir()
        self.path.write_text("# mine\nLLM_MODEL=old\nEMAIL_TO=a@example.org\nKEEP=me\n")
        written = setup_wizard.merge_settings(
            self.path, {"LLM_MODEL": "m-1", "EMAIL_TO": "b@example.org"}, Quiet(force=False),
            model_keys=frozenset({"LLM_MODEL"}))
        self.assertEqual(written, {"LLM_MODEL": "m-1"})
        self.assertEqual(read_env_file(self.path),
                         {"LLM_MODEL": "m-1", "EMAIL_TO": "a@example.org", "KEEP": "me"})
        self.assertIn("# mine", self.path.read_text())
        setup_wizard.merge_settings(self.path, {"EMAIL_TO": "b@example.org"}, Quiet(force=True))
        self.assertEqual(read_env_file(self.path)["EMAIL_TO"], "b@example.org")


class ModelEnvTests(unittest.TestCase):
    def test_cli_subscription(self) -> None:
        for access in setup_wizard.CLI_ACCESS:
            with self.subTest(access=access):
                env = setup_wizard.model_env({"access": access})
                self.assertEqual((env["LLM_BACKEND"], env["LLM_CLI"], env["LLM_MODEL"]), ("cli", access, ""))
                # A preset chosen in setup wins over a leftover custom command line.
                with mock.patch.dict(os.environ, {"LLM_CLI_COMMAND": "old-agent --print"}), \
                        setup_wizard.scoped_env(env):
                    self.assertEqual(llm_backend._cli_command()[0].argv[0], access)
                with mock.patch.dict(os.environ, env, clear=True):
                    self.assertEqual(llm_backend.configuration_error(which=lambda name: f"/bin/{name}"), "")

    def test_cli_with_api_scoring(self) -> None:
        env = setup_wizard.model_env({"access": "codex", "scoring": {
            "backend": "api", "provider": "gemini", "model": "gemini-x"}})
        self.assertEqual(env["SCORING_BACKEND"], "api")
        self.assertEqual((env["LLM_PROVIDER"], env["SCORING_MODEL"]), ("gemini", "gemini-x"))
        self.assertEqual(doctor.needed_secrets(env), [("GEMINI_API_KEY", "LLM_API_KEY")])
        with mock.patch.dict(os.environ, {**env, "GEMINI_API_KEY": "k"}, clear=True):
            self.assertEqual(llm_backend.configuration_error("scoring"), "")
            self.assertEqual(llm_backend.configuration_error("analysis", which=lambda _: "/bin/codex"), "")

    def test_api_needs_pinned_model_and_never_takes_a_key(self) -> None:
        for spec in ({"access": "api", "provider": "openrouter"},
                     {"access": "api", "model": "vendor/model-latest"},
                     {"access": "api", "provider": "custom", "model": "m"},
                     {"access": "api", "model": "m", "api_key": "k"},
                     {"access": "api", "model": "m", "scoring": {"backend": "api"}},
                     {"access": "nope"}):
            with self.subTest(spec=spec), self.assertRaises(setup_wizard.SetupError):
                setup_wizard.model_env(spec)
        env = setup_wizard.model_env({"access": "api", "model": "m"})
        self.assertFalse(any("KEY" in key for key in env))

    def test_custom_provider_key_optional(self) -> None:
        env = setup_wizard.model_env({"access": "api", "provider": "custom",
                                      "api_base": "http://127.0.0.1:8000/v1", "model": "local-1"})
        self.assertEqual(doctor.needed_secrets(env), [])
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(llm_backend.configuration_error(), "")


class ApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = make_root(self.tmp)
        self.projects = self.tmp / "code"
        self.projects.mkdir()
        self.dotenv = self.root / ".env"
        self.dotenv.write_text(USER_DOTENV)

    def assert_loaders_accept(self) -> None:
        configs = self.root / "configs"
        self.assertEqual(self.dotenv.read_text(), USER_DOTENV)
        settings_text = (self.root / SETTINGS_FILE).read_text()
        for secret in (SECRET, "telegram-secret", "API_KEY", "BOT_TOKEN"):
            self.assertNotIn(secret, settings_text)
        with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
            load_settings(self.root)
            self.assertEqual(llm_backend.configuration_error("analysis"), "")
            self.assertEqual(llm_backend.configuration_error("scoring"), "")
            self.assertEqual(llm_backend.model("scoring"), "vendor/cheap-1")
            self.assertNotIn("BRIEFS_ENABLED", os.environ)  # full reads are on by default
            self.assertEqual(os.environ["TELEGRAM_ENABLED"], "1")
            self.assertEqual(doctor.check_secrets().status, doctor.OK)
            projects_root = project_delivery.default_projects_root()
        self.assertEqual(projects_root, self.projects.resolve())
        self.assertEqual(brief_engine.load_project_map(configs / "projects.json"),
                         {"orchard": "Fruit-tree care scheduler; job queues and SQLite help."})
        hosts = configs / "project-hosts.json"
        project_delivery.load_host_config(hosts)
        found = project_delivery.discover_project_targets(projects_root, hosts)
        self.assertEqual(([t.name for t in found.targets], found.errors), (["orchard"], {}))
        sources = load_config(configs / "sources.json")
        self.assertIn("https://example.org/feed.xml", [f["url"] for f in sources["rss"]["feeds"]])
        example = json.loads((configs / "sources.example.json").read_text())
        self.assertEqual(len(sources["rss"]["feeds"]), len(example["rss"]["feeds"]) + 1)
        headings = [l for l in (configs / "profile.example.md").read_text().splitlines() if l.startswith("## ")]
        profile = (configs / "profile.md").read_text()
        self.assertEqual([l for l in profile.splitlines() if l.startswith("## ")], headings)
        self.assertIn("- SQLite internals", profile)
        self.assertIn("- orchard — Fruit-tree care scheduler", profile)
        about = (configs / "about-me.md").read_text()
        self.assertIn("## What should interrupt me (urgent)\n- CVE in sqlite", about)

    def test_apply_writes_settings_and_names_the_secrets_without_opening_dotenv(self) -> None:
        with dotenv_never_opened():
            summary = setup_wizard.apply(self.root, answers(self.projects), Quiet())
        self.assert_loaders_accept()
        text = "\n".join(summary)
        self.assertNotIn(SECRET, text)
        self.assertIn("OPENROUTER_API_KEY (or LLM_API_KEY)", text)
        self.assertIn("TELEGRAM_BOT_TOKEN", text)
        self.assertIn(f"{SETTINGS_FILE}: TELEGRAM_CHAT_ID_PUSH = '-100123'", summary)

    def test_cli_non_interactive_setup(self) -> None:
        path = self.tmp / "answers.json"
        path.write_text(json.dumps(answers(self.projects)))
        proc = subprocess.run([sys.executable, str(REPO / "wireline.py"), "setup", "--root", str(self.root),
                               "--answers", str(path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(SECRET, proc.stdout + proc.stderr)
        self.assertIn("put in .env yourself", proc.stdout)
        self.assert_loaders_accept()

    def test_answers_carrying_secrets_are_refused(self) -> None:
        for patch, var in ((("model", "api_key"), "openrouter key"),
                           (("delivery", "telegram", "bot_token"), "TELEGRAM_BOT_TOKEN"),
                           (("delivery", "discord", "webhook_url"), "DIGEST_WEBHOOK_URL")):
            data = answers(self.projects)
            target = data
            for key in patch[:-1]:
                target = target.setdefault(key, {})
            target[patch[-1]] = "synthetic-secret"
            with self.subTest(patch=patch), self.assertRaises(setup_wizard.SetupError) as caught:
                setup_wizard.apply(self.root, data, Quiet())
            self.assertIn(var, str(caught.exception))
            self.assertNotIn("synthetic-secret", str(caught.exception))
        self.assertFalse((self.root / SETTINGS_FILE).exists())
        self.assertEqual(self.dotenv.read_text(), USER_DOTENV)

    def test_model_reconfiguration_is_one_decision(self) -> None:
        settings = self.root / SETTINGS_FILE
        old = {"LLM_BACKEND": "api", "LLM_PROVIDER": "custom", "LLM_MODEL": "old-model",
               "LLM_API_BASE": "https://old.example/v1"}
        model = {"access": "api", "provider": "openai", "model": "new-model"}
        settings.write_text("".join(f"{k}={v}\n" for k, v in old.items()))
        prompts: list[str] = []
        console = setup_wizard.Console(input_fn=lambda prompt: prompts.append(prompt) or "n",
                                       out=prompts.append)
        setup_wizard.apply(self.root, {"model": model}, console)
        retained = read_env_file(settings)
        self.assertEqual({key: retained[key] for key in old}, old)
        self.assertTrue(any("model configuration" in prompt for prompt in prompts))

        setup_wizard.apply(self.root, {"model": model}, Quiet(force=True))
        changed = read_env_file(settings)
        self.assertEqual((changed["LLM_PROVIDER"], changed["LLM_API_BASE"], changed["LLM_MODEL"]),
                         ("openai", "", "new-model"))

    def test_existing_files_kept_without_force(self) -> None:
        (self.root / "configs" / "profile.md").write_text("mine\n")
        (self.root / "configs" / "projects.json").write_text(json.dumps({"other": "Other project."}))
        setup_wizard.apply(self.root, answers(self.projects), Quiet(force=False))
        self.assertEqual((self.root / "configs" / "profile.md").read_text(), "mine\n")
        self.assertEqual(set(brief_engine.load_project_map(self.root / "configs" / "projects.json")),
                         {"other", "orchard"})
        setup_wizard.apply(self.root, answers(self.projects), Quiet(force=True))
        self.assertIn("## Context for the scorer", (self.root / "configs" / "profile.md").read_text())

    def test_invalid_answers_write_nothing(self) -> None:
        data = answers(self.projects)
        data["sources"]["rss"] = ["ftp://example.org/feed"]
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.apply(self.root, data, Quiet())
        self.assertFalse((self.root / SETTINGS_FILE).exists())

    def test_projects_must_share_one_parent(self) -> None:
        other = self.tmp / "elsewhere"
        projects = [{"path": str(make_repo(self.projects, "a")), "purpose": "A."},
                    {"path": str(make_repo(other, "b")), "purpose": "B."}]
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.project_entries(projects)
        plain = self.projects / "notgit"
        plain.mkdir()
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.project_entries([{"path": str(plain), "purpose": "X."}])

    def test_draft_profile_uses_the_model_with_the_new_settings(self) -> None:
        seen = {}

        def fake_complete(prompt, *, purpose, timeout):
            seen.update(purpose=purpose, backend=os.environ.get("LLM_BACKEND"),
                        model=os.environ.get("LLM_MODEL"), prompt=prompt)
            return True, "```markdown\n# Interest Profile\n\n## Context for the scorer\nDrafted.\n```", ""

        before = os.environ.get("LLM_MODEL")
        data = {**answers(self.projects), "draft_profile": True}
        io = Quiet()
        # In-process test double: the key the child process would load from .env.
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            setup_wizard.apply(self.root, data, io, complete=fake_complete)
        self.assertEqual((seen["purpose"], seen["backend"], seen["model"]), ("setup", "api", "vendor/analysis-1"))
        self.assertIn("SQLite internals", seen["prompt"])
        self.assertEqual(os.environ.get("LLM_MODEL"), before)
        self.assertEqual((self.root / "configs" / "profile.md").read_text(),
                         "# Interest Profile\n\n## Context for the scorer\nDrafted.\n")
        self.assertTrue(any("model draft" in line for line in io.lines))

    def test_failed_draft_keeps_plain_profile(self) -> None:
        data = {**answers(self.projects), "draft_profile": True}
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            setup_wizard.apply(self.root, data, Quiet(), complete=lambda *a, **k: (False, "", "boom"))
        self.assertIn("- SQLite internals", (self.root / "configs" / "profile.md").read_text())


class ChildModelTests(unittest.TestCase):
    """Without an injected model, setup's model requests run in a child process that loads
    `.env` as the pipeline does; setup's own process never opens it."""

    def test_child_uses_dotenv_settings_setup_never_reads(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        root = make_root(tmp)
        fake = tmp / "fake_cli.py"
        fake.write_text("import os, sys\nsys.stdin.read()\nprint('OK' if os.environ.get('LLM_API_KEY') is None else 'leak')\n")
        (root / SETTINGS_FILE).write_text(f"INTEL_STATE_DIR={tmp / 'state'}\n")
        before = f"LLM_BACKEND=cli\nLLM_CLI_COMMAND={sys.executable} {fake}\nLLM_API_KEY=synthetic\n"
        (root / ".env").write_text(before)
        with dotenv_never_opened():
            model = setup_wizard.SetupModel.usable(root, {})
            self.assertIsNotNone(model)
            self.assertEqual(model(doctor.PING_PROMPT, purpose="doctor", timeout=60), (True, "OK", ""))
            self.assertIsNone(setup_wizard.SetupModel(root, {"LLM_BACKEND": "", "LLM_MODEL": ""}).problem())
        self.assertEqual((root / ".env").read_text(), before)


class FakeModel:
    """Stands in for ``llm_backend.complete``: answers the ping, project drafts and gap questions."""

    def __init__(self, questions: tuple[str, ...] = ("Which project matters most?",)) -> None:
        self.purposes: list[str] = []
        self.questions = questions

    def __call__(self, prompt, *, purpose, timeout):
        self.purposes.append(purpose)
        if prompt == doctor.PING_PROMPT:
            return True, "OK", ""
        if "\nPROJECT: " in prompt:
            name = prompt.split("\nPROJECT: ", 1)[1].split("\n", 1)[0]
            return True, json.dumps({"description": f"{name} does useful things.", "stack": ["Python"],
                                     "external_apis": ["GitHub API"],
                                     "news_triggers": [f"{name} upstream releases"]}), ""
        return True, json.dumps({"questions": list(self.questions)}), ""


def scripted(replies: list[str]) -> tuple[setup_wizard.Console, list[str]]:
    lines: list[str] = []
    queue = iter(replies)

    def answer(prompt: str) -> str:
        lines.append(prompt)
        return next(queue)

    return setup_wizard.Console(input_fn=answer, out=lines.append), lines


def no_run(*args, **kwargs):
    raise AssertionError(f"unexpected command: {args}")


class SetupFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = make_root(self.tmp)
        self.code = self.tmp / "code"

    def snapshot(self) -> dict[str, bytes]:
        return {str(p.relative_to(self.root)): p.read_bytes() for p in sorted(self.root.rglob("*")) if p.is_file()}

    def test_full_interactive_setup(self) -> None:
        git_repo(self.code, "orchard", [1, 2], {"requirements.txt": "flask>=3\nrequests\n"})
        git_repo(self.code, "market-desk", [40])
        model = FakeModel()
        console, lines = scripted([
            "", "1", "", "n",                          # 1 model: claude, CLI default, no scoring model
            "", str(self.code), "", "all",             # 2 projects: type the folder, pick both
            "", "", "",                                # 3 index: keep both drafts
            "", "I build web apps.", "", "outages", "", "", "",
            "Practical signal.", "sqlite", "", "", "", "", "n", "", "n",  # 4 about you
            "", "orchard",                             # 5 one gap question answered
            "", "maybe", "y",                          # 6 review; unclear answer asks again, then write
            "",                                        # 7 doctor (no project discovery)
        ])
        with mock.patch.object(project_delivery, "discover_project_targets",
                               side_effect=AssertionError("discovered")), \
                mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
            setup_wizard.run_setup(self.root, console, complete=model,
                                   which=lambda name: None if name == "gh" else f"/bin/{name}")
        self.assertEqual(model.purposes, ["doctor", "setup", "setup", "setup"])
        env = read_env_file(self.root / SETTINGS_FILE)
        self.assertEqual((env["LLM_BACKEND"], env["LLM_CLI"], env["PROJECTS_DIR"]),
                         ("cli", "claude", str(self.code.resolve())))
        projects = json.loads((self.root / "configs" / "projects.json").read_text())
        self.assertEqual(projects["_scan_roots"], [str(self.code.resolve())])
        routing = brief_engine.load_project_map(self.root / "configs" / "projects.json")
        self.assertEqual(sorted(routing), ["market-desk", "orchard"])
        self.assertIn("orchard upstream releases", routing["orchard"])
        record = projects["_index"]["orchard"]
        self.assertEqual((record["dependencies"], record["activity"]["commits_30d"], record["fileable"]),
                         (["flask", "requests"], 2, True))
        about = (self.root / "configs" / "about-me.md").read_text()
        self.assertIn("- Which project matters most? — orchard", about)
        listing = "\n".join(lines)
        self.assertLess(listing.index("orchard"), listing.index("market-desk"))
        self.assertLess(listing.index("  Sending the model:"), listing.index("  orchard: orchard does useful things."))
        self.assertIn("  Tracked files only; nothing from .env, key, certificate or credential files", listing)

    def test_interactive_setup_names_secrets_and_never_opens_dotenv(self) -> None:
        (self.root / ".env").write_text(USER_DOTENV)
        console, lines = scripted([
            "", "5", "1", "vendor/m-1", "n", "s",      # 1 model: api, openrouter; no key -> skip
            "s",                                       # 2 projects
            "", *[""] * 11, "y", "y", "-100", "y", "a@example.org", "1", "", "y",  # 4 delivery
            "",                                        # 5 gaps: no model
            "", "y",                                   # 6 write
            "s",                                       # 7 doctor
        ])
        with dotenv_never_opened(), mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
            setup_wizard.run_setup(self.root, console, complete=FakeModel(), run=no_run, which=lambda _: None)
        shown = "\n".join(lines)
        for name in ("OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "RESEND_API_KEY", "DIGEST_WEBHOOK_URL"):
            self.assertIn(f"Put {name}=<", shown)
        self.assertIn("put OPENROUTER_API_KEY=<your key> in .env", shown)
        self.assertEqual((self.root / ".env").read_text(), USER_DOTENV)
        settings = read_env_file(self.root / SETTINGS_FILE)
        self.assertEqual((settings["TELEGRAM_CHAT_ID_PUSH"], settings["EMAIL_TO"]), ("-100", "a@example.org"))
        self.assertFalse(any(word in key for key in settings for word in ("TOKEN", "KEY", "WEBHOOK")))

    def test_skipping_every_step_leaves_files_untouched(self) -> None:
        (self.root / SETTINGS_FILE).write_text("LLM_BACKEND=cli\nLLM_CLI=codex\n")
        (self.root / "configs" / "about-me.md").write_text("# About me\nmine\n")
        (self.root / "configs" / "projects.json").write_text('{"other": "Other project."}\n')
        before = self.snapshot()
        console, lines = scripted(["s", "s", "s", "s", "s", "s"])
        setup_wizard.run_setup(self.root, console, complete=FakeModel(), run=no_run, which=lambda _: None)
        self.assertEqual(self.snapshot(), before)
        notes = "\n".join(lines)
        for step in ("model", "projects", "about", "gaps"):
            self.assertIn(setup_wizard.STEP_FILES[step], notes)
        self.assertIn(setup_wizard.NOTHING_WRITTEN, notes)

    def test_write_prompt_needs_an_explicit_yes(self) -> None:
        console, lines = scripted(["", "maybe", "no"])
        self.assertFalse(setup_wizard._confirm_write(console))
        self.assertEqual(sum("Write these files?" in line for line in lines), 3)

    def test_index_skip_keeps_records_and_off_root_pick_parks_old_route(self) -> None:
        map_path = self.root / "configs" / "projects.json"
        map_path.write_text(json.dumps({"orchard": "Rich.", "_index": {"orchard": {
            "path": "/old/orchard", "description": "Rich.", "stack": ["Go"]}}}))
        repo = make_repo(self.code, "orchard")
        setup_wizard.apply(self.root, {"projects": [{"path": str(repo)}], "skip": ["index", "about"]}, Quiet())
        data = json.loads(map_path.read_text())
        self.assertEqual((data["orchard"], data["_index"]["orchard"]["stack"]), ("Rich.", ["Go"]))

        other = make_repo(self.tmp / "elsewhere", "orchard")
        setup_wizard.apply(self.root, {"projects": [{"path": str(other), "purpose": "Elsewhere.",
                                                     "fileable": False}], "skip": ["about"]}, Quiet())
        data = json.loads(map_path.read_text())
        self.assertEqual(brief_engine.load_project_map(map_path), {})
        self.assertEqual(data["_dormant"], {"orchard": "Rich."})
        self.assertEqual(data["_index"]["orchard"]["path"], str(other.resolve()))

    def test_no_scan_without_typed_folders(self) -> None:
        git_repo(self.code, "orchard", [1])
        console, lines = scripted(["s", "", "", "s", "s", "s", "s"])
        with mock.patch.object(project_index, "find_repos", side_effect=AssertionError("scanned")):
            setup_wizard.run_setup(self.root, console, complete=FakeModel(), run=no_run, which=lambda _: None)
        self.assertIn("No folder typed, so nothing was scanned.", lines)
        self.assertFalse((self.root / "configs" / "projects.json").exists())

    def test_unattended_skip_keeps_skipped_files(self) -> None:
        (self.root / SETTINGS_FILE).write_text("LLM_BACKEND=cli\nLLM_CLI=codex\n")
        (self.root / "configs" / "about-me.md").write_text("mine\n")
        self.code.mkdir()
        data = {**answers(self.code), "skip": ["model", "about"]}
        summary = setup_wizard.apply(self.root, data, Quiet(force=True))
        env = read_env_file(self.root / SETTINGS_FILE)
        self.assertEqual((env["LLM_CLI"], "TELEGRAM_CHAT_ID_PUSH" in env), ("codex", False))
        self.assertEqual((self.root / "configs" / "about-me.md").read_text(), "mine\n")
        self.assertFalse((self.root / "configs" / "profile.md").exists())
        self.assertEqual(env["PROJECTS_DIR"], str(self.code.resolve()))
        self.assertTrue(any(line.startswith("skipped model:") for line in summary))
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.apply(self.root, {"skip": ["write"]}, Quiet())

    def test_unattended_project_without_purpose_is_described_by_the_model(self) -> None:
        repo = git_repo(self.code, "orchard", [1])
        data = {"model": {"access": "claude"}, "projects": [{"path": str(repo)}], "skip": ["about"]}
        with mock.patch("shutil.which", lambda name: f"/bin/{name}"):
            setup_wizard.apply(self.root, data, Quiet(), complete=FakeModel())
            routing = brief_engine.load_project_map(self.root / "configs" / "projects.json")
            self.assertIn("orchard does useful things.", routing["orchard"])
            (self.root / "configs" / "projects.json").unlink()
            with self.assertRaises(setup_wizard.SetupError):
                setup_wizard.apply(self.root, data, Quiet(), complete=lambda *a, **k: (False, "", "no login"))
        self.assertFalse((self.root / "configs" / "projects.json").exists())


class ProjectIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_scan_ranks_by_activity_and_skips_dependency_folders(self) -> None:
        code = self.tmp / "code"
        git_repo(code, "quiet", [60])
        git_repo(code, "busy", [1, 2, 3, 70])
        git_repo(code, "steady", [5, 6])
        git_repo(code / "tools" / "node_modules", "vendored", [1])
        git_repo(code / "a" / "b" / "c", "too-deep", [1])
        git_repo(code / "group", "nested", [100])
        found = setup_wizard.scan([code])
        self.assertEqual([r["name"] for r in found], ["busy", "steady", "quiet", "nested"])
        self.assertEqual([(r["activity"]["commits_30d"], r["activity"]["commits_90d"]) for r in found],
                         [(3, 4), (2, 2), (0, 1), (0, 0)])

    def test_material_sends_no_manifests_credentials_or_non_readme_files(self) -> None:
        repo = self.tmp / "repo"
        repo.mkdir()
        (repo / "README.private").write_text("private notes\n")
        (repo / "AGENTS.md").write_text(
            "Clone https://bob:hunter2@git.example/r.git\nAPI_KEY=abc123def456\n"
            f"token {'ghp_' + 'a' * 36}\nAuthorization: Bearer abcdefghijklmnop\n")
        (repo / "requirements.txt").write_text("--extra-index-url https://u:pw-in-url@x.example/s\nflask\n")
        listed = "README.private\0AGENTS.md\0requirements.txt\0"
        git = lambda argv, **kwargs: (subprocess.CompletedProcess(argv, 0, listed, "")
                                      if "ls-files" in argv else subprocess.CompletedProcess(argv, 128, "", ""))
        text = project_index.material(repo, project_index.plan(repo, run=git))
        prompt = project_index.index_prompt("repo", project_index.local_facts(repo, run=git), text)
        for secret in ("private notes", "hunter2", "abc123def456", "ghp_", "abcdefghijklmnop", "pw-in-url"):
            self.assertNotIn(secret, prompt)
        self.assertIn("flask", prompt)
        self.assertIn("git.example/r.git", prompt)

    def test_code_scan_never_opens_credentials_untracked_or_excluded_files(self) -> None:
        outside = self.tmp / "outside.py"
        outside.write_text("LEAK_SYMLINK = 1\n")
        repo = tracked_repo(self.tmp / "shop", {
            "README.md": "# Shop\n",
            "pyproject.toml": '[project]\nname = "shop"\ndependencies = ["flask"]\n'
                              '[project.scripts]\nshop = "shop.cli:main"\n',
            "shop/cli.py": "def main():\n    SAFE_CLI = 1\n",
            "shop/models.py": f"SAFE_MODELS = 1\nSTRIPE_API_KEY = 'sk-{'b' * 24}'\n",
            "config/settings.py": "SAFE_SETTINGS = 1\n",
            "config/secrets.yml": "LEAK_SECRETS_YML\n",
            "shop/credentials.py": "LEAK_CREDENTIALS = 1\n",
            "shop/token_store.py": "LEAK_TOKEN = 1\n",
            "shop/passwords.py": "LEAK_PASSWORDS = 1\n",
            "deploy/server.key": "LEAK_KEY\n", "deploy/site.pem": "LEAK_PEM\n",
            "deploy/release.keystore": "LEAK_KEYSTORE\n", "id_rsa": "LEAK_ID_RSA\n",
            "infra/prod.tfvars": "LEAK_TFVARS\n",
            "package-lock.json": "LEAK_NPM_LOCK\n", "poetry.lock": "LEAK_POETRY_LOCK\n",
            "static/app.min.js": "LEAK_MINIFIED\n", "shop/api_pb2.py": "LEAK_GENERATED\n",
            "vendor/lib.py": "LEAK_VENDOR\n", "node_modules/pkg/index.js": "LEAK_NODE\n",
            ".github/workflows/ci.py": "LEAK_HIDDEN_DIR\n", "shop/.hidden.py": "LEAK_HIDDEN\n",
            ".env.example": "LEAK_ENV_EXAMPLE\n",
            "shop/big.py": "LEAK_BIG\n" + "x = 1\n" * (project_index.SOURCE_MAX_BYTES // 6 + 1),
            "shop/logo.png": b"LEAK_PNG\x89PNG",
            "shop/blob.py": b"LEAK_BINARY\x00\x01",
        }, untracked={".env": "LEAK_ENV=1\n", "shop/scratch.py": "LEAK_UNTRACKED = 1\n",
                      "CLAUDE.md": "LEAK_UNTRACKED_AGENT_DOC\n"},
            links={"shop/linked.py": outside, "docs/outside.md": outside})
        opened: list[str] = []
        real_open = Path.open

        def recording_open(path, *args, **kwargs):
            opened.append(os.path.relpath(path, repo))
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", recording_open), dotenv_never_opened():
            facts = project_index.local_facts(repo)
            scan = project_index.plan(repo)
            prompt = project_index.index_prompt("shop", facts, project_index.material(repo, scan))
        self.assertEqual(sorted(set(opened)), ["README.md", "config/settings.py", "pyproject.toml",
                                               "shop/blob.py", "shop/cli.py", "shop/models.py"])
        self.assertEqual(scan.sources[0], "shop/cli.py")
        self.assertNotIn("LEAK", prompt)
        self.assertNotIn("b" * 24, prompt)
        for shown in ("SAFE_CLI", "SAFE_MODELS", "SAFE_SETTINGS", "flask", "secrets.yml"):
            self.assertIn(shown, prompt)
        for hidden in ("scratch.py", ".github", ".env", "vendor", "node_modules", ".hidden.py"):
            self.assertNotIn(hidden, prompt)

    def test_source_picks_entry_points_then_largest_non_test_files(self) -> None:
        repo = tracked_repo(self.tmp / "pick", {
            "pyproject.toml": '[project]\nname = "pick"\n[project.scripts]\npick = "pkg.tool:run"\n',
            "pkg/tool.py": "# tool\n", "app.py": "# app\n", "pkg/server.py": "# server\n",
            "deep/a/b/index.js": "// index\n", "pkg/engine.py": "#" * 5000, "pkg/util.py": "#" * 3000,
            "pkg/tiny.py": "#", "tests/test_engine.py": "#" * 9000, "pkg/engine_test.go": "#" * 9000,
            "tests/app.py": "# test app\n", "docs/conf.py": "#" * 8000,
        })
        scan = project_index.plan(repo)
        self.assertEqual(scan.sources, ("pkg/tool.py", "app.py", "pkg/server.py", "deep/a/b/index.js",
                                        "pkg/engine.py", "pkg/util.py", "pkg/tiny.py"))
        self.assertEqual(project_index.plan(repo), scan)

    def test_a_large_project_stays_inside_the_prompt_budget(self) -> None:
        files: dict[str, str | bytes] = {
            "README.md": "readme words " * 5000, "AGENTS.md": "agent rules " * 5000,
            **{f"docs/guide{n}.md": f"# Guide {n}\n## Part\n" for n in range(60)},
            **{f"src/handlers/h{n:03}.py": "x = 1\n" * 2000 for n in range(300)},
            **{f"src/areas/area{n}/mod.py": "y = 2\n" for n in range(400)},
        }
        repo = tracked_repo(self.tmp / "big", files)
        scan = project_index.plan(repo)
        text = project_index.material(repo, scan)
        prompt = project_index.index_prompt("big", project_index.local_facts(repo), text)
        self.assertLess(len(prompt), project_index.PROMPT_MAX)
        self.assertEqual(len(scan.sources), project_index.SOURCE_FILES)
        self.assertIn("  handlers/ (300 files: 300 .py)", text)
        self.assertIn("  areas/ (400 files: 400 .py)", text)

    def test_drafted_description_and_routing_paragraph_are_bounded(self) -> None:
        reply = json.dumps({"description": " ".join(f"Sentence {n} says one thing." for n in range(60)),
                            "news_triggers": [f"upstream change number {n}" for n in range(30)]})
        fields = project_index.draft_fields(reply)
        self.assertLessEqual(len(fields["description"]), project_index.DESCRIPTION_MAX)
        self.assertTrue(fields["description"].startswith("Sentence 0 says one thing."))
        self.assertTrue(fields["description"].endswith("Sentence 59 says one thing."))
        paragraph = project_index.routing_paragraph(fields)
        self.assertLessEqual(len(paragraph), project_index.ROUTING_MAX)
        self.assertIn("Useful news: upstream change number 0;", paragraph)

    def test_refresh_diff(self) -> None:
        index = {"app": {"path": "/x/app", "dependencies": ["flask"]},
                 "old": {"path": "/x/old", "dependencies": []},
                 "gone": {"path": "/x/gone", "dependencies": []},
                 "parked": {"path": "/x/parked", "dependencies": []}}
        active = {"commits_90d": 3}
        scanned = [{"name": "app", "path": "/x/app", "dependencies": ["flask", "httpx"], "activity": active},
                   {"name": "old", "path": "/x/old", "dependencies": [], "activity": {"commits_90d": 0}},
                   {"name": "parked", "path": "/x/parked", "dependencies": [], "activity": {"commits_90d": 0}},
                   {"name": "fresh", "path": "/x/fresh", "dependencies": [], "activity": active}]
        matches = project_index.match_checkouts(index, scanned, lambda *a: False)
        diff = project_index.refresh_diff(index, scanned, matches, dormant={"parked"})
        self.assertEqual(diff.changed, {"app": (["httpx"], [])})
        self.assertEqual((list(diff.new), diff.inactive, diff.missing), (["fresh"], ["old"], ["gone"]))


class RefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = make_root(self.tmp)
        code = self.tmp / "code"
        app = git_repo(code, "app", [1], {"requirements.txt": "flask\nhttpx\n"})
        old = git_repo(code, "old", [200])
        git_repo(code, "fresh", [1])
        self.map = self.root / "configs" / "projects.json"
        self.map.write_text(json.dumps({
            "app": "App.", "old": "Old.", "gone": "Gone.", "_scan_roots": [str(code)],
            "_index": {"app": {"path": str(app.resolve()), "dependencies": ["flask"]},
                       "old": {"path": str(old.resolve()), "dependencies": []},
                       "gone": {"path": str(code / "gone"), "dependencies": []}}}))

    def test_refresh_shows_changes_and_writes_only_on_approval(self) -> None:
        before = self.map.read_text()
        io = Quiet(force=False)
        self.assertEqual(setup_wizard.refresh(self.root, io), [])
        self.assertEqual(self.map.read_text(), before)
        shown = "\n".join(io.lines)
        for needle in ("new:      fresh", "changed:  app  dependencies +httpx", "inactive: old",
                       "missing:  gone"):
            self.assertIn(needle, shown)

        setup_wizard.refresh(self.root, Quiet(force=True))
        data = json.loads(self.map.read_text())
        self.assertEqual(data["_index"]["app"]["dependencies"], ["flask", "httpx"])
        self.assertEqual(data["_dormant"], {"old": "Old.", "gone": "Gone."})
        self.assertEqual(brief_engine.load_project_map(self.map), {"app": "App."})
        self.assertNotIn("fresh", data["_index"])

    def test_refresh_needs_stored_folders(self) -> None:
        self.map.write_text('{"app": "App."}')
        with self.assertRaises(setup_wizard.SetupError):
            setup_wizard.refresh(self.root, Quiet())

    def test_refresh_matches_by_path_and_asks_before_substituting(self) -> None:
        first = git_repo(self.tmp / "a", "app", [1], {"requirements.txt": "flask\n"})
        second = git_repo(self.tmp / "b", "app", [1], {"requirements.txt": "django\n"})
        self.map.write_text(json.dumps({
            "app": "App.", "_scan_roots": [str(self.tmp / "a"), str(self.tmp / "b")],
            "_index": {"app": {"path": str(second.resolve()), "dependencies": ["django"]}}}))
        self.assertEqual(setup_wizard.refresh(self.root, Quiet(force=True)), [])

        shutil.rmtree(second)
        before = self.map.read_text()
        io = Quiet(force=False)
        self.assertEqual(setup_wizard.refresh(self.root, io), [])
        self.assertEqual(self.map.read_text(), before)
        self.assertIn("  missing:  app  checkout not found under the scan folders", io.lines)

        setup_wizard.refresh(self.root, Quiet(force=True))
        record = json.loads(self.map.read_text())["_index"]["app"]
        self.assertEqual((record["path"], record["dependencies"]), (str(first.resolve()), ["flask"]))


class EntryPointTests(unittest.TestCase):
    def test_help(self) -> None:
        for argv in (["--help"], ["setup", "--help"], ["doctor", "--help"], ["run", "--help"]):
            with self.subTest(argv=argv):
                proc = subprocess.run([sys.executable, str(REPO / "wireline.py"), *argv],
                                      capture_output=True, text=True, timeout=60)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout)

    def test_run_stops_at_first_failing_stage(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("wireline_entry", REPO / "wireline.py")
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(Path(argv[1]).name)
            # research (call 2) fails without stopping the run; select + brief (call 4) stops it
            return subprocess.CompletedProcess(argv, {2: 1, 4: 3}.get(len(calls), 0))

        with mock.patch.object(entry.subprocess, "run", fake_run), \
                mock.patch.object(entry, "_x_configured", lambda _: False):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = entry.main(["run", "--hours", "6"])
        self.assertEqual((code, calls), (3, ["agent_reports.py", "research.py", "collect.py",
                                             "inbox_analyze.py"]))

        calls.clear()
        with mock.patch.object(entry.subprocess, "run", lambda argv, **k: calls.append(argv) or
                               subprocess.CompletedProcess(argv, 0)), \
                mock.patch.object(entry, "_x_configured", lambda _: False):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(entry.main(["run", "--no-brief"]), 0)
        self.assertEqual([Path(c[1]).name for c in calls],
                         ["agent_reports.py", "research.py", "collect.py", "triage.py",
                          "wiki_update.py"])
        self.assertEqual(calls[2][2:], ["--hours", "24", "--no-x"])


if __name__ == "__main__":
    unittest.main()
