"""`wireline.py setup`: an agent-assisted setup that writes non-secret settings and the personal
config files. It never reads, writes or asks for keys and tokens, and never opens `.env`.

Seven titled steps, each skippable with an explicit `s` (a skipped step leaves its files untouched
and names the file to fill in yourself): 1. model (choose a backend, then one real ping);
2. find your projects (typed folders only; Git checkouts ranked by activity, optionally your
GitHub repos via `gh`); 3. index each picked project (bounded docs, tracked-file list and the
start of a few source files -> the model drafts a one-paragraph description, stack, external APIs
and the news that affects it; dependencies come from the manifests); 4. about you (the interview:
role, interests, noise, interruptions, feeds, delivery; optional model-polished profile); 5. gap
questions from the model; 6. review every file
about to be written, then write; 7. offer `doctor`. `setup --refresh` rescans the stored folders
and shows new, changed (dependencies) and inactive projects before writing.

Every answer can also come from a JSON answers file or flags (``Unattended``), so the same write
path serves people, scripts and tests; ``"skip": [<step>, ...]`` skips steps there (``SKIPPABLE``).
Writes:

* `configs/settings.env` (``envfile.SETTINGS_FILE``): the non-secret settings (model backend, CLI
  and model IDs, provider, delivery addresses and chat IDs, PROJECTS_DIR), merged in place. A value
  already set there is replaced only after a yes (`--force` when unattended).
* `configs/about-me.md`, `configs/profile.md`: rendered from the answers, in the layout of the
  committed examples; optionally drafted by the chosen model (`llm_backend.complete`, purpose
  `setup`) and shown before writing.
* `configs/projects.json` (merged): the routing map `brief_engine.load_project_map` reads plus the
  project index and scan folders (`_index`, `_scan_roots`; schema in `intel.project_index`), and
  `configs/project-hosts.json` (only when missing) in the format `project_delivery` reads.
* `configs/sources.json`: the starter example plus the user's own RSS feeds.

Secrets: when a choice needs one, setup names the variable to put in `.env` yourself (see
``doctor.needed_secrets``). Model calls during setup run in a child process that loads the settings
as the pipeline does (``envfile.load_settings``), so a key in `.env` is used without setup reading it.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlparse

from . import project_index
from .envfile import SECRETS_FILE, SETTINGS_FILE, load_settings, read_env_file

CLI_ACCESS = ("claude", "codex", "omp", "pi")
MODEL_ACCESS = (*CLI_ACCESS, "api")
PROVIDERS = ("openrouter", "openai", "anthropic", "gemini", "custom")
EMAIL_PROVIDERS = ("resend", "smtp")
# The Discord channel the daily digest posts to (read by scripts/collect.py).
DISCORD_DIGEST_ENV = "DIGEST_WEBHOOK_URL"
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_INLINE_COMMENT = re.compile(r"\s#")
_ACCESS_LABELS = {
    "claude": "Claude subscription (the `claude` CLI and its login)",
    "codex": ("ChatGPT/Codex subscription (the `codex` CLI; it runs with a read-only shell, so "
              "the model can read files this user can read)"),
    "omp": "OMP (the `omp` CLI and its /login)",
    "pi": "pi coding agent (the `pi` CLI and its /login subscription)",
    "api": "API key (OpenRouter, OpenAI, Anthropic, Gemini or a custom endpoint)",
}
SKIP_WORDS = ("s", "skip")
#: Steps an answers file may skip (``"skip": [...]``); the interactive flow skips any step.
SKIPPABLE = ("model", "projects", "index", "about", "gaps")
#: What to fill in yourself after skipping a step.
STEP_FILES = {
    "model": f"the model lines in {SETTINGS_FILE} (LLM_BACKEND, LLM_CLI or LLM_PROVIDER, LLM_MODEL; "
             f"see .env.example) and any API key in {SECRETS_FILE}",
    "projects": f"configs/projects.json (see configs/projects.example.json) and PROJECTS_DIR in {SETTINGS_FILE}",
    "index": "configs/projects.json: one paragraph per project saying what it is and which news helps it",
    "about": "configs/about-me.md and configs/profile.md (see the .example.md files beside them)",
    "gaps": "configs/about-me.md (anything else the filter should know about you)",
}
TOTAL_STEPS = 7
PROJECTS_NOTICE = (
    "This step reads local Git repositories on this machine: READMEs, AGENTS.md/CLAUDE.md, "
    "manifests (pyproject.toml, package.json, go.mod, Cargo.toml, requirements*.txt), the list of "
    "tracked files and `git log` for activity. For each project you pick, the model you chose gets "
    "bounded README and agent-doc text, docs/ headings, the tracked-file list, the start of a few "
    "source files and the dependency names, so it can describe the project. Only tracked files "
    "are read: never .env, key, certificate or credential files, and anything that looks like a "
    "key is masked. Nothing else leaves the machine.\n"
    "Only the folders you type are scanned (up to 3 levels deep; hidden, node_modules, .venv and "
    "build folders are skipped)."
)


class SetupError(Exception):
    """An answer that cannot be written as given."""


def _which(name: str) -> Optional[str]:
    """``shutil.which``, looked up per call so a caller or test patching it is honoured."""
    return shutil.which(name)


def is_skip(answer: str) -> bool:
    return answer.strip().lower() in SKIP_WORDS


def skip_note(step: str) -> str:
    return f"Skipped. Fill in {STEP_FILES[step]} yourself." if step in STEP_FILES else "Skipped."


# --- conversation -------------------------------------------------------------------------------


class Console:
    """Keyboard questions. ``input_fn``/``out`` are injectable for tests."""

    interactive = True

    def __init__(self, input_fn: Callable[[str], str] = input,
                 out: Callable[[str], None] = print) -> None:
        self._input, self._out = input_fn, out

    def say(self, text: str = "") -> None:
        self._out(text)

    def ask(self, question: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        answer = self._input(f"{question}{suffix}: ").strip()
        return answer or default

    def confirm(self, question: str, default: bool = False) -> bool:
        hint = "Y/n" if default else "y/N"
        answer = self._input(f"{question} [{hint}]: ").strip().lower()
        return default if not answer else answer in ("y", "yes")

    def choose(self, question: str, options: list[tuple[str, str]], default: str) -> str:
        self.say(question)
        for index, (_, label) in enumerate(options, 1):
            self.say(f"  {index}. {label}")
        keys = [key for key, _ in options]
        while True:
            answer = self.ask("Choice", str(keys.index(default) + 1)).strip().lower()
            if answer.isdigit() and 1 <= int(answer) <= len(keys):
                return keys[int(answer) - 1]
            if answer in keys:
                return answer
            self.say(f"Enter a number from 1 to {len(keys)}.")

    def items(self, question: str) -> list[str]:
        """A list: comma-separated on one line, or one per line ending with a blank line."""
        self.say(f"{question} (comma-separated, or one per line; blank line to finish)")
        out: list[str] = []
        while True:
            line = self._input("> ").strip()
            if not line:
                return out
            out.extend(part.strip() for part in line.split(",") if part.strip())

    def step(self, number: int, title: str, detail: str = "") -> bool:
        """Announce a step; ``True`` = run it, ``False`` = the user typed s/skip."""
        self.say(f"\n=== Step {number}/{TOTAL_STEPS}: {title} ===")
        if detail:
            self.say(detail)
        while True:
            answer = self._input("Press Enter to start, or type s to skip this step: ").strip().lower()
            if not answer:
                return True
            if answer in SKIP_WORDS:
                return False
            self.say("Press Enter to start, or type s.")


class Unattended:
    """No keyboard: confirmations answer ``force``; nothing is asked."""

    interactive = False

    def __init__(self, force: bool = False, out: Callable[[str], None] = print) -> None:
        self.force, self._out = force, out

    def say(self, text: str = "") -> None:
        self._out(text)

    def confirm(self, question: str, default: bool = False) -> bool:
        return self.force


# --- model access during setup ------------------------------------------------------------------


Complete = Callable[..., tuple[bool, str, str]]


def _default_complete(*args: Any, **kwargs: Any) -> tuple[bool, str, str]:
    from .llm_backend import complete

    return complete(*args, **kwargs)


def model_job(prompt: str, *, purpose: str, timeout: int, check: bool,
              which: Callable[[str], Optional[str]] = _which,
              complete: Optional[Complete] = None) -> dict[str, Any]:
    """One setup model request against the current environment: ``configured`` (a backend or model
    is set), ``problem`` (why it cannot run; ``''`` = it can) and, unless ``check``, the reply."""
    from .llm_backend import ANALYSIS, configuration_error

    result: dict[str, Any] = {"configured": False, "problem": "no model is configured",
                              "ok": False, "text": "", "error": "no model is configured"}
    if not os.environ.get("LLM_BACKEND", "").strip() and not os.environ.get("LLM_MODEL", "").strip():
        return result
    problem = configuration_error(ANALYSIS, which=which)
    result.update(configured=True, problem=problem, error=problem)
    if check or problem:
        return result
    ok, text, error = (complete or _default_complete)(prompt, purpose=purpose, timeout=timeout)
    result.update(ok=ok, text=text, error=error)
    return result


_SRC = Path(__file__).resolve().parents[1]


class SetupModel:
    """The model setup talks to: the checkout's settings with ``overrides`` (choices not written
    yet) on top. By default each request runs in a child process that loads the settings as the
    pipeline does, `.env` included, so setup itself never reads `.env`. With ``complete`` injected
    (tests), requests run in this process on ``configs/settings.env`` plus ``overrides``."""

    def __init__(self, root: Path, overrides: Optional[dict[str, str]] = None,
                 complete: Optional[Complete] = None,
                 which: Callable[[str], Optional[str]] = _which) -> None:
        self.root, self.overrides = Path(root), dict(overrides or {})
        self._complete, self._which = complete, which

    def _request(self, prompt: str, *, purpose: str, timeout: int, check: bool) -> dict[str, Any]:
        if self._complete is not None:
            settings = read_env_file(self.root / SETTINGS_FILE)
            scoped = {**{k: v for k, v in settings.items() if k not in os.environ}, **self.overrides}
            with scoped_env(scoped):
                return model_job(prompt, purpose=purpose, timeout=timeout, check=check,
                                 which=self._which, complete=self._complete)
        env = {**os.environ, **self.overrides,
               "PYTHONPATH": os.pathsep.join(filter(None, [str(_SRC), os.environ.get("PYTHONPATH", "")]))}
        argv = [sys.executable, "-m", "intel.setup_wizard", "model", "--root", str(self.root),
                "--purpose", purpose, "--timeout", str(timeout), *(["--check"] if check else [])]
        try:
            proc = subprocess.run(argv, input=prompt, capture_output=True, text=True, env=env,
                                  timeout=timeout + 60)
        except subprocess.TimeoutExpired:
            return {"configured": True, "problem": "", "ok": False, "text": "",
                    "error": f"no reply within {timeout + 60}s"}
        lines = proc.stdout.strip().splitlines()
        try:
            return json.loads(lines[-1])
        except (IndexError, json.JSONDecodeError):
            detail = " ".join(proc.stderr.split())[-300:] or f"exit code {proc.returncode}"
            return {"configured": True, "problem": "", "ok": False, "text": "",
                    "error": f"the model request failed: {detail}"}

    def problem(self) -> Optional[str]:
        """``None`` when no model is configured, ``''`` when it can run, else why it cannot."""
        result = self._request("", purpose="setup", timeout=60, check=True)
        return result["problem"] if result["configured"] else None

    @classmethod
    def usable(cls, root: Path, overrides: Optional[dict[str, str]] = None,
               complete: Optional[Complete] = None,
               which: Callable[[str], Optional[str]] = _which) -> Optional["SetupModel"]:
        """A model when the settings configure one that can be launched, else ``None``."""
        model = cls(root, overrides, complete, which)
        return model if model.problem() == "" else None

    def __call__(self, prompt: str, *, purpose: str = "setup", timeout: int = 300) -> tuple[bool, str, str]:
        result = self._request(prompt, purpose=purpose, timeout=timeout, check=False)
        return bool(result["ok"]), str(result["text"]), str(result["error"])


def _model_main(argv: list[str]) -> int:
    """Child entry point for ``SetupModel``: prompt on stdin, one JSON line on stdout."""
    import argparse

    parser = argparse.ArgumentParser(prog="python3 -m intel.setup_wizard model")
    parser.add_argument("--root", required=True)
    parser.add_argument("--purpose", default="setup")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    load_settings(Path(args.root))
    prompt = "" if args.check else sys.stdin.read()
    print(json.dumps(model_job(prompt, purpose=args.purpose, timeout=args.timeout, check=args.check)))
    return 0


def secret_hint(names: tuple[str, ...], what: str) -> str:
    """Where a secret goes; setup never asks for it."""
    alternatives = f" (or {', '.join(names[1:])})" if len(names) > 1 else ""
    return (f"  Put {names[0]}=<{what}>{alternatives} in {SECRETS_FILE} yourself. Setup never asks "
            f"for, reads or stores keys; `python3 wireline.py doctor` says whether it is set.")


# --- the interactive setup ----------------------------------------------------------------------


def run_setup(root: Path, io: Console, *, complete: Optional[Complete] = None,
              run: Callable[..., Any] = subprocess.run,
              which: Callable[[str], Optional[str]] = _which,
              now: Optional[datetime] = None) -> list[str]:
    """The seven-step interactive setup; returns the summary of what was written."""
    root = Path(root)
    answers: dict[str, Any] = {"skip": []}
    io.say("Wireline setup. Every step can be skipped with s, so your own agent can do it instead.\n"
           f"Press Enter to accept a [default]. Keys and tokens are never asked for: setup names "
           f"the ones to put in {SECRETS_FILE} yourself.")

    model: Optional[SetupModel] = None
    if io.step(1, "Model", "Choose the model Wireline uses, then make one tiny call to check it."):
        chosen = _step_model(io, root, complete, which)
        if chosen is None:
            answers["skip"].append("model")
        else:
            answers["model"], model = chosen
    else:
        answers["skip"].append("model")
        io.say(skip_note("model"))
    if model is None:
        model = SetupModel.usable(root, {}, complete, which)
        if model is not None and "model" in answers["skip"]:
            io.say("Using the model already configured for the steps that need one.")

    picked: list[dict[str, Any]] = []
    if io.step(2, "Find your projects", PROJECTS_NOTICE):
        found = _step_find_projects(io, run=run, which=which, now=now)
        if found is None:
            answers["skip"].append("projects")
            io.say(skip_note("projects"))
        else:
            answers["scan_roots"], picked = found
    else:
        answers["skip"].append("projects")
        io.say(skip_note("projects"))

    if picked:
        if io.step(3, "Index each picked project",
                   "Each project gets a description, its stack, dependencies, external APIs and the "
                   "news that affects it" + (", drafted by the model." if model else
                                             "; with no model, you describe each one.")):
            answers["projects"] = _step_index(io, picked, model, now=now)
        else:
            # Discovery facts only: existing _index records for these names stay as they are.
            answers["skip"].append("index")
            answers["projects"] = [{"path": p["path"], "fileable": p["fileable"]} for p in picked]
            io.say(skip_note("index") + " Until then they are indexed but not offered as destinations.")
    else:
        io.say(f"\n=== Step 3/{TOTAL_STEPS}: Index each picked project ===\nNo projects picked; nothing to index.")

    if io.step(4, "About you", "Who you are, what you care about, and what deserves an interruption."):
        answers.update(_step_about(io, model is not None))
    else:
        answers["skip"].append("about")
        io.say(skip_note("about"))

    if io.step(5, "Gap questions", "The model asks about what it could not work out; answer or skip each."):
        if model is None:
            io.say("No working model, so there is nobody to ask questions. " + skip_note("gaps"))
            answers["skip"].append("gaps")
        else:
            answers["gaps"] = _step_gaps(io, model, answers)
    else:
        answers["skip"].append("gaps")
        io.say(skip_note("gaps"))

    summary: list[str] = []
    if io.step(6, "Review and write", "Every file about to be written is listed before anything is written."):
        plan = prepare(root, answers, io, complete=complete, now=now)
        if not plan.actions:
            io.say("Nothing to write.")
        else:
            io.say("About to write:")
            for label in plan.labels():
                io.say(f"  - {label}")
            if _confirm_write(io):
                summary = plan.write()
                io.say("\n".join(summary))
            else:
                io.say(NOTHING_WRITTEN)
    else:
        io.say(NOTHING_WRITTEN)

    if io.step(7, "Check the setup", "Run `doctor` now (checks the config files and whether the "
                                     "keys they need are set; no model call, no project discovery)."):
        # A child process: doctor loads `.env` the way the pipeline does; setup never opens it.
        proc = subprocess.run([sys.executable, "-m", "intel.doctor", "--root", str(root), "--no-discover"],
                              capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(
                                  filter(None, [str(_SRC), os.environ.get("PYTHONPATH", "")]))})
        io.say((proc.stdout + proc.stderr).rstrip())
    else:
        io.say("Skipped. Run `python3 wireline.py doctor` yourself.")
    return summary


NOTHING_WRITTEN = "No config files were written."


def _confirm_write(io: Console) -> bool:
    """Only an explicit yes writes; no/s cancels; anything else asks again."""
    while True:
        answer = io.ask("Write these files? y = write, n or s = write nothing").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no", *SKIP_WORDS):
            return False
        io.say("Type y to write, or n (or s) to write nothing.")


def _step_model(io: Console, root: Path, complete: Optional[Complete],
                which: Callable[[str], Optional[str]]) -> Optional[tuple[dict[str, Any], SetupModel]]:
    """Choose a backend and ping it; ``None`` when the user skips."""
    from . import doctor

    while True:
        spec = _ask_model(io)
        try:
            overrides = model_env(spec)
        except SetupError as exc:
            io.say(f"That does not work: {exc}")
            continue
        model = SetupModel(root, overrides, complete, which)
        while True:
            problem = model.problem() or ""
            error = ""
            if not problem:
                io.say("Pinging the model with one tiny call ...")
                ok, text, error = model(doctor.PING_PROMPT, purpose="doctor", timeout=120)
                if ok and text.strip():
                    io.say(f"The model answered ({len(text.strip())} chars).")
                    return spec, model
            io.say(f"The model check failed: {problem or error or 'empty reply'}\n"
                   f"Fix: {_model_fix(spec, overrides, problem)}")
            answer = io.ask("r = retry, c = choose again, s = skip this step", "r").lower()
            if is_skip(answer):
                io.say(skip_note("model"))
                return None
            if answer.startswith("c"):
                break


def _model_fix(spec: dict[str, Any], overrides: dict[str, str], problem: str) -> str:
    """The next step for a chosen model that failed its check (``problem``) or its ping."""
    from . import doctor

    keys = doctor.needed_secrets(overrides)
    if problem and "not found on PATH" not in problem and keys:
        return f"put {keys[0][0]}=<your key> in {SECRETS_FILE}, then type r"
    if problem:
        return doctor.model_fix(problem)
    if spec["access"] in doctor.CLI_LOGIN_FIX and not keys:
        return doctor.CLI_LOGIN_FIX[spec["access"]]
    return f"check {doctor.secret_label(keys[0]) if keys else 'the key'} in {SECRETS_FILE} and the model ID"


def _ask_model(io: Console) -> dict[str, Any]:
    access = io.choose("Which model access should Wireline use?",
                       [(key, _ACCESS_LABELS[key]) for key in MODEL_ACCESS], "claude")
    spec: dict[str, Any] = {"access": access}
    if access == "api":
        spec.update(_ask_api(io, "Model ID to pin (exact, never a -latest alias)"))
    else:
        spec["model"] = io.ask(f"Model to pass to `{access}` (blank = the CLI's default)")
    if io.confirm("Score items with a separate, cheaper model?", False):
        scoring: dict[str, Any] = {"backend": "same"}
        if access != "api" and io.confirm("Score through an API key instead of the CLI?", False):
            scoring = {"backend": "api", **_ask_api(io, "Scoring model ID to pin")}
        else:
            scoring["model"] = io.ask("Scoring model ID")
        spec["scoring"] = scoring
    return spec


def _ask_api(io: Console, model_question: str) -> dict[str, Any]:
    from .llm_backend import API_PROVIDERS

    provider = io.choose("API provider", [(p, p) for p in PROVIDERS], "openrouter")
    spec: dict[str, Any] = {"provider": provider}
    if provider == "custom":
        spec["api_base"] = io.ask("OpenAI-compatible base URL (for example http://127.0.0.1:8000/v1)")
        io.say(f"  If the server needs a key, put LLM_API_KEY=<key> in {SECRETS_FILE} yourself.")
    else:
        io.say(secret_hint((API_PROVIDERS[provider].key_env, "LLM_API_KEY"), f"your {provider} key"))
    spec["model"] = io.ask(model_question)
    return spec


def parse_selection(answer: str, count: int) -> Optional[list[int]]:
    """``"1,3-5"`` / ``"all"`` -> zero-based indexes; ``None`` when malformed or out of range."""
    answer = answer.strip().lower()
    if answer == "all":
        return list(range(count))
    chosen: list[int] = []
    for part in filter(None, (p.strip() for p in answer.split(","))):
        low, sep, high = part.partition("-")
        if not low.isdigit() or (sep and not high.isdigit()):
            return None
        first, last = int(low), int(high) if sep else int(low)
        if not 1 <= first <= last <= count:
            return None
        chosen.extend(i - 1 for i in range(first, last + 1) if i - 1 not in chosen)
    return chosen


def scan(roots: list[Path], *, run: Callable[..., Any] = subprocess.run,
         now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """Local facts for every checkout under ``roots``, most active first (see ``project_index``)."""
    found = [{"name": path.name, **project_index.local_facts(path, run=run, now=now)}
             for path in project_index.find_repos(roots)]
    return sorted(found, key=project_index.activity_key, reverse=True)


def _typed_folders(io: Console) -> Optional[list[Path]]:
    """Folders the user typed (existing directories only); ``None`` on s/skip."""
    typed = io.items("Type the folders to scan for Git repositories (no default; s to skip)")
    if any(is_skip(item) for item in typed):
        return None
    roots: list[Path] = []
    for item in typed:
        path = Path(item).expanduser()
        if not path.is_dir():
            io.say(f"  not a folder, ignored: {item}")
            continue
        resolved = path.resolve()
        if resolved not in roots:
            roots.append(resolved)
    return roots


def _step_find_projects(io: Console, *, run: Callable[..., Any],
                        which: Callable[[str], Optional[str]],
                        now: Optional[datetime]) -> Optional[tuple[list[str], list[dict[str, Any]]]]:
    roots = _typed_folders(io)
    if not roots:
        if roots is not None:
            io.say("No folder typed, so nothing was scanned.")
        return None
    io.say(f"Scanning {', '.join(map(str, roots))} ...")
    repos = scan(roots, run=run, now=now)
    if not repos:
        io.say("No Git repositories found there.")
        return None

    github: Optional[list[dict[str, Any]]] = None
    if which("gh") and io.confirm(
            "`gh` is installed. Also list your GitHub repositories (runs `gh auth status` and "
            "`gh repo list`; read-only)?", False):
        github = project_index.github_repos(run=run, which=which)
        if github is None:
            io.say("  `gh` is not logged in (run `gh auth login`); skipping GitHub.")

    io.say("\nGit repositories, most active first (commits in the last 30/90 days):")
    for number, repo in enumerate(repos, 1):
        mark = f"  [GitHub {repo['github']}]" if repo["github"] else ""
        io.say(f"  {number:>3}. {repo['name']:<24} {project_index.activity_label(repo['activity'])}"
               f"  {repo['path']}{mark}")
    if github:
        local = {repo["github"].lower() for repo in repos if repo["github"]}
        remote_only = [r for r in github if r["nameWithOwner"].lower() not in local and not r.get("isArchived")]
        io.say(f"\nOn GitHub: {len(github)} repositories, {len(github) - len(remote_only)} with a local "
               "checkout above. Only local checkouts can be filed into; clone one under a scanned "
               "folder to watch it:")
        for repo in remote_only[:20]:
            io.say(f"        {repo['nameWithOwner']} (pushed {str(repo.get('pushedAt') or '?')[:10]})")
        if len(remote_only) > 20:
            io.say(f"        ... and {len(remote_only) - 20} more")

    while True:
        answer = io.ask("\nWhich should Wireline watch? Numbers or ranges (1,3-5), all, or s to skip")
        if is_skip(answer):
            return None
        if not answer:
            io.say("Nothing picked.")
            return None
        chosen = parse_selection(answer, len(repos))
        if chosen is None:
            io.say(f"Use numbers from 1 to {len(repos)}, ranges like 2-4, or all.")
            continue
        picked = [repos[i] for i in chosen]
        names = [p["name"] for p in picked]
        duplicate = sorted({n for n in names if names.count(n) > 1})
        if duplicate:
            io.say(f"Two picks share a folder name ({', '.join(duplicate)}); pick one of each.")
            continue
        break

    parents = Counter(str(Path(p["path"]).parent) for p in picked)
    target = next(iter(parents))
    if len(parents) > 1:
        options = [(parent, f"{parent} ({count} picked)") for parent, count in parents.most_common()]
        target = io.choose("Results can be filed only into checkouts that sit in one folder "
                           "(PROJECTS_DIR). Which folder holds the projects to file into?",
                           options, options[0][0])
    for project in picked:
        project["fileable"] = (str(Path(project["path"]).parent) == target
                               and bool(_SAFE_NAME.fullmatch(project["name"])))
        if not project["fileable"]:
            io.say(f"  {project['name']}: indexed for search only (not in {target}, so nothing is filed into it)")
    return [str(root) for root in roots], picked


def _draft_project(io, name: str, path: Path, facts: dict[str, Any], model: SetupModel, *,
                   run: Callable[..., Any] = subprocess.run) -> tuple[Optional[dict[str, Any]], str]:
    """Say what the draft reads and sends, then draft (see ``project_index.plan``)."""
    scan = project_index.plan(path, run=run)
    for line in project_index.scan_notice(scan):
        io.say(line)
    return project_index.draft(name, path, facts, model, scan=scan)


def _index_one(io: Console, project: dict[str, Any], model: Optional[SetupModel],
               now: Optional[datetime]) -> Optional[dict[str, Any]]:
    """Draft (or ask for) one project's index record; ``None`` when the user skips the project."""
    name, path = project["name"], Path(project["path"])
    drafted: Optional[dict[str, Any]] = None
    if model is not None:
        io.say(f"\nDescribing {name} with the model:")
        drafted, error = _draft_project(io, name, path, project, model)
        if drafted is None:
            io.say(f"  The model draft failed ({error}).")
    if drafted is not None:
        record = project_index.entry(project, fileable=project["fileable"], drafted=drafted, now=now)
        for line in project_index.summary_lines(name, record):
            io.say(line)
        answer = io.ask("Enter = keep, e = edit the description, s = skip this project").lower()
        if is_skip(answer):
            io.say(f"  skipped {name}: not watched")
            return None
        if answer.startswith("e"):
            record["description"] = " ".join(io.ask("Description", record["description"]).split())
        return record
    answer = io.ask(f"\n{name} ({path}): in a line or two, what is it and which news helps it? (s = skip)")
    if not answer or is_skip(answer):
        io.say(f"  skipped {name}: not watched")
        return None
    return project_index.entry(project, fileable=project["fileable"], description=answer, now=now)


def _step_index(io: Console, picked: list[dict[str, Any]], model: Optional[SetupModel],
                now: Optional[datetime]) -> list[dict[str, Any]]:
    projects = []
    for project in picked:
        record = _index_one(io, project, model, now)
        if record is not None:
            projects.append({"path": project["path"], "fileable": project["fileable"], "index": record})
    return projects


def _step_about(io: Console, has_model: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    io.say("\nWho you are, and what deserves an interruption (configs/about-me.md).")
    out["about"] = {
        "who": io.ask("In a sentence or two: your role, and what you work on"),
        "working_on": io.items("Current projects or focus areas"),
        "interrupt": io.items("What should interrupt you right away"),
        "can_wait": io.items("What can wait for the daily read"),
        "avoid": io.items("What is noise you never want to see"),
    }
    io.say("\nYour interests in plain words (configs/profile.md); the scorer rates items against them.")
    out["interests"] = {
        "context": io.ask("What kind of signal do you want, in a sentence"),
        "high": io.items("Topics you care about most"),
        "strong": io.items("Topics you like when the piece is substantive"),
        "low": io.items("Topics that matter only now and then"),
        "noise": io.items("Topics to push down hard"),
    }
    out["draft_profile"] = has_model and io.confirm(
        "Let the model polish profile.md? (one model call; you see it before it is written)", True)
    io.say("\nX is the main source. Other starter sources: AI and engineering blogs, developer "
           "platform changelogs, Hacker News, and GitHub releases of agent and developer tools. "
           "Security feeds are optional: configs/sources.security.example.json.")
    out["sources"] = {"rss": io.items("Your own RSS/Atom feed URLs to add")}
    out["delivery"] = {}
    if io.confirm("\nSet up delivery (Telegram, email or Discord)? Everything also shows in the UI.", False):
        out["delivery"] = _ask_delivery(io)
    return out


def _ask_delivery(io: Console) -> dict[str, Any]:
    delivery: dict[str, Any] = {}
    if io.confirm("Telegram bot? It also gets the alerts (urgent stories, decisions, errors).", False):
        delivery["telegram"] = {"chat_id": io.ask("Chat ID to send to")}
        io.say(secret_hint(("TELEGRAM_BOT_TOKEN",), "the bot token from @BotFather"))
    if io.confirm("Email newsletter?", False):
        email: dict[str, Any] = {"to": io.ask("Send to address"),
                                 "provider": io.choose("Email provider", [(p, p) for p in EMAIL_PROVIDERS], "resend")}
        email["from"] = io.ask("From address (blank = provider default)")
        if email["provider"] == "resend":
            io.say(secret_hint(("RESEND_API_KEY",), "your Resend API key"))
        else:
            email["smtp_host"] = io.ask("SMTP host")
            email["smtp_port"] = io.ask("SMTP port", "587")
            email["smtp_user"] = io.ask("SMTP user")
            io.say(secret_hint(("SMTP_PASSWORD",), "your SMTP password"))
        delivery["email"] = email
    if io.confirm("Discord webhook for the daily digest? Without Telegram, it gets the alerts too.",
                  False):
        delivery["discord"] = True
        io.say(secret_hint((DISCORD_DIGEST_ENV,), "the channel's webhook URL"))
    return delivery


def gaps_prompt(answers: dict[str, Any]) -> str:
    projects = [p.get("index") or {} for p in answers.get("projects") or []]
    project_text = "\n".join(
        f"- {Path(r.get('path', '')).name}: {project_index.routing_paragraph(r) or '(no description)'}"
        for r in projects) or "(none)"
    interests = answers.get("interests") or {}
    return (
        "You are helping set up a personal news filter that follows X and the web, keeps a wiki, "
        "and files proposals into the owner's project repos. From what is known below, list up to "
        "five short questions whose answers would most improve what gets surfaced, filed or "
        "flagged as urgent: things you could not work out. Do not ask what is already answered. "
        'Reply with only JSON: {"questions": ["..."]}.\n\n'
        f"ABOUT THE PERSON:\n{render_about_me(answers.get('about') or {})}\n"
        f"INTERESTS: {json.dumps(interests, ensure_ascii=False)}\n\nPROJECTS:\n{project_text}\n"
    )


def _step_gaps(io: Console, model: SetupModel, answers: dict[str, Any]) -> list[dict[str, str]]:
    io.say("Asking the model what it could not work out ...")
    ok, reply, error = model(gaps_prompt(answers))
    data = project_index.parse_json_object(reply) if ok else None
    questions = [q for q in (data or {}).get("questions", []) if isinstance(q, str) and q.strip()][:5]
    if not questions:
        io.say(f"No questions ({error or 'the model had none'}).")
        return []
    gaps = []
    for number, question in enumerate(questions, 1):
        answer = io.ask(f"\nQ{number}. {' '.join(question.split())}\n(blank or s to skip)")
        if answer and not is_skip(answer):
            gaps.append({"question": " ".join(question.split()), "answer": answer})
    return gaps


# --- answers -> env values ----------------------------------------------------------------------


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _pinned(model_id: str, what: str) -> str:
    if model_id.lower().endswith(("-latest", ":latest")):
        raise SetupError(f"{what} {model_id!r} is a moving alias; pin an exact model ID")
    return model_id


def _api_env(spec: dict[str, Any], *, model_key: str) -> dict[str, str]:
    provider = _text(spec.get("provider")).lower() or "openrouter"
    if provider not in PROVIDERS:
        raise SetupError(f"provider {provider!r} is not one of: {', '.join(PROVIDERS)}")
    model_id = _pinned(_text(spec.get("model")), "model")
    if not model_id:
        raise SetupError("an API backend needs a pinned model ID")
    base = _text(spec.get("api_base"))
    if provider == "custom" and not base:
        raise SetupError("the custom provider needs api_base (an OpenAI-compatible base URL)")
    if spec.get("api_key"):
        raise SetupError(f"setup does not take keys; put the {provider} key in {SECRETS_FILE} yourself")
    return {"LLM_PROVIDER": provider, "LLM_API_BASE": base if provider == "custom" else "",
            model_key: model_id}


def model_env(spec: dict[str, Any]) -> dict[str, str]:
    """Env values for the analysis and scoring roles (see ``intel.llm_backend``)."""
    access = _text(spec.get("access")).lower()
    if access not in MODEL_ACCESS:
        raise SetupError(f"model access must be one of: {', '.join(MODEL_ACCESS)}")
    if access == "api":
        env = {"LLM_BACKEND": "api", **_api_env(spec, model_key="LLM_MODEL")}
    else:
        # A preset was chosen: clear any LLM_CLI_COMMAND, which would otherwise take precedence.
        env = {"LLM_BACKEND": "cli", "LLM_CLI": access, "LLM_CLI_COMMAND": "",
               "LLM_MODEL": _pinned(_text(spec.get("model")), "model")}
    scoring = spec.get("scoring") or {}
    if not isinstance(scoring, dict):
        raise SetupError("model.scoring must be an object")
    kind = _text(scoring.get("backend")).lower() or "same"
    if kind == "same":
        env.update({"SCORING_BACKEND": "",
                    "SCORING_MODEL": _pinned(_text(scoring.get("model")), "scoring model")})
    elif kind == "api" and access != "api":
        env.update({"SCORING_BACKEND": "api", **_api_env(scoring, model_key="SCORING_MODEL")})
    else:
        raise SetupError("model.scoring.backend must be `same`, or `api` when the main access is a CLI")
    return env


#: Secret answers older answers files may carry -> the variable to put in `.env` instead.
_SECRET_ANSWERS = {"bot_token": "TELEGRAM_BOT_TOKEN", "resend_api_key": "RESEND_API_KEY",
                   "smtp_password": "SMTP_PASSWORD", "webhook_url": DISCORD_DIGEST_ENV}


def delivery_env(delivery: dict[str, Any]) -> dict[str, str]:
    """Non-secret delivery settings; the matching tokens go in `.env` (``doctor.needed_secrets``)."""
    for section in delivery.values():
        for answer, var in _SECRET_ANSWERS.items():
            if isinstance(section, dict) and section.get(answer):
                raise SetupError(f"setup does not take keys or tokens ({answer}); put {var} in "
                                 f"{SECRETS_FILE} yourself")
    env: dict[str, str] = {}
    telegram = delivery.get("telegram") or {}
    if telegram:
        chat = _text(telegram.get("chat_id"))
        if not chat:
            raise SetupError("Telegram needs chat_id")
        env.update({"TELEGRAM_ENABLED": "1", "TELEGRAM_CHAT_ID_PUSH": chat, "TELEGRAM_CHAT_ID_SAVES": chat})
    email = delivery.get("email") or {}
    if email:
        to, provider = _text(email.get("to")), _text(email.get("provider")).lower() or "resend"
        if not to or provider not in EMAIL_PROVIDERS:
            raise SetupError(f"email needs `to` and a provider from: {', '.join(EMAIL_PROVIDERS)}")
        env.update({"EMAIL_ENABLED": "1", "NEWSLETTER_ENABLED": "1", "EMAIL_TO": to,
                    "EMAIL_PROVIDER": provider, "EMAIL_FROM": _text(email.get("from"))})
        if provider == "smtp":
            port = _text(str(email.get("smtp_port") or "587"))
            if not port.isdigit():
                raise SetupError(f"smtp_port must be a number, got {port!r}")
            env.update({"SMTP_HOST": _text(email.get("smtp_host")), "SMTP_PORT": port,
                        "SMTP_USER": _text(email.get("smtp_user"))})
            if not env["SMTP_HOST"]:
                raise SetupError("email via smtp needs smtp_host")
    return env


def secrets_needed(settings: dict[str, str], delivery: dict[str, Any]) -> list[tuple[str, ...]]:
    """The secret variables these settings call for (plus the Discord webhook when chosen). A model
    key is named only when the settings file sets the backend: setup cannot see a model that was
    configured elsewhere, and does not guess."""
    from . import doctor

    needed = [names for names in doctor.needed_secrets(settings)
              if settings.get("LLM_BACKEND") or "LLM_API_KEY" not in names]
    if delivery.get("discord"):
        needed.append((DISCORD_DIGEST_ENV,))
    return needed


def secrets_reminder(needed: list[tuple[str, ...]]) -> list[str]:
    from . import doctor

    if not needed:
        return []
    return [f"Keys and tokens to put in {SECRETS_FILE} yourself (setup never reads or writes it): "
            + ", ".join(doctor.secret_label(names) for names in needed)
            + ". Then run `python3 wireline.py doctor`: it says whether each is set."]


# --- settings file merge ------------------------------------------------------------------------


def format_env_value(value: str) -> str:
    """Render ``value`` so ``envfile.parse_env_value`` reads it back unchanged."""
    if "\n" in value or "\r" in value:
        raise SetupError("a setting cannot contain a line break")
    plain = (value == value.strip() and not _INLINE_COMMENT.search(value)
             and not (len(value) >= 2 and value[0] == value[-1] and value[0] in "'\""))
    if plain:
        return value
    for quote in ('"', "'"):
        if quote not in value:
            return f"{quote}{value}{quote}"
    raise SetupError("a setting cannot contain both quote characters and need quoting")


SETTINGS_HEADER = (
    "# Non-secret settings, written by `python3 wireline.py setup`; edit freely.\n"
    f"# Keys and tokens go in {SECRETS_FILE}, which you write yourself (setup never reads it).\n"
    f"# Precedence: the process environment, then this file, then {SECRETS_FILE}.\n")


def merge_settings(path: Path, updates: dict[str, str], io, *,
                   model_keys: frozenset[str] = frozenset()) -> dict[str, str]:
    """Merge into ``configs/settings.env``. ``model_keys`` were approved as one change by the
    caller (``prepare`` asks once for the whole model configuration), so they are written without
    a per-key question; every other value already set is replaced only after a yes.
    """
    text = path.read_text(encoding="utf-8") if path.exists() else SETTINGS_HEADER
    current = read_env_file(path)
    chosen: dict[str, str] = {}
    for key, value in updates.items():
        if not _ENV_KEY.match(key):
            raise SetupError(f"invalid setting name {key!r}")
        old = current.get(key, "")
        if key not in model_keys and old and old != value:
            if not io.confirm(f"{key} is already set in {path.name}; replace it ({old!r} -> {value!r})?", False):
                io.say(f"  kept the existing {key}")
                continue
        chosen[key] = value

    lines = text.splitlines()
    last_line: dict[str, int] = {}
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            last_line[stripped.split("=", 1)[0].strip()] = index
    appended: list[str] = []
    for key, value in chosen.items():
        rendered = f"{key}={format_env_value(value)}"
        if key in last_line:
            lines[last_line[key]] = rendered
        else:
            appended.append(rendered)
    lines += appended
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return chosen


@contextlib.contextmanager
def scoped_env(values: dict[str, str]) -> Iterator[None]:
    """Apply ``values`` to ``os.environ`` for the duration (the backend reads the environment)."""
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old



# --- markdown and JSON files --------------------------------------------------------------------


def _bullets(items: list[str], placeholder: str) -> str:
    return "\n".join(f"- {item}" for item in items) if items else f"- {placeholder}"


def _gap_lines(gaps: list[dict[str, str]]) -> list[str]:
    return [f"- {gap['question']} — {gap['answer']}" for gap in gaps]


def render_about_me(about: dict[str, Any], gaps: Optional[list[dict[str, str]]] = None) -> str:
    who = _text(about.get("who")) or "(not filled in yet)"
    lines = [
        "# About me",
        "",
        "## Who I am",
        who,
        "",
        "## What I am working on",
        _bullets(_list(about.get("working_on")), "(nothing listed)"),
        "",
        "## What should interrupt me (urgent)",
        _bullets(_list(about.get("interrupt")), "(nothing is urgent)"),
        "",
        "## What can wait for the daily read",
        _bullets(_list(about.get("can_wait")), "(everything else)"),
        "",
        "## What I do not want",
        _bullets(_list(about.get("avoid")), "(nothing listed)"),
        "",
    ]
    if gaps:
        lines += [GAPS_HEADING, *_gap_lines(gaps), ""]
    return "\n".join(lines)


GAPS_HEADING = "## Other context (setup questions)"


def with_gaps(text: str, gaps: list[dict[str, str]]) -> str:
    """``text`` with its setup-questions section replaced by ``gaps`` (appended when absent)."""
    kept: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.strip() == GAPS_HEADING:
            inside = True
            continue
        if inside and line.startswith("## "):
            inside = False
        if not inside:
            kept.append(line)
    body = "\n".join(kept).rstrip()
    return f"{body}\n\n{GAPS_HEADING}\n" + "\n".join(_gap_lines(gaps)) + "\n"


def render_profile(interests: dict[str, Any], about: dict[str, Any],
                   projects: list[dict[str, str]]) -> str:
    interrupt = _list(about.get("interrupt"))
    routing = [f"Fast alert: {item}" for item in interrupt] + ["Everything else waits for the daily digest."]
    project_lines = [f"{p['name']} — {p['purpose']}" for p in projects]
    return "\n".join([
        "# Interest Profile",
        "",
        "## Context for the scorer",
        _text(interests.get("context")) or _text(about.get("who")) or "(not filled in yet)",
        "",
        "## High priority — score 8–10 when strong",
        _bullets(_list(interests.get("high")), "(none listed)"),
        "",
        "## Strong interest — score 6–8 when substantive",
        _bullets(_list(interests.get("strong")), "(none listed)"),
        "",
        "## Lower / context-dependent — 3–5",
        _bullets(_list(interests.get("low")), "(none listed)"),
        "",
        "## Noise — downweight hard, 0–2",
        _bullets(_list(interests.get("noise")), "(none listed)"),
        "",
        "## Routing notes (urgency -> delivery)",
        _bullets(routing, ""),
        "",
        "## Active projects (surface related items)",
        _bullets(project_lines, "(none)"),
        "",
    ])


def draft_prompt(rendered: str, example: str, about: str) -> str:
    return (
        "Rewrite this interest profile for a personal news scorer. Keep every heading of the "
        "TEMPLATE in the same order. Turn the plain-words topics into specific bullets of the form "
        "`- <topic> — <what specifically>`; do not invent interests the person did not mention, "
        "and do not drop any. Reply with only the Markdown file.\n\n"
        f"TEMPLATE:\n{example}\n\nABOUT THE PERSON:\n{about}\n\nCURRENT DRAFT:\n{rendered}\n"
    )


def project_entries(projects: Any) -> tuple[list[dict[str, Any]], Optional[Path]]:
    """Validate ``[{path, purpose?, fileable?, index?}]``; returns entries with ``name`` and the
    one parent every fileable checkout shares (``PROJECTS_DIR``)."""
    if not projects:
        return [], None
    if not isinstance(projects, list):
        raise SetupError("projects must be a list of {path, purpose}")
    entries: list[dict[str, Any]] = []
    parents: set[Path] = set()
    for raw in projects:
        if not isinstance(raw, dict):
            raise SetupError("each project needs a path")
        given, purpose = _text(raw.get("path")), " ".join(_text(raw.get("purpose")).split())
        if not given:
            raise SetupError("each project needs a path")
        path = Path(given).expanduser()
        if path.is_symlink() or not path.is_dir():
            raise SetupError(f"{given}: not a directory (symlinks are not followed)")
        if not project_index.is_checkout(path):
            raise SetupError(f"{given}: not a Git checkout (no .git)")
        path = path.resolve()
        fileable = raw.get("fileable", True) is not False
        if fileable and not _SAFE_NAME.fullmatch(path.name):
            raise SetupError(f"{given}: directory name {path.name!r} is not a usable project name")
        if purpose.startswith("/"):
            raise SetupError(f"{given}: the purpose must be a description, not a path")
        index = raw.get("index")
        if index is not None and not isinstance(index, dict):
            raise SetupError(f"{given}: index must be an object")
        if fileable:
            parents.add(path.parent)
        entries.append({"name": path.name, "purpose": purpose, "path": str(path),
                        "fileable": fileable, "index": index})
    if len(parents) > 1:
        raise SetupError("all project checkouts must sit in one parent directory (PROJECTS_DIR); "
                         f"found: {', '.join(sorted(map(str, parents)))}")
    names = [e["name"] for e in entries]
    if len(set(names)) != len(names):
        raise SetupError("two projects share a directory name")
    return entries, (parents.pop() if parents else None)


def _scan_roots(value: Any) -> list[str]:
    roots = []
    for item in _list(value):
        path = Path(item).expanduser()
        if not path.is_absolute():
            raise SetupError(f"scan folder {item!r} must be an absolute path")
        roots.append(str(path))
    return roots


def _gaps(value: Any) -> list[dict[str, str]]:
    if not value:
        return []
    if not isinstance(value, list):
        raise SetupError("gaps must be a list of {question, answer}")
    out = []
    for gap in value:
        if not isinstance(gap, dict):
            raise SetupError("each gap needs question and answer")
        question, answer = " ".join(_text(gap.get("question")).split()), " ".join(_text(gap.get("answer")).split())
        if question and answer:
            out.append({"question": question, "answer": answer})
    return out


def _skips(value: Any) -> set[str]:
    skipped = set(_list(value))
    unknown = skipped - set(SKIPPABLE)
    if unknown:
        raise SetupError(f"cannot skip {', '.join(sorted(unknown))}; steps are: {', '.join(SKIPPABLE)}")
    return skipped


def rss_feeds(urls: list[str]) -> list[dict[str, str]]:
    feeds = []
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise SetupError(f"not an http(s) feed URL: {url!r}")
        feeds.append({"name": parsed.hostname or url, "url": url})
    return feeds


def _write_text(path: Path, text: str, io, what: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") != text:
        if not io.confirm(f"{path.name} already exists; replace it with the new {what}?", False):
            io.say(f"  kept the existing {path.name}")
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SetupError(f"{path}: invalid JSON ({exc}); fix or move it, then rerun setup") from exc
    if not isinstance(data, dict):
        raise SetupError(f"{path}: must be a JSON object")
    return data


# --- plan and write -----------------------------------------------------------------------------


_PROJECTS_COMMENT = (
    "Project routing map: checkout directory name under PROJECTS_DIR -> what the project is and "
    "which news helps it. `_dormant` parks projects. `_index` and `_scan_roots` are the project "
    "index `wireline.py setup` keeps (schema: src/intel/project_index.py).")


@dataclass
class Plan:
    """Everything one setup run would write: shown for review, then written in order."""

    notes: list[str] = field(default_factory=list)
    actions: list[tuple[str, Callable[[], list[str]]]] = field(default_factory=list)
    #: Which keys and tokens to put in `.env` yourself; shown after writing.
    reminder: list[str] = field(default_factory=list)

    def labels(self) -> list[str]:
        return [label for label, _ in self.actions]

    def write(self) -> list[str]:
        summary: list[str] = []
        for _, action in self.actions:
            summary += action()
        return summary + self.reminder


def _has_content(section: dict[str, Any]) -> bool:
    return any(_text(v) or _list(v) for v in section.values())


def prepare(root: Path, answers: dict[str, Any], io, *, draft_profile: bool = False,
            complete: Optional[Complete] = None, run: Callable[..., Any] = subprocess.run,
            now: Optional[datetime] = None) -> Plan:
    """Validate every answer and build the writes; nothing is written here.

    Model calls happen here (an unattended project without a purpose is described by the model;
    the optional profile draft), so a failure leaves every file untouched.
    """
    root = Path(root)
    configs = root / "configs"
    if not isinstance(answers, dict):
        raise SetupError("answers must be a JSON object")
    skip = _skips(answers.get("skip"))
    plan = Plan(notes=[f"skipped {step}: fill in {STEP_FILES[step]} yourself"
                       for step in SKIPPABLE if step in skip])
    env: dict[str, str] = {}
    delivery: dict[str, Any] = {}

    model = None if "model" in skip else answers.get("model")
    configuration = model_env(model) if model else {}
    if "projects" in skip:
        entries, projects_dir, scan_roots = [], None, []
    else:
        entries, projects_dir = project_entries(answers.get("projects"))
        scan_roots = _scan_roots(answers.get("scan_roots"))
    if projects_dir is not None:
        env["PROJECTS_DIR"] = str(projects_dir)
    about_on = "about" not in skip
    about = (answers.get("about") or {}) if about_on else {}
    interests = (answers.get("interests") or {}) if about_on else {}
    if about_on:
        delivery = answers.get("delivery") or {}
        env.update(delivery_env(delivery))
    feeds = rss_feeds(_list((answers.get("sources") or {}).get("rss"))) if about_on else []
    gaps = [] if "gaps" in skip else _gaps(answers.get("gaps"))

    # Validate the sources file before anything is written.
    sources_path = configs / "sources.json"
    sources_raw: Optional[dict[str, Any]] = None
    if about_on and (feeds or not sources_path.exists()):
        from .sources import normalize_config

        base = sources_path if sources_path.exists() else configs / "sources.example.json"
        sources_raw = _load_json_object(base)
        rss = sources_raw.setdefault("rss", {})
        known = {feed.get("url") for feed in rss.setdefault("feeds", []) if isinstance(feed, dict)}
        rss["feeds"].extend(feed for feed in feeds if feed["url"] not in known)
        normalize_config(sources_raw)

    # One decision for the whole model configuration, so the backend, endpoint and model IDs are
    # never mixed from two configurations.
    settings_path = root / SETTINGS_FILE
    current = read_env_file(settings_path)
    if configuration and any(current.get(k) and current[k] != v for k, v in configuration.items()):
        if not io.confirm("Replace the existing model configuration (backend, endpoint and model IDs)?", False):
            io.say("  kept the existing model configuration")
            configuration = {}
    env.update(configuration)

    records, routed, discovered = _index_records(root, entries, skip, configuration, complete, io,
                                                 run=run, now=now)

    if env:
        plan.actions.append((f"{SETTINGS_FILE}: {', '.join(sorted(env))}", lambda: _write_settings(
            settings_path, env, io, model_keys=frozenset(configuration))))
    plan.reminder = secrets_reminder(secrets_needed({**current, **env}, delivery))

    about_path = configs / "about-me.md"
    if _has_content(about):
        about_text = render_about_me(about, gaps)
        plan.actions.append(("configs/about-me.md (about you" + (", setup answers)" if gaps else ")"),
                             lambda: _write_file(about_path, about_text, io, "about-me")))
    elif gaps:
        old = about_path.read_text(encoding="utf-8") if about_path.exists() else ""
        about_text = with_gaps(old, gaps) if old.strip() else render_about_me({}, gaps)
        plan.actions.append(("configs/about-me.md (setup answers)",
                             lambda: _write_file(about_path, about_text, io, "about-me")))

    if _has_content(interests):
        profile = render_profile(interests, about, routed)
        drafted = False
        if draft_profile or answers.get("draft_profile") is True:
            profile, drafted = _draft(root, profile, about, io, complete, overrides=configuration)
        plan.actions.append(("configs/profile.md (interests" + (", model draft)" if drafted else ")"),
                             lambda: _write_file(configs / "profile.md", profile, io, "profile")))

    if records or scan_roots:
        map_path = configs / "projects.json"
        existing = _load_json_object(map_path) if map_path.exists() else {}
        parked = _routing_conflicts(existing, records)
        parts = [f"route: {', '.join(p['name'] for p in routed)}" if routed else "",
                 f"index: {', '.join(records)}" if records else "",
                 f"park in _dormant (picked checkout is outside PROJECTS_DIR): {', '.join(parked)}"
                 if parked else "",
                 f"scan folders: {', '.join(scan_roots)}" if scan_roots else ""]
        plan.actions.append((f"configs/projects.json ({'; '.join(filter(None, parts))})",
                             lambda: _write_projects(map_path, routed, records, discovered, scan_roots, io)))
        hosts_path = configs / "project-hosts.json"
        if routed and not hosts_path.exists():
            plan.actions.append(("configs/project-hosts.json (this machine only)", lambda: _write_hosts(hosts_path)))

    if sources_raw is not None:
        plan.actions.append((f"configs/sources.json ({len(sources_raw['rss']['feeds'])} RSS feeds)",
                             lambda: _write_sources(sources_path, sources_raw)))
    return plan


def apply(root: Path, answers: dict[str, Any], io, *, draft_profile: bool = False,
          complete: Optional[Complete] = None, run: Callable[..., Any] = subprocess.run,
          now: Optional[datetime] = None) -> list[str]:
    """Write every file the answers cover; returns a summary, one line per change."""
    plan = prepare(root, answers, io, draft_profile=draft_profile, complete=complete, run=run, now=now)
    return plan.notes + plan.write()


def _index_records(root: Path, entries: list[dict[str, Any]], skip: set[str], overrides: dict[str, str],
                   complete: Optional[Complete], io, *, run: Callable[..., Any], now: Optional[datetime]
                   ) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]], set[str]]:
    """``(_index records by name, routed [{name, purpose}], discovery-only names)``; drafts a
    missing purpose unless the index step is skipped. A discovery-only record (index skipped, no
    purpose) never replaces a record already stored under that name."""
    records: dict[str, dict[str, Any]] = {}
    routed: list[dict[str, str]] = []
    discovered: set[str] = set()
    model: Optional[SetupModel] = None
    for item in entries:
        name, path = item["name"], Path(item["path"])
        record = item["index"]
        if record is None:
            facts = project_index.local_facts(path, run=run, now=now)
            drafted = None
            if not item["purpose"]:
                if "index" in skip:
                    discovered.add(name)
                else:
                    model = model or SetupModel.usable(root, overrides, complete)
                    if model is None:
                        raise SetupError(f"{name}: give it a purpose, or configure a model so setup can describe it")
                    io.say(f"Describing {name} with the model:")
                    drafted, error = _draft_project(io, name, path, facts, model, run=run)
                    if drafted is None:
                        raise SetupError(f"{name}: the model could not describe it ({error}); give a purpose instead")
            record = project_index.entry(facts, fileable=item["fileable"], description=item["purpose"],
                                         drafted=drafted, now=now)
        else:
            record = {**record, "path": item["path"], "fileable": item["fileable"]}
        records[name] = record
        purpose = item["purpose"] or project_index.routing_paragraph(record)
        if item["fileable"] and purpose:
            routed.append({"name": name, "purpose": purpose})
    return records, routed, discovered


def _routing_conflicts(data: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[str]:
    """Active routing keys whose newly picked checkout cannot be filed into: a same-named
    checkout under PROJECTS_DIR would otherwise still receive results."""
    return [name for name, record in records.items()
            if not record.get("fileable") and isinstance(data.get(name), str)]


def _write_settings(path: Path, env: dict[str, str], io, *, model_keys: frozenset[str]) -> list[str]:
    written = merge_settings(path, env, io, model_keys=model_keys)
    return [f"{SETTINGS_FILE}: {key} = {written[key]!r}" for key in sorted(written)]


def _write_file(path: Path, text: str, io, what: str) -> list[str]:
    return [f"wrote configs/{path.name}"] if _write_text(path, text, io, what) else []


def _write_projects(map_path: Path, routed: list[dict[str, str]], records: dict[str, dict[str, Any]],
                    discovered: set[str], scan_roots: list[str], io) -> list[str]:
    data = _load_json_object(map_path) if map_path.exists() else {"_comment": _PROJECTS_COMMENT}
    summary: list[str] = []
    for name in _routing_conflicts(data, records):
        parked = data.get(project_index.DORMANT_KEY)
        data[project_index.DORMANT_KEY] = {**(parked if isinstance(parked, dict) else {}), name: data.pop(name)}
        summary.append(f"parked {name} in _dormant: the picked checkout is outside PROJECTS_DIR")
    for entry in routed:
        old = data.get(entry["name"])
        if isinstance(old, str) and old != entry["purpose"] and not io.confirm(
                f"projects.json already describes {entry['name']}; replace it?", False):
            continue
        data[entry["name"]] = entry["purpose"]
    if records:
        index = data.get(project_index.INDEX_KEY)
        index = index if isinstance(index, dict) else {}
        data[project_index.INDEX_KEY] = {**index, **{
            name: record for name, record in records.items()
            if not (name in discovered and isinstance(index.get(name), dict))}}
    if scan_roots:
        data[project_index.SCAN_ROOTS_KEY] = scan_roots
    _write_json(map_path, data)
    return [f"wrote configs/projects.json ({', '.join(records) or 'scan folders'})", *summary]


def _write_hosts(path: Path) -> list[str]:
    _write_json(path, {"hosts": {}, "canonical_hosts": {}, "excluded_repos": [], "directories": {}})
    return ["wrote configs/project-hosts.json (this machine only)"]


def _write_sources(path: Path, raw: dict[str, Any]) -> list[str]:
    _write_json(path, raw)
    return [f"wrote configs/sources.json ({len(raw['rss']['feeds'])} RSS feeds)"]


# --- refresh ------------------------------------------------------------------------------------


def refresh(root: Path, io, *, complete: Optional[Complete] = None,
            run: Callable[..., Any] = subprocess.run,
            which: Callable[[str], Optional[str]] = _which,
            now: Optional[datetime] = None) -> list[str]:
    """`setup --refresh`: rescan the stored folders, show what changed, write on approval."""
    root = Path(root)
    map_path = root / "configs" / "projects.json"
    if not map_path.exists():
        raise SetupError("configs/projects.json is missing; run `python3 wireline.py setup` first")
    data = _load_json_object(map_path)
    roots = _list(data.get(project_index.SCAN_ROOTS_KEY))
    if not roots:
        raise SetupError("configs/projects.json stores no scan folders (_scan_roots); run "
                         "`python3 wireline.py setup` and pick projects first")
    index = data.get(project_index.INDEX_KEY)
    index = {name: record for name, record in (index.items() if isinstance(index, dict) else ())
             if isinstance(record, dict)}
    dormant = data.get(project_index.DORMANT_KEY)
    dormant = dormant if isinstance(dormant, dict) else {}

    io.say(f"Rescanning {', '.join(roots)} (local reads and `git log`; the model sees only projects "
           "you add or ask to re-describe).")
    scanned = scan([Path(r) for r in roots], run=run, now=now)

    def substitute(name: str, record: dict[str, Any], facts: dict[str, Any]) -> bool:
        return io.confirm(f"{name}: the stored checkout {record.get('path') or '(none)'} was not "
                          f"found; use {facts['path']} instead?", False)

    matches = project_index.match_checkouts(index, scanned, substitute)
    for name, facts in matches.items():
        index[name]["activity"] = facts["activity"]
    moved = {name: facts["path"] for name, facts in matches.items()
             if facts["path"] != str(Path(str(index[name].get("path") or "")).expanduser().resolve())}

    diff = project_index.refresh_diff(index, scanned, matches, dormant)
    _show_diff(io, diff)
    if diff.empty() and not moved:
        io.say("No new, changed, inactive or missing projects; nothing to write.")
        return []

    changes: list[str] = []
    for name, path in moved.items():
        index[name]["path"] = path
        changes.append(f"{name}: checkout now {path}")

    settings = read_env_file(root / SETTINGS_FILE)
    projects_dir = os.environ.get("PROJECTS_DIR", "") or settings.get("PROJECTS_DIR", "")
    model = SetupModel.usable(root, {}, complete, which)
    if diff.changed and io.confirm("Update the stored dependencies of the changed projects?", True):
        redraft = (model is not None and io.interactive
                   and io.confirm("Also re-describe them with the model? (one call each)", False))
        for name, (added, removed) in diff.changed.items():
            record, facts = index[name], matches[name]
            old_paragraph = project_index.routing_paragraph(record)
            record["dependencies"], record["manifests"] = facts["dependencies"], facts["manifests"]
            if redraft:
                drafted, error = _draft_project(io, name, Path(facts["path"]), facts, model, run=run)
                if drafted is None:
                    io.say(f"  {name}: the model draft failed ({error}); description kept")
                else:
                    record.update(drafted)
                    if data.get(name) == old_paragraph:
                        data[name] = project_index.routing_paragraph(record)
            changes.append(f"{name}: +{len(added)} -{len(removed)} dependencies")

    if diff.new:
        if io.interactive:
            changes += _add_new(io, data, index, diff, projects_dir, model, now)
        else:
            io.say("New checkouts are added only interactively (`python3 wireline.py setup --refresh`).")

    routed_parked = [n for n in [*diff.inactive, *diff.missing] if isinstance(data.get(n), str)]
    if routed_parked and io.confirm(
            f"Park {', '.join(routed_parked)} in _dormant (kept and shown in the UI, never offered "
            "as a destination)?", False):
        parked = data.setdefault(project_index.DORMANT_KEY, {})
        for name in routed_parked:
            parked[name] = data.pop(name)
            changes.append(f"parked {name}")

    if not changes:
        io.say("Nothing changed; configs/projects.json left as it was.")
        return []
    io.say("About to write configs/projects.json:\n" + "\n".join(f"  - {c}" for c in changes))
    if not io.confirm("Write configs/projects.json?", True):
        io.say(NOTHING_WRITTEN)
        return []
    data[project_index.INDEX_KEY] = index
    _write_json(map_path, data)
    return [f"wrote configs/projects.json ({'; '.join(changes)})"]


def _show_diff(io, diff: project_index.RefreshDiff) -> None:
    for name, facts in diff.new.items():
        io.say(f"  new:      {name}  {project_index.activity_label(facts['activity'])}  {facts['path']}")
    for name, (added, removed) in diff.changed.items():
        delta = ", ".join([*(f"+{d}" for d in added), *(f"-{d}" for d in removed)])
        io.say(f"  changed:  {name}  dependencies {delta}")
    for name in diff.inactive:
        io.say(f"  inactive: {name}  no commits in 90 days")
    for name in diff.missing:
        io.say(f"  missing:  {name}  checkout not found under the scan folders")


def _add_new(io: Console, data: dict[str, Any], index: dict[str, Any], diff: project_index.RefreshDiff,
             projects_dir: str, model: Optional[SetupModel], now: Optional[datetime]) -> list[str]:
    new = list(diff.new.values())
    io.say("\nNew checkouts:")
    for number, facts in enumerate(new, 1):
        io.say(f"  {number:>3}. {facts['name']:<24} {project_index.activity_label(facts['activity'])}  {facts['path']}")
    while True:
        answer = io.ask("Which should Wireline watch? Numbers or ranges, all, or blank for none")
        if not answer or is_skip(answer):
            return []
        chosen = parse_selection(answer, len(new))
        if chosen is not None:
            break
        io.say(f"Use numbers from 1 to {len(new)}, ranges like 2-4, or all.")
    target = projects_dir.strip()
    if not target:
        parents = {str(Path(r["path"]).parent) for r in index.values()
                   if isinstance(r, dict) and r.get("fileable")}
        target = parents.pop() if len(parents) == 1 else ""
    target = str(Path(target).expanduser().resolve()) if target else ""
    added = []
    for i in chosen:
        facts = new[i]
        facts["fileable"] = (str(Path(facts["path"]).parent) == target
                             and bool(_SAFE_NAME.fullmatch(facts["name"])))
        record = _index_one(io, facts, model, now)
        if record is None:
            continue
        index[facts["name"]] = record
        paragraph = project_index.routing_paragraph(record)
        if facts["fileable"] and paragraph:
            data[facts["name"]] = paragraph
        added.append(f"added {facts['name']}" + ("" if facts["fileable"] else " (search only)"))
    return added


# --- model drafts -------------------------------------------------------------------------------


def _draft(root: Path, profile: str, about: dict[str, Any], io, complete: Optional[Complete],
           *, overrides: dict[str, str]) -> tuple[str, bool]:
    """``(profile text, drafted by the model)``."""
    example_path = root / "configs" / "profile.example.md"
    example = example_path.read_text(encoding="utf-8") if example_path.exists() else ""
    io.say("Asking the model to draft configs/profile.md ...")
    ok, text, error = SetupModel(root, overrides, complete)(
        draft_prompt(profile, example, render_about_me(about)))
    text = _strip_fence(text) if ok else ""
    if not text:
        io.say(f"The model draft failed ({error or 'empty reply'}); keeping the plain profile.")
        return profile, False
    io.say("\n----- model draft -----\n" + text + "\n----- end of draft -----")
    if not io.interactive or io.confirm("Use the model draft for configs/profile.md?", True):
        return text, True
    return profile, False


def _strip_fence(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:markdown|md)?\n(.*)\n```", text, re.DOTALL)
    return (match.group(1).strip() if match else text) + "\n"


if __name__ == "__main__":
    if sys.argv[1:2] != ["model"]:
        raise SystemExit("usage: python3 -m intel.setup_wizard model --root DIR [--check]")
    raise SystemExit(_model_main(sys.argv[2:]))
