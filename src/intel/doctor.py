"""`wireline.py doctor`: is this checkout ready to run? No model call unless ``ping`` is asked.

Checks the config files with the loaders the pipeline itself uses, says which sources and outputs
are on, whether each model role can run (CLI on PATH, key present, model pinned) and whether the
state directory is writable. Each problem carries the next step. Secrets are never printed: for a
key or token the settings call for, doctor says only whether it is set.

    PYTHONPATH=src python3 -m intel.doctor --root /path/to/checkout [--ping] [--no-discover]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import agent_turn, llm_backend, paths, sandbox_canary
from .envfile import SECRETS_FILE, SETTINGS_FILE, load_settings

OK, WARN, FAIL = "ok", "warn", "fail"
PING_PROMPT = "Reply with the single word OK."


@dataclass(frozen=True)
class Check:
    status: str
    name: str
    detail: str
    fix: str = ""


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip() == "1"


def _set(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def check_settings_files(root: Path) -> list[Check]:
    """Whether the two settings files exist; ``.env`` is only stat-ed here, never read."""
    settings = root / SETTINGS_FILE
    out = [Check(OK, "settings", f"{SETTINGS_FILE} present" if settings.exists()
                 else f"no {SETTINGS_FILE} yet (`python3 wireline.py setup` writes it)")]
    secrets = root / SECRETS_FILE
    if not secrets.exists():
        out.append(Check(OK, SECRETS_FILE, "not present (needed only for keys and tokens)"))
    elif secrets.stat().st_mode & 0o077:
        out.append(Check(WARN, SECRETS_FILE, "readable by other users", f"chmod 600 {secrets}"))
    else:
        out.append(Check(OK, SECRETS_FILE, "present, mode 0600"))
    return out


def needed_secrets(env: Mapping[str, str]) -> list[tuple[str, ...]]:
    """The secret variables the settings in ``env`` call for. Each entry lists the names any one
    of which will do, the one to suggest first."""
    def get(key: str) -> str:
        return str(env.get(key, "")).strip()

    needed: list[tuple[str, ...]] = []
    analysis = get("LLM_BACKEND").lower() or "api"
    if "api" in (analysis, get("SCORING_BACKEND").lower() or analysis):
        provider = llm_backend.API_PROVIDERS.get(get("LLM_PROVIDER").lower() or "openrouter")
        if provider and provider.key_env:
            needed.append((provider.key_env, "LLM_API_KEY"))
    if get("TELEGRAM_ENABLED") == "1":
        needed.append(("TELEGRAM_BOT_TOKEN",))
    if get("EMAIL_ENABLED") == "1":
        needed.append(("SMTP_PASSWORD",) if get("EMAIL_PROVIDER").lower() == "smtp" else ("RESEND_API_KEY",))
    return needed


def secret_label(names: tuple[str, ...]) -> str:
    return names[0] + (f" (or {', '.join(names[1:])})" if len(names) > 1 else "")


def check_secrets() -> Check:
    """Set or missing, for every secret the loaded settings call for; values are never read out."""
    needed = needed_secrets(os.environ)
    if not needed:
        return Check(OK, "secrets", "none needed by these settings")
    missing = [names for names in needed if not any(_set(name) for name in names)]
    detail = "; ".join(f"{secret_label(names)} {'missing' if names in missing else 'set'}"
                       for names in needed)
    if missing:
        return Check(FAIL, "secrets", detail,
                     f"add {', '.join(names[0] + '=...' for names in missing)} to {SECRETS_FILE} yourself")
    return Check(OK, "secrets", detail)


def check_profile(configs: Path) -> Check:
    path = configs / "profile.md"
    if not path.exists():
        return Check(WARN, "profile.md", "missing: the collector skips personalised scoring",
                     "run `python3 wireline.py setup` or copy configs/profile.example.md to configs/profile.md")
    text = path.read_text(encoding="utf-8")
    if not text.strip() or "<one paragraph" in text or "<topic>" in text:
        return Check(WARN, "profile.md", "still the template", "describe your interests in configs/profile.md")
    return Check(OK, "profile.md", f"{len(text.splitlines())} lines")


def check_about_me(configs: Path) -> Check:
    path = configs / "about-me.md"
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return Check(FAIL, "about-me.md", "missing or empty: batch triage refuses to run",
                     "run `python3 wireline.py setup` or copy configs/about-me.example.md to configs/about-me.md")
    return Check(OK, "about-me.md", "present")


def check_sources(configs: Path) -> tuple[Check, set[str]]:
    from .sources import SourcesConfigError, enabled_lanes, load_config

    own = configs / "sources.json"
    path = own if own.exists() else configs / "sources.example.json"
    try:
        config = load_config(path)
    except (OSError, SourcesConfigError) as exc:
        return Check(FAIL, "sources", str(exc), f"fix {path.name} (see configs/sources.example.json)"), set()
    lanes = enabled_lanes(config)
    counts = {"rss": len(config["rss"]["feeds"]), "github": len(config["github"]["repos"]),
              "telegram": len(config["telegram"]["channels"])}
    parts = [f"{lane} ({counts[lane]})" if lane in counts else lane for lane in sorted(lanes)]
    origin = "" if path == own else " — starter example; run setup to make configs/sources.json"
    if not lanes:
        return Check(WARN, "sources", f"no source enabled in {path.name}", "enable a source in configs/sources.json"), lanes
    return Check(OK, "sources", f"{', '.join(parts)}{origin}"), lanes


def check_vocabulary(configs: Path) -> Check:
    from .vocabulary import load_collections, load_vocabulary

    own = configs / "vocabulary.json"
    try:
        if own.exists():
            load_vocabulary(own)
        collections = load_collections(configs / "collections.json")
    except (OSError, ValueError) as exc:
        return Check(FAIL, "vocabulary", str(exc), "fix configs/vocabulary.json or configs/collections.json")
    source = "configs/vocabulary.json" if own.exists() else "built-in defaults"
    return Check(OK, "vocabulary", f"{source}; {len(collections)} collections")


def check_focus(configs: Path) -> Check:
    from .focus import load_focus_registry

    try:
        registry = load_focus_registry(configs / "focus.json")
    except ValueError as exc:
        return Check(FAIL, "focus", str(exc), "fix configs/focus.json (see configs/focus.example.json)")
    count = len(registry.keys)
    return Check(OK, "focus", f"{count} area(s)" if count else "none (optional)")


def check_projects(configs: Path, *, discover: bool = True) -> Check:
    """The project map and host config; with ``discover``, also look for the checkouts."""
    from .brief_engine import load_project_map
    from .project_delivery import (ProjectDeliveryError, default_projects_root,
                                   discover_project_targets, load_host_config)

    map_path = Path(os.environ.get("PROJECTS_MAP", "") or configs / "projects.json").expanduser()
    if not map_path.exists():
        return Check(OK, "projects", "none configured: results stay in the Inbox")
    try:
        json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Check(FAIL, "projects", f"{map_path.name}: {exc}", "fix the JSON in configs/projects.json")
    described = load_project_map(map_path)
    hosts_path = configs / "project-hosts.json"
    if not hosts_path.exists():
        return Check(FAIL, "projects", "configs/project-hosts.json is missing, so no project is offered",
                     "copy configs/project-hosts.example.json (or rerun setup and pick a project)")
    try:
        hosts = load_host_config(hosts_path)
    except ProjectDeliveryError as exc:
        return Check(FAIL, "projects", f"project-hosts.json: {exc}", "fix configs/project-hosts.json")
    if hosts.remote_hosts:
        return Check(OK, "projects", f"{len(described)} described; remote hosts not contacted by doctor")
    if not discover:
        return Check(OK, "projects", f"{len(described)} described; checkouts not looked up")
    root = default_projects_root()
    discovery = discover_project_targets(root, hosts_path)
    found = {target.name for target in discovery.targets}
    missing = sorted(set(described) - found)
    if discovery.errors or missing:
        problem = "; ".join([*discovery.errors.values(), *(f"{name} not found" for name in missing)])
        return Check(WARN, "projects", f"under {root}: {problem}",
                     "set PROJECTS_DIR to the directory holding your checkouts")
    return Check(OK, "projects", f"{', '.join(sorted(described))} under {root}")


def describe_role(role: str, which: Callable[[str], Optional[str]]) -> str:
    name = llm_backend.backend(role)
    model_id = llm_backend.model(role)
    if name == "cli":
        custom = os.environ.get("LLM_CLI_COMMAND", "").strip()
        preset = os.environ.get("LLM_CLI", "").strip().lower()
        if custom:
            return "cli, custom command (its own login)"
        spec = llm_backend.CLI_PRESETS.get(preset)
        where = which(preset) if preset else None
        keyed = [key for key in (spec.key_env if spec else ()) if _set(key)]
        mode = f"API key ({keyed[0]} set)" if keyed else "subscription login"
        return (f"cli `{preset}` at {where or 'not found'}, {mode}, "
                f"model {model_id or 'CLI default'}")
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower() or "openrouter"
    spec_api = llm_backend.API_PROVIDERS.get(provider)
    key_env = spec_api.key_env if spec_api else ""
    has_key = _set("LLM_API_KEY") or bool(key_env and _set(key_env))
    return f"api `{provider}`, key {'present' if has_key else 'missing'}, model {model_id or 'not set'}"


#: The usual fix when an installed CLI preset fails a call: its subscription login is missing or
#: expired. Keys follow ``llm_backend.CLI_PRESETS``.
CLI_LOGIN_FIX = {
    "claude": "run `claude` and log in (or set ANTHROPIC_API_KEY)",
    "codex": "run `codex login` (or set OPENAI_API_KEY)",
    "omp": "run `omp` and log in with /login (or set OPENAI_API_KEY)",
    "pi": "run `pi` and log in with /login (or set OPENAI_API_KEY)",
}


def model_fix(problem: str = "") -> str:
    """The next step for a model that is misconfigured (``problem``) or failed a call."""
    if "not found on PATH" in problem:
        return f"install `{problem.split('`')[1]}` and put it on PATH"
    if problem:
        return f"rerun `python3 wireline.py setup` or edit the model lines in {SETTINGS_FILE}"
    if llm_backend.backend(llm_backend.ANALYSIS) == "cli":
        if os.environ.get("LLM_CLI_COMMAND", "").strip():
            return "run the LLM_CLI_COMMAND command by hand and log it in"
        preset = os.environ.get("LLM_CLI", "").strip().lower()
        return CLI_LOGIN_FIX.get(preset, "check the CLI login")
    return f"check the API key in {SECRETS_FILE}, and the provider and pinned model ID in {SETTINGS_FILE}"


def check_model(role: str, which: Callable[[str], Optional[str]]) -> Check:
    problem = llm_backend.configuration_error(role, which=which)
    label = f"model ({role})"
    if problem:
        return Check(FAIL, label, problem, model_fix(problem))
    return Check(OK, label, describe_role(role, which))


def check_codex() -> list[Check]:
    """One WARN when a role runs the bare ``codex`` preset: it has no tool-less mode (llm_backend)."""
    if os.environ.get("LLM_CLI_COMMAND", "").strip() or \
            os.environ.get("LLM_CLI_ISOLATION_COMMAND", "").strip() or \
            os.environ.get("LLM_CLI", "").strip().lower() != "codex":
        return []
    if not any(llm_backend.backend(role) == "cli" for role in (llm_backend.ANALYSIS, llm_backend.SCORING)):
        return []
    return [Check(WARN, "codex", "codex has no tool-less mode: it runs in its read-only sandbox, "
                  "so the model can read any file this user can read",
                  "LLM_CLI_ISOLATION_COMMAND can wrap it in a sandbox launcher that hides them")]


def check_lanes(source_lanes: set[str]) -> list[Check]:
    out: list[Check] = []
    from .inbox_analysis import briefs_enabled, queue_judgement_enabled, selection_enabled

    if briefs_enabled():
        if not selection_enabled():
            picker = "top-scored cutoff (SELECTION_ENABLED=0)"
        elif queue_judgement_enabled():
            picker = "model selection (queue judgement)"
        else:
            picker = "model selection (one list pass, SELECTION_TOURNAMENT=0)"
        out.append(Check(OK, "briefs", f"on; {picker} picks the full reads"))
    else:
        out.append(Check(WARN, "briefs", "off (BRIEFS_ENABLED=0)",
                         f"remove BRIEFS_ENABLED=0 from {SETTINGS_FILE} to turn full reads on"))
    x_on = _set("TWITTERAPI_IO_KEY") or Path(
        os.environ.get("XURL_CREDS_PATH", "~/.xurl")).expanduser().exists()
    out.append(Check(OK, "x sources", "credentials found" if x_on else "off (no xurl login or TWITTERAPI_IO_KEY)"))
    outputs = []
    if _flag("TELEGRAM_ENABLED"):
        if not (_set("TELEGRAM_BOT_TOKEN") and (_set("TELEGRAM_CHAT_ID_PUSH") or _set("TELEGRAM_FORUM_CHAT_ID"))):
            out.append(Check(FAIL, "telegram", "TELEGRAM_ENABLED=1 without a bot token and chat",
                             f"set TELEGRAM_CHAT_ID_PUSH in {SETTINGS_FILE} and TELEGRAM_BOT_TOKEN "
                             f"in {SECRETS_FILE}"))
        else:
            outputs.append("telegram")
    if _flag("EMAIL_ENABLED"):
        if not _set("EMAIL_TO"):
            out.append(Check(FAIL, "email", "EMAIL_ENABLED=1 without EMAIL_TO",
                             f"set EMAIL_TO in {SETTINGS_FILE}"))
        else:
            outputs.append("email" + ("" if _flag("NEWSLETTER_ENABLED") else " (NEWSLETTER_ENABLED off)"))
    from .setup_wizard import DISCORD_DIGEST_ENV

    if _set(DISCORD_DIGEST_ENV):
        outputs.append("discord")
    # Same rule as the senders: Telegram takes every alert once it is on; Discord only without it.
    if _flag("TELEGRAM_ENABLED") and _set("TELEGRAM_BOT_TOKEN"):
        alerts = "telegram" if "telegram" in outputs else "nowhere (Telegram has no chat)"
    else:
        alerts = "discord" if _set(DISCORD_DIGEST_ENV) else "nowhere"
    out.append(Check(OK, "delivery", f"{', '.join(outputs) or 'UI only (no push channel)'}; "
                     f"alerts to {alerts}"))
    if not source_lanes and not x_on:
        out.append(Check(WARN, "collection", "nothing will be collected", "enable a source in configs/sources.json"))
    return out


def check_tools(source_lanes: set[str], which: Callable[[str], Optional[str]]) -> list[Check]:
    """Optional add-ons: yt-dlp for YouTube transcripts, the Grok results checkout."""
    out: list[Check] = []
    if "youtube" in source_lanes and which("yt-dlp") is None:
        out.append(Check(WARN, "youtube", "enabled, but `yt-dlp` is not on PATH, so videos get no "
                         "transcripts", "install yt-dlp (see docs/youtube.md)"))
    repo = os.environ.get("GROK_RESULTS_REPO", "").strip()
    if repo:
        path = Path(repo).expanduser()
        if (path / ".git").exists():
            out.append(Check(OK, "grok results", f"{path} is a git checkout"))
        else:
            out.append(Check(FAIL, "grok results", f"GROK_RESULTS_REPO={path} is not a git checkout",
                             "point it at your local clone of the results repo (see docs/grok-bot.md)"))
    return out


def check_agent_steps(which: Callable[[str], Optional[str]]) -> list[Check]:
    """The two tool-using steps: web research (on by default) and the code check (off). An
    available step runs only after its CLI build passes the sandbox self-test, which runs on first
    use; this reports the cached state (no model call here)."""
    cli, _reason = agent_turn.agent_cli(which)
    verdict: Optional[str] = None
    state = ""
    out = []
    for step, available, detail in agent_turn.describe_steps(which):
        label = "web research" if step == agent_turn.RESEARCH else "code check"
        if not available:
            skipping = detail.startswith("skips:")
            fix = f"set AGENT_CLI=claude or AGENT_CLI=omp in {SETTINGS_FILE}" if skipping else ""
            out.append(Check(OK, label, detail, fix))  # skipping is a supported setup
            continue
        if verdict is None:
            verdict, _line = sandbox_canary.check(cli)
            state = sandbox_canary.status_line(cli)
        if verdict == sandbox_canary.FAILED:
            out.append(Check(WARN, label, f"{detail}; skips: {state}",
                             f"fix the cause, then run `{sandbox_canary.RERUN}`"))
        else:
            out.append(Check(OK, label, f"{detail}; {state}"))
    return out


def check_sandbox(which: Callable[[str], Optional[str]]) -> list[Check]:
    """Run the sandbox self-test for the configured agent CLI: two tool-using model calls."""
    cli, reason = agent_turn.agent_cli(which)
    if not cli:
        return [Check(FAIL, "sandbox self-test", f"not run: {reason}",
                      f"set AGENT_CLI=claude or AGENT_CLI=omp in {SETTINGS_FILE}")]
    result = sandbox_canary.run_canary(cli)
    status = OK if result.passed else FAIL
    summary = (f"{cli} held; the tool steps may run until {cli} or its turn configuration changes"
               if result.passed else f"{cli} did not hold; the tool steps skip for 24 hours")
    fix = "" if result.passed else ("an inconclusive turn usually means a login or timeout problem: "
                                    f"fix it and rerun `{sandbox_canary.RERUN}`")
    return [Check(status, "sandbox self-test", summary, fix),
            *(Check(status, "sandbox self-test", line) for line in result.lines)]


def check_state_dir(root: Path) -> Check:
    configured = os.environ.get("INTEL_STATE_DIR", "").strip()
    state = paths.checkout_path(configured, root) if configured else root / "state"
    if state.is_dir():
        try:
            with tempfile.TemporaryFile(dir=state):
                pass
        except OSError as exc:
            return Check(FAIL, "state dir", f"{state} not writable: {exc}", f"fix the permissions of {state}")
        return Check(OK, "state dir", f"{state} writable")
    parent = state
    while not parent.exists():
        parent = parent.parent
    if parent.is_dir() and os.access(parent, os.W_OK | os.X_OK):
        return Check(OK, "state dir", f"{state} will be created on the first run")
    return Check(FAIL, "state dir", f"cannot create {state}", f"create {state} and make it writable")


def ping(complete: Optional[Callable[..., Any]] = None) -> Check:
    """One tiny analysis-role call."""
    complete = complete or llm_backend.complete
    ok, text, error = complete(PING_PROMPT, purpose="doctor", timeout=120)
    if ok and text.strip():
        return Check(OK, "ping", f"the analysis model replied ({len(text.strip())} chars)")
    return Check(FAIL, "ping", error or "empty reply", f"{model_fix()}, then rerun")


def diagnose(root: Path, *, do_ping: bool = False, which: Callable[[str], Optional[str]] = shutil.which,
             complete: Optional[Callable[..., Any]] = None, discover: bool = True,
             sandbox: bool = False) -> list[Check]:
    """Load ``root``'s settings into the environment (as the scripts do) and run every check.

    ``discover=False`` checks the project config without looking for checkouts on disk;
    ``sandbox=True`` also runs the sandbox self-test (two model calls) before reporting the steps."""
    root = Path(root)
    configs = root / "configs"
    load_settings(root)
    checks = [*check_settings_files(root), check_profile(configs), check_about_me(configs)]
    sources, lanes = check_sources(configs)
    checks += [sources, check_vocabulary(configs), check_focus(configs),
               check_projects(configs, discover=discover),
               check_model(llm_backend.ANALYSIS, which), check_model(llm_backend.SCORING, which),
               *check_codex()]
    canary = check_sandbox(which) if sandbox else []
    checks += check_lanes(lanes) + check_tools(lanes, which) + check_agent_steps(which) + canary
    checks += [check_secrets(), check_state_dir(root)]
    if do_ping:
        if any(c.status == FAIL and c.name == f"model ({llm_backend.ANALYSIS})" for c in checks):
            checks.append(Check(FAIL, "ping", "skipped: the analysis model is not configured"))
        else:
            checks.append(ping(complete))
    return checks


def render(checks: list[Check]) -> str:
    lines = []
    for check in checks:
        lines.append(f"[{check.status:<4}] {check.name}: {check.detail}")
        if check.fix and check.status != OK:
            lines.append(f"       -> {check.fix}")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    if fails:
        lines.append(f"\n{fails} problem(s) to fix before `python3 wireline.py run`.")
    elif warns:
        lines.append(f"\nReady, with {warns} warning(s). Next: `python3 wireline.py run`.")
    else:
        lines.append("\nReady. Next: `python3 wireline.py run`.")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m intel.doctor", description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, help="the checkout to check")
    parser.add_argument("--ping", action="store_true", help="also make one tiny model call")
    parser.add_argument("--no-discover", action="store_true", help="do not look for project checkouts")
    args = parser.parse_args(argv)
    checks = diagnose(Path(args.root), do_ping=args.ping, discover=not args.no_discover)
    print(render(checks))
    return 1 if any(check.status == FAIL for check in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
