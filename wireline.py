#!/usr/bin/env python3
"""Wireline: one entry point for setup, checks, a pipeline run, the review UI and the demo.

    python3 wireline.py setup     # guided, skippable: model, projects, about you -> configs/
                                  # (never reads or writes .env: keys and tokens are yours to add)
    python3 wireline.py setup --refresh   # rescan your project folders, review what changed
    python3 wireline.py doctor    # check config and model access (no model call unless --ping)
    python3 wireline.py run       # collect + score -> select + brief -> triage + file -> wiki
    python3 wireline.py research  # today's sandboxed web research run (--dry-run shows its setup)
    python3 wireline.py ui        # review UI on 127.0.0.1
    python3 wireline.py demo      # offline tour of the loop: X items -> repo proposal -> wiki -> MCP
    python3 wireline.py demo --ui # the same, then the review UI on its output (127.0.0.1:8301)

Standard library only; the UI itself needs its own dependencies (see ui/README.md).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from intel import envfile, setup_wizard  # noqa: E402  (needs the src path above)


def _script_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")]))
    return env


def _settings() -> dict[str, str]:
    """The environment as the pipeline will see it (see ``intel.envfile``)."""
    return envfile.resolve(ROOT)


# --- setup --------------------------------------------------------------------------------------


def _answers_from_args(args: argparse.Namespace) -> dict:
    answers: dict = {}
    if args.answers:
        try:
            answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise setup_wizard.SetupError(f"cannot read answers file {args.answers}: {exc}") from exc
        if not isinstance(answers, dict):
            raise setup_wizard.SetupError("the answers file must hold a JSON object")
    model = dict(answers.get("model") or {})
    for flag, key in (("model_access", "access"), ("model", "model"), ("provider", "provider"),
                      ("api_base", "api_base")):
        if getattr(args, flag):
            model[key] = getattr(args, flag)
    if args.scoring_model:
        model["scoring"] = {**(model.get("scoring") or {}), "model": args.scoring_model}
    if model:
        answers["model"] = model
    for spec in args.project:
        path, _, purpose = spec.partition("=")
        answers.setdefault("projects", []).append({"path": path, "purpose": purpose})
    if args.scan_root:
        answers["scan_roots"] = [*(answers.get("scan_roots") or []),
                                 *(str(Path(p).expanduser().resolve()) for p in args.scan_root)]
    if args.skip:
        answers["skip"] = sorted({*(answers.get("skip") or []), *args.skip})
    if args.rss:
        sources = answers.setdefault("sources", {})
        sources["rss"] = [*(sources.get("rss") or []), *args.rss]
    if args.draft_profile:
        answers["draft_profile"] = True
    return answers


_ANSWER_FLAGS = ("answers", "model_access", "model", "provider", "api_base", "scoring_model", "project", "scan_root", "rss", "draft_profile", "skip")


def cmd_setup(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    # Any answer given on the command line means "no questions", as --answers does.
    unattended = args.non_interactive or any(getattr(args, flag) for flag in _ANSWER_FLAGS)
    try:
        if unattended:
            io = setup_wizard.Unattended(force=args.force)
            if args.refresh:
                summary = setup_wizard.refresh(root, io)
            else:
                summary = setup_wizard.apply(root, _answers_from_args(args), io)
            print("\n".join(summary) if summary else "setup: nothing written")
            if not args.refresh:
                print("\nNext: python3 wireline.py doctor")
            return 0
        if not sys.stdin.isatty():
            print("setup: no terminal; pass --answers FILE or --non-interactive", file=sys.stderr)
            return 2
        io = setup_wizard.Console()
        if args.refresh:
            summary = setup_wizard.refresh(root, io)
            print("\n".join(summary) if summary else "setup: nothing written")
        else:
            setup_wizard.run_setup(root, io)
    except setup_wizard.SetupError as exc:
        print(f"setup: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("\nsetup: stopped; nothing more was written", file=sys.stderr)
        return 130
    return 0


# --- doctor -------------------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    from intel import doctor

    checks = doctor.diagnose(ROOT, do_ping=args.ping, sandbox=args.sandbox)
    print(doctor.render(checks))
    return 1 if any(check.status == doctor.FAIL for check in checks) else 0


# --- run ----------------------------------------------------------------------------------------


def _x_configured(settings: dict[str, str]) -> bool:
    creds = Path(settings.get("XURL_CREDS_PATH", "").strip() or "~/.xurl").expanduser()
    return bool(settings.get("TWITTERAPI_IO_KEY", "").strip()) or creds.exists()


def cmd_run(args: argparse.Namespace) -> int:
    python = sys.executable
    collect = [python, str(ROOT / "scripts/collect.py"), "--hours", str(args.hours)]
    if not _x_configured(_settings()):
        collect.append("--no-x")
    stages = [("agent reports", [python, str(ROOT / "scripts/agent_reports.py")]),
              ("web research", [python, str(ROOT / "scripts/research.py")]),
              ("collect + score", collect)]
    if not args.no_brief:
        stages.append(("select + brief", [python, str(ROOT / "scripts/inbox_analyze.py")]))
    stages.append(("triage", [python, str(ROOT / "scripts/triage.py")]))
    stages.append(("wiki", [python, str(ROOT / "scripts/wiki_update.py")]))
    env = _script_env()
    for name, argv in stages:
        print(f"== {name}: {' '.join(Path(a).name if a.startswith(str(ROOT)) else a for a in argv[1:])}",
              flush=True)
        code = subprocess.run(argv, cwd=ROOT, env=env).returncode
        if code and name in _OPTIONAL_STAGES:
            print(f"run: stage `{name}` failed with exit code {code}; continuing", file=sys.stderr)
        elif code:
            print(f"run: stage `{name}` failed with exit code {code}; stopping", file=sys.stderr)
            return code
    return 0


# A failed research turn retries on the next run; it never holds back the rest of the pipeline.
_OPTIONAL_STAGES = frozenset({"web research"})


def cmd_research(args: argparse.Namespace) -> int:
    argv = [sys.executable, str(ROOT / "scripts/research.py")]
    argv += [flag for flag, on in (("--dry-run", args.dry_run), ("--force", args.force)) if on]
    return subprocess.run(argv, cwd=ROOT, env=_script_env()).returncode


# --- ui -----------------------------------------------------------------------------------------


def _serve_ui(env: dict[str, str], port: str) -> int:
    """Run the review UI in the foreground with ``env`` until it exits or Ctrl-C stops it."""
    ui = ROOT / "ui"
    if shutil.which("uv"):
        argv = ["uv", "run", "--project", str(ui), "python", "-m", "centre.serve"]
    elif all(importlib.util.find_spec(m) for m in ("flask", "waitress")):
        argv = [sys.executable, "-m", "centre.serve"]
        env["PYTHONPATH"] = os.pathsep.join([str(ui / "src"), env["PYTHONPATH"]])
    else:
        print("ui: install uv (https://docs.astral.sh/uv/) or `pip install flask waitress`",
              file=sys.stderr)
        return 2
    print(f"Wireline UI: http://127.0.0.1:{port}/", flush=True)
    try:
        return subprocess.run(argv, cwd=ui, env=env).returncode
    except KeyboardInterrupt:
        return 130


def cmd_ui(args: argparse.Namespace) -> int:
    # The UI's own precedence: the process environment, then ui/.env, then the checkout's files.
    settings = envfile.resolve(ROOT, {**envfile.read_env_file(ROOT / "ui" / ".env"), **os.environ})
    # The UI reads .env itself; settings.env reaches it through the environment.
    env = {**envfile.read_env_file(ROOT / envfile.SETTINGS_FILE), **_script_env()}
    return _serve_ui(env, settings.get("CENTRE_PORT", "").strip() or "8300")


# --- demo ---------------------------------------------------------------------------------------

#: The demo UI's default port: beside `wireline.py ui` (8300), so both can run at once.
DEMO_UI_PORT = 8301


def _demo_ui_env(out: Path) -> dict[str, str]:
    """``scripts/demo.py``'s ``ui_env``: the UI settings that point at one demo's output."""
    spec = importlib.util.spec_from_file_location("wireline_demo", ROOT / "scripts/demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo.ui_env(out)


def cmd_demo(args: argparse.Namespace) -> int:
    if args.port is not None and not args.ui:
        print("demo: --port needs --ui", file=sys.stderr)
        return 2
    # Resolved here: the demo runs from the checkout, but a relative --out means the caller's cwd.
    out = Path(args.out).absolute() if args.out else Path(tempfile.mkdtemp(prefix="wireline-demo-"))
    argv = [sys.executable, str(ROOT / "scripts/demo.py"), "--out", str(out)]
    if args.verbose:
        argv.append("--verbose")
    code = subprocess.run(argv, cwd=ROOT, env=_script_env()).returncode
    if code or not args.ui:
        return code
    port = str(args.port or DEMO_UI_PORT)
    # Set in the UI process only: the process environment beats every settings file, so the UI
    # reads and writes the demo's output and never your store, configs or projects.
    env = {**_script_env(), **_demo_ui_env(out), "CENTRE_PORT": port}
    print(f"\nServing the demo in the review UI; Ctrl-C stops it. Output stays in {out}",
          flush=True)
    return _serve_ui(env, port)


# --- parser -------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wireline.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    setup = sub.add_parser(
        "setup", help="guided setup: model, your projects, about you (every step skippable)",
        description="Seven skippable steps: model (with a real ping), find your projects in the "
                    "folders you type, index them with the model, about you, gap questions, "
                    "review and write, doctor. Or write configs/ from --answers/flags without "
                    "questions. Setup never reads or writes .env: when a choice needs a key or "
                    "token, it names the variable to put there yourself. Existing values are "
                    "replaced only after a yes (or --force when unattended).")
    setup.add_argument("--root", default=str(ROOT), help="checkout to configure (default: this one)")
    setup.add_argument("--refresh", action="store_true",
                       help="rescan the stored project folders; show new, changed and inactive "
                            "projects and write configs/projects.json on approval")
    setup.add_argument("--answers", metavar="FILE", help="JSON answers file; implies --non-interactive")
    setup.add_argument("--non-interactive", action="store_true", help="ask nothing; use flags and --answers")
    setup.add_argument("--force", action="store_true",
                       help="unattended: replace existing settings and config files "
                            "(with --refresh: apply every change)")
    setup.add_argument("--skip", action="append", default=[], choices=setup_wizard.SKIPPABLE,
                       help="unattended: skip a step and leave its files untouched (repeatable)")
    setup.add_argument("--model-access", choices=setup_wizard.MODEL_ACCESS,
                       help="claude, codex, omp or pi (subscription CLI) or api (API key)")
    setup.add_argument("--model", help="model ID to pin (required for api)")
    setup.add_argument("--provider", choices=setup_wizard.PROVIDERS, help="API provider (api access)")
    setup.add_argument("--api-base", help="base URL for the custom provider")
    setup.add_argument("--scoring-model", help="separate, cheaper model ID for scoring")
    setup.add_argument("--project", action="append", default=[], metavar="PATH[=PURPOSE]",
                       help="project checkout and one-line purpose; without a purpose the model "
                            "describes it (repeatable)")
    setup.add_argument("--scan-root", action="append", default=[], metavar="DIR",
                       help="folder `setup --refresh` rescans for projects (repeatable)")
    setup.add_argument("--rss", action="append", default=[], metavar="URL",
                       help="add an RSS/Atom feed to the starter sources (repeatable)")
    setup.add_argument("--draft-profile", action="store_true",
                       help="let the chosen model polish configs/profile.md (one model call)")
    setup.set_defaults(func=cmd_setup)

    doctor = sub.add_parser("doctor", help="check config and model access without spending")
    doctor.add_argument("--ping", action="store_true", help="also make one tiny model call")
    doctor.add_argument("--sandbox", action="store_true",
                        help="(re-)run the sandbox self-test for AGENT_CLI and show its details "
                             "(two tool-using model calls); the tool steps also run it on first use")
    doctor.set_defaults(func=cmd_doctor)

    run = sub.add_parser("run", help="agent reports, web research, collect + score, select + brief, triage, wiki (stops at the first failure; research failures do not stop it)")
    run.add_argument("--hours", type=int, default=24, help="collection window (default 24)")
    run.add_argument("--no-brief", action="store_true", help="skip selection and briefs")
    run.set_defaults(func=cmd_run)

    research = sub.add_parser("research", help="today's web research turn (once a day; skips "
                                                "without a tool-capable agent CLI)")
    research.add_argument("--dry-run", action="store_true",
                          help="print the gate, budget, CLI and tools; no model call")
    research.add_argument("--force", action="store_true", help="run again even if today's run succeeded")
    research.set_defaults(func=cmd_research)

    ui = sub.add_parser("ui", help="start the review UI on 127.0.0.1")
    ui.set_defaults(func=cmd_ui)

    demo = sub.add_parser("demo", help="offline demo on sample items with a stand-in model")
    demo.add_argument("--out", help="new or empty output directory (default: a fresh temp directory)")
    demo.add_argument("--verbose", action="store_true", help="print the pipeline log")
    demo.add_argument("--ui", action="store_true",
                      help="then serve the demo's output in the review UI on 127.0.0.1")
    demo.add_argument("--port", type=int,
                      help=f"port for --ui (default {DEMO_UI_PORT}, beside `ui` on 8300)")
    demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
