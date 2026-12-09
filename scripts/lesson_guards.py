"""Fail when a mechanized lesson regresses in the repository."""

from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Callable

STACK_ROOT = Path(__file__).resolve().parents[1]

_SCAN_ROOTS = ("src", "scripts", "configs", "ui/src")
_SKIP_PARTS = {"__pycache__", ".git", "state", "node_modules"}
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*-latest")
_INLINE_COMMENT = re.compile(r"\s#")


def _files(root: Path, bases: Iterable[str], suffix: str) -> Iterable[Path]:
    for base in bases:
        directory = root / base
        if not directory.exists():
            continue
        for path in directory.rglob(f"*{suffix}"):
            if not (_SKIP_PARTS & set(path.relative_to(root).parts)):
                yield path


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _parse(path: Path) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def check_no_latest_model_ids(root: Path) -> list[str]:
    """Enforce the lesson "Pin model ids; never `-latest`" from the original cost spike."""
    violations: list[str] = []
    for path in _files(root, _SCAN_ROOTS, ".py"):
        try:
            tree = _parse(path)
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and _MODEL_ID.fullmatch(node.value.strip()):
                violations.append(f"{_relative(root, path)}:{node.lineno}: model id ends in -latest")
    for path in _files(root, ("configs",), ".json"):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in re.finditer(r'"([A-Za-z0-9][A-Za-z0-9._:/-]*-latest)"', line):
                if not line[match.end():].lstrip().startswith(":"):
                    violations.append(f"{_relative(root, path)}:{line_no}: model id ends in -latest")
    env_path = root / ".env.example"
    if env_path.exists():
        for line_no, line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("#") or "=" not in line:
                continue
            value = line.split("=", 1)[1].strip().strip("'\"")
            if _MODEL_ID.fullmatch(value):
                violations.append(f".env.example:{line_no}: model id ends in -latest")
    return violations


def check_single_dotenv_parser(root: Path) -> list[str]:
    """Enforce the lesson that hand-copied dotenv parsers must have named owners."""
    allowed = {"src/intel/envfile.py", "ui/src/centre/config.py"}
    homes = " and ".join(sorted(allowed))
    violations: list[str] = []
    for path in _files(root, _SCAN_ROOTS, ".py"):
        relative = _relative(root, path)
        try:
            tree = _parse(path)
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in {"load_settings", "load_dotenv_file", "_load_dotenv"} and relative not in allowed):
                violations.append(f"{relative}:{node.lineno}: dotenv parser is only allowed in {homes}")
    return violations


def check_dotenv_before_argparse(root: Path) -> list[str]:
    """Enforce the dead-knob lesson that dotenv must load before argparse reads environment defaults."""
    violations: list[str] = []
    for path in _files(root, ("scripts",), ".py"):
        try:
            tree = _parse(path)
        except (OSError, SyntaxError):
            continue
        dotenv_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and ((isinstance(node.func, ast.Name) and node.func.id in {"load_settings", "load_dotenv_file", "_load_dotenv"})
                             or (isinstance(node.func, ast.Attribute) and node.func.attr in {"load_settings", "load_dotenv_file", "_load_dotenv"}))]
        parser_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute) and node.func.attr == "ArgumentParser"
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "argparse"]
        if dotenv_lines and parser_lines and min(dotenv_lines) >= min(parser_lines):
            violations.append(f"{_relative(root, path)}:{min(parser_lines)}: ArgumentParser is constructed before dotenv is loaded")
    return violations


def check_urllib_requests_set_user_agent(root: Path) -> list[str]:
    """Enforce the lesson that Cloudflare-fronted APIs reject Python urllib's default user agent."""
    violations: list[str] = []
    for path in _files(root, ("src/intel",), ".py"):
        try:
            tree = _parse(path)
        except (OSError, SyntaxError):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "Request"
                    and isinstance(func.value, ast.Attribute) and func.value.attr == "request"
                    and isinstance(func.value.value, ast.Name) and func.value.value.id == "urllib"):
                continue
            if any(keyword.arg == "headers" for keyword in node.keywords):
                continue
            variable = next((target.id for assign in ast.walk(tree) if isinstance(assign, ast.Assign)
                             and assign.value is node for target in assign.targets if isinstance(target, ast.Name)), None)
            end_line = node.end_lineno or node.lineno
            nearby = lines[max(0, node.lineno - 4):end_line + 3]
            if variable and any(re.search(rf"\b{re.escape(variable)}\.add_header\(", line) for line in nearby):
                continue
            violations.append(f"{_relative(root, path)}:{node.lineno}: urllib Request appears to send no headers")
    return violations


def check_env_example_has_no_inline_comments(root: Path) -> list[str]:
    """Enforce the outage lesson that whitespace-preceded inline comments cannot enter dotenv values."""
    path = root / ".env.example"
    if not path.exists():
        return []
    violations: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        raw = stripped.split("=", 1)[1]
        quoted = raw.strip()
        if len(quoted) >= 2 and quoted[0] == quoted[-1] and quoted[0] in ("'", '"'):
            continue
        if _INLINE_COMMENT.search(raw):
            violations.append(f".env.example:{line_no}: whitespace-preceded # starts an inline comment")
    return violations


def check_operator_prompts_use_house_voice(root: Path) -> list[str]:
    """Enforce the lesson that every operator-facing prompt shares one voice block."""
    owners = (
        "src/intel/brief_engine.py",       # per-save source briefs and Inbox decisions
        "src/intel/newsletter.py",         # editorial brief behind the push and the email
        "src/intel/triage.py",             # batch triage: Inbox proposal cards and urgent pushes
    )
    violations: list[str] = []
    for relative in owners:
        path = root / relative
        if not path.exists():
            continue
        if "HOUSE_VOICE" not in path.read_text(encoding="utf-8"):
            violations.append(f"{relative}:1: operator-facing prompt does not apply voice.HOUSE_VOICE")
    return violations


Check = Callable[[Path], list[str]]
CHECKS: list[tuple[str, Check, str]] = [
    ("no_latest_model_ids", check_no_latest_model_ids, "Pin model ids; never -latest"),
    ("single_dotenv_parser", check_single_dotenv_parser, "Own dotenv parsing in exactly two documented homes"),
    ("dotenv_before_argparse", check_dotenv_before_argparse, "Load dotenv before argparse reads defaults"),
    ("urllib_requests_set_user_agent", check_urllib_requests_set_user_agent, "Send headers with urllib requests"),
    ("env_example_has_no_inline_comments", check_env_example_has_no_inline_comments, "Keep inline comments out of dotenv values"),
    ("operator_prompts_use_house_voice", check_operator_prompts_use_house_voice,
     "Apply voice.HOUSE_VOICE in every operator-facing prompt"),
]


def main() -> int:
    """Run every guard so one invocation enforces all mechanized lessons."""
    violations = [violation for _, check, _ in CHECKS for violation in check(STACK_ROOT)]
    for violation in violations:
        print(violation)
    if violations:
        print(f"lesson guards: {len(violations)} violation(s) across {len(CHECKS)} checks")
        return 1
    print(f"lesson guards: all {len(CHECKS)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
