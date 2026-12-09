"""The results repo: a private git repo your web agents commit their output to.

Grok Bot X searches land in ``x-search/<request_id>.json`` and scheduled agent reports in
``reports/<date>/<producer>-<topic>.md``. Wireline only reads it, from a local clone
(``GROK_RESULTS_REPO``) whose ``origin`` is the GitHub repo the agents push to.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Mapping, Optional

GIT_TIMEOUT = 120
_GITHUB_REMOTE = re.compile(r"^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
                            r"([\w.-]+/[\w.-]+?)(?:\.git)?/?$")


class ResultsRepoError(RuntimeError):
    """The results repo is not configured or is not a git checkout."""


def repo_path(env: Mapping[str, str] = os.environ) -> Optional[Path]:
    """The local clone from ``GROK_RESULTS_REPO``, or None when unset."""
    raw = env.get("GROK_RESULTS_REPO", "").strip()
    return Path(raw).expanduser() if raw else None


def branch(env: Mapping[str, str] = os.environ) -> str:
    return env.get("GROK_RESULTS_BRANCH", "").strip() or "main"


def require(env: Mapping[str, str] = os.environ) -> Path:
    """The configured clone; ResultsRepoError when unset or not a git checkout."""
    path = repo_path(env)
    if path is None:
        raise ResultsRepoError("GROK_RESULTS_REPO is not set (the local clone of your results repo)")
    if not (path / ".git").exists():
        raise ResultsRepoError(f"GROK_RESULTS_REPO={path} is not a git checkout")
    return path


def git(repo: Path, *args: str, text: bool = True) -> Optional[subprocess.CompletedProcess]:
    """Run one git command in ``repo``; None when git is missing or the command timed out.

    Prompts are disabled so a missing credential fails fast instead of waiting on a terminal.
    """
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text,
                              timeout=GIT_TIMEOUT, check=False,
                              env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    except (OSError, subprocess.TimeoutExpired):
        return None


def has_origin(repo: Path) -> bool:
    done = git(repo, "remote", "get-url", "origin")
    return done is not None and done.returncode == 0


def fetch(repo: Path) -> Optional[str]:
    """``git fetch origin``: updates ``origin/*`` only, never the checked-out branch or files.

    The reason on failure, else None (also for a local-only repo, which has nothing to fetch).
    """
    if not has_origin(repo):
        return None
    done = git(repo, "fetch", "-q", "origin")
    if done is None:
        return "git fetch timed out or git is missing"
    if done.returncode != 0:
        return (done.stderr or done.stdout).strip()[-300:] or f"exit {done.returncode}"
    return None


def revision(repo: Path, ref: str) -> Optional[str]:
    """What to read: ``origin/<ref>`` when it exists, else the local ``<ref>``, else None."""
    for rev in (f"origin/{ref}", ref):
        done = git(repo, "rev-parse", "--verify", "-q", f"{rev}^{{commit}}")
        if done is not None and done.returncode == 0:
            return rev
    return None


def list_files(repo: Path, rev: str, folder: str) -> list[str]:
    """Paths of the files directly in ``folder`` at ``rev``, sorted; [] when it is absent."""
    done = git(repo, "ls-tree", "-z", rev, f"{folder.rstrip('/')}/")
    if done is None or done.returncode != 0:
        return []
    paths = []
    for entry in done.stdout.split("\0"):
        meta, tab, path = entry.partition("\t")
        if tab and meta.split(" ")[1:2] == ["blob"]:
            paths.append(path)
    return sorted(paths)


def read_bytes(repo: Path, rev: str, path: str) -> Optional[bytes]:
    """A file's committed bytes at ``rev``, None if absent."""
    done = git(repo, "show", f"{rev}:{path}", text=False)
    return done.stdout if done is not None and done.returncode == 0 else None


def show(repo: Path, ref: str, path: str) -> Optional[str]:
    """A file's committed text on ``origin/<ref>`` (else the local ``<ref>``), None if absent."""
    rev = revision(repo, ref)
    data = read_bytes(repo, rev, path) if rev else None
    return data.decode("utf-8", errors="replace") if data is not None else None


def blob_url(repo: Path, ref: str, relative: str) -> str:
    """A browsable link to ``relative``: GitHub when origin is on GitHub, else a file URI."""
    done = git(repo, "remote", "get-url", "origin")
    match = _GITHUB_REMOTE.match(done.stdout.strip()) if done and done.returncode == 0 else None
    if match:
        return f"https://github.com/{match.group(1)}/blob/{ref}/{relative}"
    return (repo.resolve() / relative).as_uri()
