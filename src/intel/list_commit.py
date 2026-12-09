"""Commit Wireline's own edit to a project's ``docs/WIRELINE.md`` or ``docs/TODO.md``.

Every list write (``project_delivery``) calls ``commit_list_file`` right after it changes the file,
under the same path lock, so the repo never carries Wireline's edits uncommitted (they used to
block an agent's ``git pull``). Only that one file goes into the commit (``git commit -- <path>``:
anything else staged or edited in the checkout is left alone) and only on ``main``; on another
branch, during a merge, or when git fails, the edit stays uncommitted (and unstaged, unless it was
staged before) and the next write commits it. Hooks are skipped: a doc-only commit must not run a repo's test suite. An agent's unsaved edit
to the same file at that moment would be included (an accepted trade-off).

Stdlib only and no relative imports: ``project_delivery`` embeds this source verbatim in the
helper it runs on remote hosts, so both hosts commit with one implementation. Never raises.
"""
import os
import subprocess

COMMIT_BRANCH = "main"
GIT_TIMEOUT = 20


def commit_list_file(repo, name):
    """Commit ``docs/<name>`` alone in the checkout ``repo``; returns ``"committed"`` or why not."""
    path = "docs/" + name

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True,
            timeout=GIT_TIMEOUT, stdin=subprocess.DEVNULL, check=False,
        )

    try:
        top = git("rev-parse", "--show-toplevel")
        # Never an enclosing repository: only the project checkout itself.
        if top.returncode != 0 or os.path.realpath(top.stdout.strip()) != os.path.realpath(str(repo)):
            return "not a git checkout"
        branch = git("symbolic-ref", "--short", "-q", "HEAD").stdout.strip()
        if branch != COMMIT_BRANCH:
            return "on branch " + (branch or "(detached)") + ", not " + COMMIT_BRANCH
        if git("rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0:
            return "merge in progress"
        if not git("status", "--porcelain", "--", path).stdout.strip():
            return "nothing to commit"
        staged_before = git("diff", "--cached", "--quiet", "--", path).returncode != 0
        add = git("add", "--", path)
        if add.returncode != 0:
            return "git add failed: " + " ".join(add.stderr.split())[:200]
        done = git("-c", "core.hooksPath=/dev/null", "commit", "-q", "--no-verify",
                   "-m", "Update " + path + " from Wireline", "--", path)
        if done.returncode != 0:
            # Leave the index as it was, so the repo's next commit does not carry this file.
            if not staged_before:
                git("reset", "-q", "--", path)
            return "git commit failed: " + " ".join((done.stderr or done.stdout).split())[:200]
        return "committed"
    except (OSError, subprocess.SubprocessError) as exc:
        return "git failed: " + type(exc).__name__


def commit_problem(outcome):
    """True when ``outcome`` is a failure worth logging (not a deliberate skip)."""
    return outcome.startswith(("git ", "not a git"))
