"""Safe discovery and Wireline-list-only delivery (``docs/WIRELINE.md``) for project repositories."""

from __future__ import annotations

import base64
import errno
import fcntl
import json
import logging
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Optional, TypeVar, cast

from . import delivery_lock, list_commit
from . import project_list_text as list_text
from .project_list_text import ProjectDeliveryError

logger = logging.getLogger(__name__)

DEFAULT_PROJECT_HOSTS = (
    Path(__file__).resolve().parents[2] / "configs" / "project-hosts.json"
)
# This host's label in target keys (``<host>:<project>``) and receipts: the short hostname.
# The label local filings carry (``<host>:<project>``); WIRELINE_HOST_LABEL overrides the hostname.
LOCAL_HOST = os.getenv("WIRELINE_HOST_LABEL", "").strip() or socket.gethostname().split(".")[0]
# Automatic deliveries live in the repo's ``docs/WIRELINE.md`` (the Wireline list); every operator
# send goes to its own ``docs/TODO.md`` instead. The list's text model
# (layout, entry blocks, Done section) is ``project_list_text``, which the remote helper program
# embeds verbatim.
_LIST = "WIRELINE.md"
_TODO = "TODO.md"  # the repo's own to-do; every operator send appends to it
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_HOST = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_SAFE_SSH_TARGET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$")
_SSH_TIMEOUT_SECONDS = 15
_MAX_REMOTE_OUTPUT = 64 * 1024
# A list read returns the whole file (a long-lived list can reach hundreds of KB, JSON-escaped).
_MAX_LIST_READ_OUTPUT = 8 * 1024 * 1024
_PIPE_DRAIN_TIMEOUT_SECONDS = 1.0
_TERMINATION_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class ProjectTarget:
    key: str
    name: str
    host: str
    root: Path
    ssh_target: str = ""
    # The checkout's directory under ``root``; the logical ``name`` unless the host config's
    # ``directories`` map renames this host's checkout.
    directory: str = ""

    def __post_init__(self) -> None:
        if not self.directory:
            object.__setattr__(self, "directory", self.name)

    @property
    def checkout(self) -> Path:
        """The checkout's path on its host."""
        return Path(self.root) / self.directory


def default_projects_root() -> Path:
    """``$PROJECTS_DIR`` as given, else the directory holding this checkout, resolved to its real
    path (an explicitly given symlink is refused)."""
    configured = os.getenv("PROJECTS_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[3]



@dataclass(frozen=True)
class ProjectDiscovery:
    targets: tuple[ProjectTarget, ...]
    errors: dict[str, str]


@dataclass(frozen=True)
class ProjectWriteResult:
    receipt: str
    wrote: bool


# ``withdrawn``: the entry was removed; ``absent``: it was already gone; ``ticked``: kept, done.
WITHDRAW_OUTCOMES = ("withdrawn", "absent", "ticked")


@dataclass(frozen=True)
class ProjectWithdrawResult:
    receipt: str
    outcome: str

    @property
    def wrote(self) -> bool:
        return self.outcome == "withdrawn"


class ProjectListChanged(ProjectDeliveryError):
    """The Wireline list changed since the version a list review was computed against."""


@dataclass(frozen=True)
class ListEntry:
    """One entry block; ``key`` is ``inbox-result:<id>``/``library-subject:<sha>`` from its
    marker, else ``text:<sha1 of its checklist text>[:12]``."""

    key: str
    result_id: Optional[str]
    checked: bool
    section: str  # high | medium | low | loose | done
    title: str
    text: str


@dataclass(frozen=True)
class ProjectList:
    version: str
    entries: tuple[ListEntry, ...]


@dataclass(frozen=True)
class ApplyResult:
    wrote: bool
    version: str
    moved: tuple[str, ...]
    done: tuple[str, ...]
    unknown: tuple[str, ...]
    counts: dict[str, int]



Run = Callable[..., object]


def _valid_name(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(_SAFE_NAME.fullmatch(value))
        and value not in {".", ".."}
    )


def _valid_host(value: object) -> bool:
    return isinstance(value, str) and bool(_SAFE_HOST.fullmatch(value))


def _validate_remote_root(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ProjectDeliveryError(
            "remote project root must be a non-empty absolute path"
        )
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or (value != "/" and value.startswith("//"))
        or str(path) != value
        or ".." in path.parts
    ):
        raise ProjectDeliveryError(f"invalid remote project root: {value!r}")
    return value


@dataclass(frozen=True)
class HostConfig:
    remote_hosts: list[tuple[str, str, Path]]
    canonical: dict[str, str]
    excluded: set[str]
    # Local checkout directory per logical project, only where the two differ.
    directories: dict[str, str]


def _read_host_config(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise ProjectDeliveryError(
            f"could not read project host config: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ProjectDeliveryError(f"invalid project host config JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProjectDeliveryError("project host config must be an object")
    return raw


def _parse_directories(raw: dict) -> dict[str, str]:
    directories = raw.get("directories", {})
    if not isinstance(directories, dict):
        raise ProjectDeliveryError("project host config directories must be an object")
    parsed: dict[str, str] = {}
    for name, directory in directories.items():
        if (
            not _valid_name(name)
            or not _valid_name(directory)
            or directory == name
            or directory in parsed.values()
        ):
            raise ProjectDeliveryError(
                f"invalid local directory mapping: {name!r} -> {directory!r}"
            )
        parsed[name] = directory
    return parsed


def load_host_config(path: Path) -> HostConfig:
    raw = _read_host_config(path)
    directories = _parse_directories(raw)
    hosts = raw.get("hosts")
    canonical = raw.get("canonical_hosts")
    excluded = raw.get("excluded_repos")
    if (
        not isinstance(hosts, dict)
        or not isinstance(canonical, dict)
        or not isinstance(excluded, list)
    ):
        raise ProjectDeliveryError(
            "project host config requires object hosts/canonical_hosts "
            "and list excluded_repos"
        )

    parsed_hosts: list[tuple[str, str, Path]] = []
    for host, settings in hosts.items():
        if not _valid_host(host) or host == LOCAL_HOST:
            raise ProjectDeliveryError(f"invalid or reserved remote host key: {host!r}")
        if not isinstance(settings, dict):
            raise ProjectDeliveryError(f"settings for host {host!r} must be an object")
        ssh_target = settings.get("ssh_target")
        if not isinstance(ssh_target, str) or not _SAFE_SSH_TARGET.fullmatch(
            ssh_target
        ):
            raise ProjectDeliveryError(f"invalid SSH target for host {host!r}")
        root = Path(_validate_remote_root(settings.get("root")))
        parsed_hosts.append((host, ssh_target, root))

    parsed_canonical: dict[str, str] = {}
    allowed_hosts = {LOCAL_HOST, *(host for host, _, _ in parsed_hosts)}
    for name, host in canonical.items():
        if not _valid_name(name) or not _valid_host(host) or host not in allowed_hosts:
            raise ProjectDeliveryError(
                f"invalid canonical host mapping: {name!r} -> {host!r}"
            )
        parsed_canonical[name] = host

    parsed_excluded: set[str] = set()
    for name in excluded:
        if not _valid_name(name):
            raise ProjectDeliveryError(f"invalid excluded repository name: {name!r}")
        parsed_excluded.add(name)

    return HostConfig(parsed_hosts, parsed_canonical, parsed_excluded, directories)


def _git_repositories(root: Path, excluded: set[str]) -> list[str]:
    resolved_root = root.expanduser().resolve(strict=True)
    if root.expanduser().is_symlink() or not resolved_root.is_dir():
        raise ProjectDeliveryError(f"project root is not a real directory: {root}")
    repos: list[str] = []
    for candidate in resolved_root.iterdir():
        name = candidate.name
        if name in excluded or not _valid_name(name):
            continue
        try:
            if candidate.is_symlink() or not candidate.is_dir():
                continue
            resolved_repo = candidate.resolve(strict=True)
            if resolved_repo.parent != resolved_root:
                continue
            git = candidate / ".git"
            if git.is_symlink() or not (git.is_dir() or git.is_file()):
                continue
        except OSError:
            continue
        repos.append(name)
    return sorted(repos)


_REMOTE_DISCOVERY_PROGRAM = r"""import base64, json, re
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

def fail(message):
    print(json.dumps({"ok": False, "error": str(message)}, separators=(",", ":")))

def main(payload):
    try:
        if not isinstance(payload, dict) or set(payload) != {"root"}:
            raise ValueError("invalid discovery payload")
        root_text = payload.get("root")
        if (
            not isinstance(root_text, str)
            or not root_text.startswith("/")
            or (root_text != "/" and root_text.startswith("//"))
            or str(Path(root_text)) != root_text
            or ".." in Path(root_text).parts
        ):
            raise ValueError("invalid fixed project root")
        root = Path(root_text).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("fixed project root is unavailable or unsafe")
        repos = []
        for repo in root.iterdir():
            name = repo.name
            if not SAFE_NAME.fullmatch(name) or name in (".", ".."):
                continue
            try:
                git = repo / ".git"
                if repo.is_symlink() or repo.resolve(strict=True).parent != root or not repo.is_dir():
                    continue
                if git.is_symlink() or not (git.is_dir() or git.is_file()):
                    continue
            except OSError:
                continue
            repos.append(name)
        print(json.dumps({"ok": True, "repos": sorted(repos)}, separators=(",", ":")))
    except Exception as exc:
        fail(exc)
"""


# The remote helper is ``project_list_text``'s source followed by the IO below, so both hosts
# edit lists with one implementation.
_LIST_TEXT_SOURCE = Path(list_text.__file__).read_text(encoding="utf-8")
_LIST_COMMIT_SOURCE = "\n" + Path(list_commit.__file__).read_text(encoding="utf-8") + "\n"
_DELIVERY_LOCK_SOURCE = "\n" + Path(delivery_lock.__file__).read_text(encoding="utf-8") + "\n"

_REMOTE_WRITE_PROGRAM = _LIST_TEXT_SOURCE + _LIST_COMMIT_SOURCE + _DELIVERY_LOCK_SOURCE + r"""
import base64, errno, fcntl, json, os, re, secrets, stat, sys
from pathlib import Path

LIST = "WIRELINE.md"
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
PAYLOADS = (
    {"root", "repo", "entry", "marker", "importance"},
    {"root", "repo", "entry", "marker", "require_existing", "importance"},
    {"root", "repo", "marker", "withdraw"},
    {"root", "repo", "read"},
    {"root", "repo", "review"},
    {"root", "repo", "mark_done"},
    {"root", "repo", "todo"},
)
# Operations that never create docs/ (a missing directory reads as a missing list).
LIST_OPERATIONS = ("withdraw", "read", "review", "mark_done")

def open_dir(name, dir_fd=None):
    return os.open(name, DIR_FLAGS, dir_fd=dir_fd)

def open_git(repo_fd):
    git_fd = os.open(".git", FILE_FLAGS, dir_fd=repo_fd)
    try:
        git_st = os.fstat(git_fd)
        if not (stat.S_ISDIR(git_st.st_mode) or stat.S_ISREG(git_st.st_mode)):
            raise ValueError("repository has no safe Git metadata")
    finally:
        os.close(git_fd)

def open_docs(repo_fd):
    try:
        return open_dir("docs", repo_fd)
    except FileNotFoundError:
        try:
            os.mkdir("docs", mode=0o755, dir_fd=repo_fd)
        except FileExistsError:
            pass
        return open_dir("docs", repo_fd)

def file_version(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

def read_todo(docs_fd):
    try:
        todo_fd = os.open(LIST, FILE_FLAGS, dir_fd=docs_fd)
    except FileNotFoundError:
        return None, 0o644, None
    with os.fdopen(todo_fd, "r", encoding="utf-8", newline="") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(LIST + " must be a regular non-symlink file")
        existing = handle.read()
        after = os.fstat(handle.fileno())
    if file_version(before) != file_version(after):
        raise ValueError(LIST + " changed while it was read")
    return existing, stat.S_IMODE(after.st_mode), file_version(after)

def require_unchanged_todo(docs_fd, original):
    try:
        current = os.stat(LIST, dir_fd=docs_fd, follow_symlinks=False)
    except FileNotFoundError:
        if original is not None:
            raise ValueError(LIST + " changed before replacement")
        return
    if original is None or not stat.S_ISREG(current.st_mode) or file_version(current) != original:
        raise ValueError(LIST + " changed before replacement")

def create_temp(docs_fd):
    for unused in range(128):
        name = "." + LIST + "." + secrets.token_hex(16) + ".wireline-tmp"
        try:
            fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=docs_fd,
            )
            return fd, name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, "could not allocate " + LIST + " temp file")

def replace_todo(docs_fd, updated, mode, original):
    fd, tmp_name = create_temp(docs_fd)
    try:
        os.fchmod(fd, mode)
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
        fd = None
        with handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        require_unchanged_todo(docs_fd, original)
        os.replace(tmp_name, LIST, src_dir_fd=docs_fd, dst_dir_fd=docs_fd)
        os.fsync(docs_fd)
    except BaseException:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=docs_fd)
        except FileNotFoundError:
            pass
        raise

def payload_kind(payload):
    if "todo" in payload:
        return "todo"
    for kind in LIST_OPERATIONS:
        if kind in payload:
            return kind
    return "refresh" if "require_existing" in payload else "append"

def validate(payload, kind):
    root_text = payload["root"]
    name = payload["repo"]
    if (
        not isinstance(root_text, str)
        or not root_text.startswith("/")
        or (root_text != "/" and root_text.startswith("//"))
        or str(Path(root_text)) != root_text
        or ".." in Path(root_text).parts
    ):
        raise ValueError("invalid fixed project root")
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError("invalid repository name")
    if kind in ("withdraw", "read") and payload[kind] is not True:
        raise ValueError("invalid " + kind + " payload")
    if kind in ("append", "refresh"):
        entry = payload["entry"]
        marker = payload["marker"]
        if (
            not isinstance(entry, str)
            or not isinstance(marker, str)
            or not marker_is_line(entry, marker)
            or "\x00" in entry
            or len(entry.encode("utf-8")) > MAX_ENTRY_BYTES
            or entry_shape_error(entry) is not None
        ):
            raise ValueError("invalid list entry or marker")
    if kind in ("append", "refresh", "withdraw"):
        marker = payload["marker"]
        if (
            not isinstance(marker, str)
            or not marker
            or len(marker) > 512
            or "\n" in marker
            or "\r" in marker
            or "\x00" in marker
        ):
            raise ValueError("invalid marker")
    if kind in ("append", "refresh") and payload["importance"] not in LEVELS:
        raise ValueError("invalid importance")
    if kind == "refresh" and not isinstance(payload["require_existing"], bool):
        raise ValueError("invalid candidate refresh")
    if kind == "review":
        review = payload["review"]
        if (
            not isinstance(review, dict)
            or set(review) != {"levels", "done", "expected_version", "today"}
            or not isinstance(review["expected_version"], str)
        ):
            raise ValueError("invalid list review payload")
    if kind == "mark_done":
        mark = payload["mark_done"]
        if not isinstance(mark, dict) or set(mark) != {"result_id", "note", "today"}:
            raise ValueError("invalid mark-done payload")
    if kind == "todo":
        todo = payload["todo"]
        if (
            not isinstance(todo, dict) or set(todo) != {"result_id", "entry", "lines"}
            or not isinstance(todo["lines"], list)
        ):
            raise ValueError("invalid to-do payload")

def operate(kind, payload, existing):
    # (updated text, response) for one validated payload against the current list text.
    if kind == "read":
        return existing, {"ok": True, "text": existing, "version": list_version(existing)}
    if kind == "withdraw":
        updated, outcome = withdraw_candidate_text(existing, payload["marker"])
        return updated, {"ok": True, "wrote": False, "outcome": outcome}
    if kind == "review":
        review = payload["review"]
        current = list_version(existing)
        response = {"ok": True, "wrote": False, "stale": True, "version": current, "result": None}
        if current != review["expected_version"]:
            return existing, response
        updated, result = review_list_text(
            existing, review["levels"], review["done"], review["today"]
        )
        response.update(stale=False, result=result)
        return updated, response
    if kind == "mark_done":
        mark = payload["mark_done"]
        updated, found = mark_done_text(existing, mark["result_id"], mark["note"], mark["today"])
        return updated, {"ok": True, "wrote": False, "found": found}
    if kind == "todo":
        todo = payload["todo"]
        updated, added = todo_upsert_text(existing, todo["result_id"], todo["entry"], todo["lines"])
        return updated, {"ok": True, "wrote": False, "added": added}
    entry = payload["entry"]
    marker = payload["marker"]
    if kind == "refresh":
        updated = refresh_candidate_text(
            existing, entry, marker, payload["require_existing"], payload["importance"],
        )
        return updated, {"ok": True, "wrote": False}
    if existing is not None and marker_is_line(existing, marker):
        return existing, {"ok": True, "wrote": False}
    return inserted(existing, entry, payload["importance"]), {"ok": True, "wrote": False}

def main(payload):
    global LIST
    try:
        if not isinstance(payload, dict) or set(payload) not in PAYLOADS:
            raise ValueError("invalid write payload")
        kind = payload_kind(payload)
        validate(payload, kind)
        if kind == "todo":  # the repo's own TODO.md (append-only to-do entries), not the list
            LIST = "TODO.md"
        name = payload["repo"]
        canonical_root = Path(payload["root"]).resolve(strict=True)
        root_fd = open_dir(str(canonical_root))
        try:
            root_st = os.fstat(root_fd)
            if not stat.S_ISDIR(root_st.st_mode):
                raise ValueError("project root must be a directory")
            canonical_todo = str(canonical_root / name / "docs" / LIST)
            lock_fd = open_lock(canonical_todo)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                repo_fd = open_dir(name, root_fd)
                try:
                    open_git(repo_fd)
                    docs_fd = None
                    if kind in LIST_OPERATIONS:
                        try:
                            docs_fd = open_dir("docs", repo_fd)
                        except FileNotFoundError:
                            pass
                    else:
                        docs_fd = open_docs(repo_fd)
                    try:
                        existing, mode, original = (
                            (None, 0o644, None) if docs_fd is None else read_todo(docs_fd)
                        )
                        updated, response = operate(kind, payload, existing)
                        if updated is None or updated == existing:
                            if docs_fd is not None:
                                require_unchanged_todo(docs_fd, original)
                            print(json.dumps(response, separators=(",", ":")))
                            return
                        replace_todo(docs_fd, updated, mode, original)
                        outcome = commit_list_file(str(canonical_root / name), LIST)
                        if commit_problem(outcome):
                            sys.stderr.write("docs/" + LIST + " not committed: " + outcome + "\n")
                        if kind == "review":
                            response["version"] = list_version(updated)
                        response["wrote"] = True
                        print(json.dumps(response, separators=(",", ":")))
                    finally:
                        if docs_fd is not None:
                            os.close(docs_fd)
                finally:
                    os.close(repo_fd)
            finally:
                os.close(lock_fd)
        finally:
            os.close(root_fd)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, separators=(",", ":")))
"""


def _remote_stdin(program: str, payload: Mapping[str, object]) -> str:
    data = base64.b64encode(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    return (
        program
        + '\nmain(json.loads(base64.b64decode("'
        + data
        + '").decode("utf-8")))\n'
    )


def _bounded_subprocess_run(
    args: list[str],
    *,
    input: str,
    text: bool,
    capture_output: bool,
    timeout: int,
    check: bool,
    max_output: int = _MAX_REMOTE_OUTPUT,
) -> subprocess.CompletedProcess[str]:
    del text, capture_output
    encoded = input.encode("utf-8")
    process = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=True,
    )

    def kill_group() -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass

    def bounded_wait() -> None:
        try:
            process.wait(timeout=_TERMINATION_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass

    if process.stdin is None or process.stdout is None or process.stderr is None:
        kill_group()
        bounded_wait()
        raise OSError("could not open SSH subprocess pipes")

    process_stdin = cast(BinaryIO, process.stdin)
    process_stdout = cast(BinaryIO, process.stdout)
    process_stderr = cast(BinaryIO, process.stderr)
    pipes = (process_stdin, process_stdout, process_stderr)
    stdout = bytearray()
    stderr = bytearray()
    output_exceeded = threading.Event()

    def close_pipes() -> None:
        for pipe in pipes:
            try:
                pipe.close()
            except OSError:
                pass

    def read_bounded(stream: BinaryIO, sink: bytearray) -> None:
        try:
            while True:
                remaining = max_output + 1 - len(sink)
                if remaining <= 0:
                    output_exceeded.set()
                    kill_group()
                    return
                chunk = stream.read(min(8192, remaining))
                if not chunk:
                    return
                sink.extend(chunk)
                if len(sink) > max_output:
                    output_exceeded.set()
                    kill_group()
                    return
        except (OSError, ValueError):
            return
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def write_input() -> None:
        try:
            process_stdin.write(encoded)
            process_stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                process_stdin.close()
            except OSError:
                pass

    threads = (
        threading.Thread(
            target=read_bounded, args=(process_stdout, stdout), daemon=True
        ),
        threading.Thread(
            target=read_bounded, args=(process_stderr, stderr), daemon=True
        ),
        threading.Thread(target=write_input, daemon=True),
    )
    for thread in threads:
        thread.start()

    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_group()
        bounded_wait()

    def join_until(deadline: float) -> bool:
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return any(thread.is_alive() for thread in threads)

    if timed_out or output_exceeded.is_set():
        kill_group()
        bounded_wait()
    drain_failed = join_until(time.monotonic() + _PIPE_DRAIN_TIMEOUT_SECONDS)
    if drain_failed:
        kill_group()
        close_pipes()
        bounded_wait()
        join_until(time.monotonic() + _TERMINATION_TIMEOUT_SECONDS)
    else:
        close_pipes()

    if process.poll() is None:
        kill_group()
        close_pipes()
        bounded_wait()
    if timed_out:
        raise subprocess.TimeoutExpired(args, timeout)
    if output_exceeded.is_set():
        raise ProjectDeliveryError("remote response exceeded the output limit")
    if drain_failed:
        raise ProjectDeliveryError("remote subprocess pipes did not close")
    if process.returncode is None:
        raise ProjectDeliveryError("remote subprocess did not terminate")
    result = subprocess.CompletedProcess(
        args,
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )
    if check and result.returncode:
        raise subprocess.CalledProcessError(
            result.returncode, args, output=result.stdout, stderr=result.stderr
        )
    return result


def ssh_argv(ssh_target: str, *command: str) -> list[str]:
    """Batch-mode, forwarding-free ``ssh`` running ``command`` on the target (ssh joins the words
    with spaces for the remote shell: quote them first)."""
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ConnectionAttempts=1",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "LogLevel=ERROR",
        "--",
        ssh_target,
        *command,
    ]


def _ssh_argv(ssh_target: str) -> list[str]:
    return ssh_argv(ssh_target, "python3", "-")


def _remote_call(
    ssh_target: str,
    program: str,
    payload: dict[str, object],
    *,
    run: Run,
    argv: Optional[list[str]] = None,
    timeout: int = _SSH_TIMEOUT_SECONDS,
    max_output: int = _MAX_REMOTE_OUTPUT,
) -> dict[str, object]:
    # Only list reads raise the cap; other runners keep the subprocess.run-style call.
    larger = {"max_output": max_output} if max_output != _MAX_REMOTE_OUTPUT else {}
    try:
        completed = run(
            argv or _ssh_argv(ssh_target),
            input=_remote_stdin(program, payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            **larger,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProjectDeliveryError(
            f"SSH operation timed out after {timeout}s"
        ) from exc
    except ProjectDeliveryError:
        raise
    except OSError as exc:
        raise ProjectDeliveryError(f"could not start SSH: {exc}") from exc
    returncode = getattr(completed, "returncode", None)
    stdout = getattr(completed, "stdout", None)
    stderr = getattr(completed, "stderr", None)
    if (
        not isinstance(returncode, int)
        or not isinstance(stdout, str)
        or not isinstance(stderr, str)
    ):
        raise ProjectDeliveryError("SSH runner returned an invalid result")
    if (
        len(stdout.encode("utf-8")) > max_output
        or len(stderr.encode("utf-8")) > max_output
    ):
        raise ProjectDeliveryError("remote response exceeded the output limit")
    if returncode != 0:
        detail = " ".join(stderr.split())[:500] or f"exit {returncode}"
        raise ProjectDeliveryError(f"SSH failed: {detail}")
    if stderr.strip():  # e.g. the helper's "not committed" note after a successful write
        logger.warning("remote helper on %s: %s", ssh_target, " ".join(stderr.split())[:500])
    try:
        response = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ProjectDeliveryError("remote helper returned malformed JSON") from exc
    if not isinstance(response, dict) or type(response.get("ok")) is not bool:
        raise ProjectDeliveryError("remote helper returned an invalid response")
    if response["ok"] is False:
        error = response.get("error")
        if (
            set(response) != {"ok", "error"}
            or not isinstance(error, str)
            or not error.strip()
        ):
            raise ProjectDeliveryError(
                "remote helper returned an invalid error response"
            )
        raise ProjectDeliveryError(
            f"remote helper refused the operation: {error.strip()[:500]}"
        )
    return response


def run_host_program(
    ssh_target: str,
    program: str,
    payload: dict[str, object],
    *,
    run: Run = _bounded_subprocess_run,
    timeout: int = _SSH_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Run one read-only helper program on a project host with the discovery transport.

    An empty ``ssh_target`` means this host (``python3 -``); otherwise one SSH call. Same bounded
    output and ``{"ok": ...}`` JSON contract as discovery and list writes; ``timeout`` defaults to
    the discovery bound.
    """
    if ssh_target and not _SAFE_SSH_TARGET.fullmatch(ssh_target):
        raise ProjectDeliveryError("invalid SSH target")
    return _remote_call(
        ssh_target, program, payload, run=run,
        argv=None if ssh_target else ["python3", "-"], timeout=timeout,
    )


def select_host(hosts: set[str], canonical_host: Optional[str]) -> Optional[str]:
    """The one host a logical project resolves to: its canonical host when configured (absent
    there means unresolved), else this host, else the first remote host by name."""
    if canonical_host is not None:
        return canonical_host if canonical_host in hosts else None
    if LOCAL_HOST in hosts:
        return LOCAL_HOST
    return min(hosts) if hosts else None


def local_project_name(directory: str, directories: Mapping[str, str]) -> Optional[str]:
    """The logical project a local checkout ``directory`` holds per the config's ``directories``
    map; None for an unmapped directory carrying a renamed project's name (not that project)."""
    for name, mapped in directories.items():
        if mapped == directory:
            return name
    return None if directory in directories else directory


def discover_project_targets(
    local_root: Path,
    config_path: Path = DEFAULT_PROJECT_HOSTS,
    run: Run = _bounded_subprocess_run,
) -> ProjectDiscovery:
    """Discover safe direct-child Git repos, degrading remote failures per host. A local
    checkout renamed by the config's ``directories`` map is reported as its logical project;
    an unmapped local directory carrying a renamed project's name is not that project."""
    try:
        config = load_host_config(Path(config_path))
    except ProjectDeliveryError as exc:
        return ProjectDiscovery((), {"config": str(exc)})

    found: dict[str, dict[str, ProjectTarget]] = {}
    errors: dict[str, str] = {}
    local_root = Path(local_root).expanduser()
    try:
        resolved_local_root = local_root.resolve(strict=True)
        for directory in _git_repositories(local_root, config.excluded):
            name = local_project_name(directory, config.directories)
            if name is None:
                continue
            found.setdefault(name, {})[LOCAL_HOST] = ProjectTarget(
                f"{LOCAL_HOST}:{name}", name, LOCAL_HOST, resolved_local_root,
                directory=directory,
            )
    except (OSError, ProjectDeliveryError) as exc:
        errors[LOCAL_HOST] = str(exc)

    for host, ssh_target, root in config.remote_hosts:
        try:
            response = _remote_call(
                ssh_target,
                _REMOTE_DISCOVERY_PROGRAM,
                {"root": str(root)},
                run=run,
            )
            repos = response.get("repos")
            if (
                set(response) != {"ok", "repos"}
                or not isinstance(repos, list)
                or any(not _valid_name(name) for name in repos)
            ):
                raise ProjectDeliveryError(
                    "remote discovery returned an invalid repository list"
                )
            for name in sorted(set(repos)):
                if name in config.excluded:
                    continue
                found.setdefault(name, {})[host] = ProjectTarget(
                    f"{host}:{name}", name, host, root, ssh_target
                )
        except ProjectDeliveryError as exc:
            errors[host] = str(exc)

    selected: list[ProjectTarget] = []
    for name, by_host in found.items():
        host = select_host(set(by_host), config.canonical.get(name))
        if host is not None:
            selected.append(by_host[host])
    return ProjectDiscovery(
        tuple(sorted(selected, key=lambda target: target.name)), errors
    )


def target_by_key(
    targets: list[ProjectTarget] | tuple[ProjectTarget, ...], key: str
) -> Optional[ProjectTarget]:
    """Return an exact host-qualified target; malformed or ambiguous keys are refused."""
    if not isinstance(key, str) or key.count(":") != 1:
        return None
    host, name = key.split(":", 1)
    if not _valid_host(host) or not _valid_name(name):
        return None
    matches = [
        target
        for target in targets
        if target.key == key and target.host == host and target.name == name
    ]
    return matches[0] if len(matches) == 1 else None


def target_for_project(
    targets: list[ProjectTarget] | tuple[ProjectTarget, ...], name: str
) -> Optional[ProjectTarget]:
    """Resolve a bare logical project name after canonical-host deduplication."""
    if not _valid_name(name):
        return None
    matches = [target for target in targets if target.name == name]
    return matches[0] if len(matches) == 1 else None


def local_target(
    name: str, local_root: Path, config_path: Path = DEFAULT_PROJECT_HOSTS
) -> ProjectTarget:
    """This host's checkout of project ``name`` under ``local_root``, honouring the config's
    ``directories`` map (read alone, so other hosts' settings never matter here); raises
    ``ProjectDeliveryError`` on an unreadable config or invalid map."""
    directory = _parse_directories(_read_host_config(Path(config_path))).get(name, name)
    return ProjectTarget(
        f"{LOCAL_HOST}:{name}", name, LOCAL_HOST, Path(local_root).expanduser(),
        directory=directory,
    )


@contextmanager
def _path_lock(path: Path) -> Generator[None, None, None]:
    """Hold ``path``'s per-user delivery lock (``delivery_lock``, shared with remote hosts)."""
    try:
        fd = delivery_lock.open_lock(str(path))
    except (OSError, ValueError) as exc:
        raise ProjectDeliveryError(f"cannot take the delivery lock: {exc}") from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_local_root(target: ProjectTarget) -> tuple[int, Path]:
    if target.host != LOCAL_HOST or target.ssh_target:
        raise ProjectDeliveryError(
            f"local delivery requires a {LOCAL_HOST} target without an SSH target"
        )
    if (
        target.key != f"{target.host}:{target.name}"
        or not _valid_name(target.name)
        or not _valid_name(target.directory)
    ):
        raise ProjectDeliveryError("invalid project target key")
    root_fd: Optional[int] = None
    try:
        root_source = Path(target.root).expanduser()
        root_fd = os.open(root_source, _DIRECTORY_OPEN_FLAGS)
        root_st = os.fstat(root_fd)
        if not stat.S_ISDIR(root_st.st_mode):
            raise ProjectDeliveryError("local project root is not a directory")
        canonical_root = Path(os.readlink(f"/proc/self/fd/{root_fd}"))
        return root_fd, canonical_root
    except ProjectDeliveryError:
        if root_fd is not None:
            os.close(root_fd)
        raise
    except OSError as exc:
        if root_fd is not None:
            os.close(root_fd)
        raise ProjectDeliveryError(f"invalid local project target: {exc}") from exc


def _open_local_git(repo_fd: int) -> None:
    git_fd = os.open(".git", _FILE_OPEN_FLAGS, dir_fd=repo_fd)
    try:
        git_st = os.fstat(git_fd)
        if not (stat.S_ISDIR(git_st.st_mode) or stat.S_ISREG(git_st.st_mode)):
            raise ProjectDeliveryError("project repository has no safe Git metadata")
    finally:
        os.close(git_fd)


def _open_local_docs(repo_fd: int) -> int:
    try:
        return os.open("docs", _DIRECTORY_OPEN_FLAGS, dir_fd=repo_fd)
    except FileNotFoundError:
        try:
            os.mkdir("docs", mode=0o755, dir_fd=repo_fd)
        except FileExistsError:
            pass
        return os.open("docs", _DIRECTORY_OPEN_FLAGS, dir_fd=repo_fd)


def _file_version(file_stat: os.stat_result) -> tuple[int, int, int, int]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
    )


def _read_local_todo(
    docs_fd: int, name: str = _LIST,
) -> tuple[Optional[str], int, Optional[tuple[int, int, int, int]]]:
    try:
        todo_fd = os.open(name, _FILE_OPEN_FLAGS, dir_fd=docs_fd)
    except FileNotFoundError:
        return None, 0o644, None
    with os.fdopen(todo_fd, "r", encoding="utf-8", newline="") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ProjectDeliveryError(f"project {name} must be a regular file")
        existing = handle.read()
        after = os.fstat(handle.fileno())
    if _file_version(before) != _file_version(after):
        raise ProjectDeliveryError(f"project {name} changed while it was read")
    return existing, stat.S_IMODE(after.st_mode), _file_version(after)


def _require_unchanged_local_todo(
    docs_fd: int, original: Optional[tuple[int, int, int, int]], name: str = _LIST,
) -> None:
    try:
        current = os.stat(name, dir_fd=docs_fd, follow_symlinks=False)
    except FileNotFoundError:
        if original is not None:
            raise ProjectDeliveryError(f"project {name} changed before replacement")
        return
    if (
        original is None
        or not stat.S_ISREG(current.st_mode)
        or _file_version(current) != original
    ):
        raise ProjectDeliveryError(f"project {name} changed before replacement")


def _create_local_temp(docs_fd: int, name: str = _LIST) -> tuple[int, str]:
    for _unused in range(128):
        temp = f".{name}.{secrets.token_hex(16)}.wireline-tmp"
        try:
            fd = os.open(
                temp,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=docs_fd,
            )
            return fd, temp
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"could not allocate {name} temp file")


def _commit_local(repo: Path, name: str) -> None:
    """Commit Wireline's edit to ``docs/<name>`` (``list_commit``); a failure is only logged."""
    outcome = list_commit.commit_list_file(repo, name)
    if list_commit.commit_problem(outcome):
        logger.warning("%s/docs/%s not committed: %s", repo, name, outcome)


def _replace_local_todo(
    docs_fd: int,
    updated: str,
    mode: int,
    original: Optional[tuple[int, int, int, int]],
    name: str = _LIST,
) -> None:
    """Write ``updated`` to a private temp file and rename it over an unchanged list."""
    fd, tmp_name = _create_local_temp(docs_fd, name)
    try:
        os.fchmod(fd, mode)
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
        fd = -1
        with handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        _require_unchanged_local_todo(docs_fd, original, name)
        os.replace(tmp_name, name, src_dir_fd=docs_fd, dst_dir_fd=docs_fd)
        os.fsync(docs_fd)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name, dir_fd=docs_fd)
        except FileNotFoundError:
            pass
        raise


def _append_local(
    target: ProjectTarget,
    entry: str,
    marker: str,
    *,
    require_existing: bool = False,
    refresh: bool = False,
    importance: str = "medium",
) -> ProjectWriteResult:
    root_fd, canonical_root = _open_local_root(target)
    todo = canonical_root / target.directory / "docs" / _LIST
    try:
        with _path_lock(todo):
            try:
                repo_fd = os.open(target.directory, _DIRECTORY_OPEN_FLAGS, dir_fd=root_fd)
                try:
                    _open_local_git(repo_fd)
                    docs_fd = _open_local_docs(repo_fd)
                    try:
                        existing, mode, original = _read_local_todo(docs_fd)
                        receipt = f"file:{target.host}:{todo}#{marker}"
                        if refresh:
                            updated = list_text.refresh_candidate_text(
                                existing, entry, marker, require_existing, importance,
                            )
                            if updated == existing:
                                _require_unchanged_local_todo(docs_fd, original)
                                return ProjectWriteResult(receipt, False)
                        else:
                            if existing is not None and list_text.marker_is_line(existing, marker):
                                _require_unchanged_local_todo(docs_fd, original)
                                return ProjectWriteResult(receipt, False)
                            updated = list_text.inserted(existing, entry, importance)
                        _replace_local_todo(docs_fd, updated, mode, original)
                        _commit_local(canonical_root / target.directory, _LIST)
                        return ProjectWriteResult(receipt, True)
                    finally:
                        os.close(docs_fd)
                finally:
                    os.close(repo_fd)
            except ProjectDeliveryError:
                raise
            except (OSError, UnicodeError) as exc:
                raise ProjectDeliveryError(
                    f"could not update local project {_LIST}: {exc}"
                ) from exc
    finally:
        os.close(root_fd)


def _withdraw_local(target: ProjectTarget, marker: str) -> ProjectWithdrawResult:
    root_fd, canonical_root = _open_local_root(target)
    todo = canonical_root / target.directory / "docs" / _LIST
    receipt = f"file:{target.host}:{todo}#{marker}"
    try:
        with _path_lock(todo):
            try:
                repo_fd = os.open(target.directory, _DIRECTORY_OPEN_FLAGS, dir_fd=root_fd)
                try:
                    _open_local_git(repo_fd)
                    try:
                        docs_fd = os.open("docs", _DIRECTORY_OPEN_FLAGS, dir_fd=repo_fd)
                    except FileNotFoundError:
                        return ProjectWithdrawResult(receipt, "absent")
                    try:
                        existing, mode, original = _read_local_todo(docs_fd)
                        updated, outcome = list_text.withdraw_candidate_text(existing, marker)
                        if updated == existing:
                            _require_unchanged_local_todo(docs_fd, original)
                        else:
                            _replace_local_todo(docs_fd, cast(str, updated), mode, original)
                            _commit_local(canonical_root / target.directory, _LIST)
                        return ProjectWithdrawResult(receipt, outcome)
                    finally:
                        os.close(docs_fd)
                finally:
                    os.close(repo_fd)
            except ProjectDeliveryError:
                raise
            except (OSError, UnicodeError) as exc:
                raise ProjectDeliveryError(
                    f"could not withdraw from local project {_LIST}: {exc}"
                ) from exc
    finally:
        os.close(root_fd)


def read_local_project_todo(target: ProjectTarget) -> Optional[str]:
    """A local target's ``docs/WIRELINE.md`` text (None when absent), read without writing anything."""
    root_fd, _canonical_root = _open_local_root(target)
    try:
        repo_fd = os.open(target.directory, _DIRECTORY_OPEN_FLAGS, dir_fd=root_fd)
        try:
            try:
                docs_fd = os.open("docs", _DIRECTORY_OPEN_FLAGS, dir_fd=repo_fd)
            except FileNotFoundError:
                return None
            try:
                return _read_local_todo(docs_fd)[0]
            finally:
                os.close(docs_fd)
        finally:
            os.close(repo_fd)
    except (OSError, UnicodeError) as exc:
        raise ProjectDeliveryError(f"could not read local project {_LIST}: {exc}") from exc
    finally:
        os.close(root_fd)


def candidate_entry_state(text: Optional[str], marker: str) -> Optional[dict[str, object]]:
    """``{"ticked", "reviews"}`` for the checklist entry that owns ``marker``; None when absent.

    ``reviews`` are the repo review's ``Review YYYY-MM-DD: ...`` lines within or directly after it.
    """
    lines = (text or "").splitlines()
    index = next((i for i, line in enumerate(lines) if line.strip() == marker), None)
    if index is None:
        return None
    start = index
    while start > 0 and not re.match(r"^- \[[ xX]\] ", lines[start]):
        start -= 1
        if list_text.SECTION_END.match(lines[start]):
            return None
    if not re.match(r"^- \[[ xX]\] ", lines[start]):
        return None
    end = index + 1
    while end < len(lines) and lines[end].strip() and not lines[end].startswith("- ") \
            and not list_text.SECTION_END.match(lines[end]) \
            and not list_text.SUBHEADING.match(lines[end]):
        end += 1
    reviews = [line.strip() for line in lines[start + 1:end]
               if list_text.REVIEW_STATE.match(line) and not list_text.LAST_REVIEWED.match(line)]
    return {"ticked": lines[start].startswith(("- [x]", "- [X]")), "reviews": reviews}


def append_project_todo(
    target: ProjectTarget,
    entry: str,
    marker: str,
    run: Run = _bounded_subprocess_run,
    *,
    require_existing: bool = False,
    refresh: bool = False,
    importance: str = "medium",
) -> ProjectWriteResult:
    """Append once, or (``refresh``) rewrite the marked entry in place.

    New entries go to the end of the ``### <importance>`` subsection of ``## Inbox`` (created in
    High, Medium, Low order when missing). ``refresh`` keeps the checkbox, older ``Note:``/
    ``Requested:`` lines, ``Agent last seen``/``Operator note`` lines and adjacent reviews;
    ``require_existing`` makes a missing entry a conflict. Entries already in ``## Done`` are
    never rewritten.
    """
    if not isinstance(entry, str) or not entry.strip() or "\x00" in entry:
        raise ProjectDeliveryError(
            "list entry must be non-empty text without NUL bytes"
        )
    if len(entry.encode("utf-8")) > list_text.MAX_ENTRY_BYTES:
        raise ProjectDeliveryError("list entry exceeds the size limit")
    shape_error = list_text.entry_shape_error(entry)
    if shape_error:
        raise ProjectDeliveryError(shape_error)
    if (
        not isinstance(marker, str)
        or not marker
        or len(marker) > 512
        or any(char in marker for char in ("\n", "\r", "\x00"))
        or not list_text.marker_is_line(entry, marker)
    ):
        raise ProjectDeliveryError(
            "marker must appear as its own trimmed line in the list entry"
        )
    if importance not in list_text.LEVELS:
        raise ProjectDeliveryError(f"invalid importance: {importance!r}")
    if target.host == LOCAL_HOST:
        return _append_local(
            target, entry, marker,
            require_existing=require_existing, refresh=refresh, importance=importance,
        )
    if (
        not _valid_host(target.host)
        or target.key != f"{target.host}:{target.name}"
        or not isinstance(target.ssh_target, str)
        or not _SAFE_SSH_TARGET.fullmatch(target.ssh_target)
    ):
        raise ProjectDeliveryError("invalid remote project target")
    root = _validate_remote_root(str(target.root))
    payload: dict[str, object] = {
        "root": root, "repo": target.directory, "entry": entry, "marker": marker,
        "importance": importance,
    }
    if refresh:
        payload["require_existing"] = require_existing
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        payload,
        run=run,
    )
    if set(response) != {"ok", "wrote"} or not isinstance(response.get("wrote"), bool):
        raise ProjectDeliveryError("remote helper returned an invalid write response")
    todo = PurePosixPath(root) / target.directory / "docs" / _LIST
    receipt = f"ssh:{target.host}:{todo}#{marker}"
    return ProjectWriteResult(receipt, bool(response["wrote"]))


def withdraw_project_todo_entry(
    target: ProjectTarget, marker: str, run: Run = _bounded_subprocess_run
) -> ProjectWithdrawResult:
    """Remove the open checklist entry ``marker`` owns, with its review lines.

    Same lock, unchanged-file check and temp+rename as delivery; only the entry's own lines and
    one adjacent blank line change. A ticked entry, or any entry in ``## Done``, is kept
    (``"ticked"``) and a missing marker, list or ``docs`` directory is ``"absent"`` (already
    withdrawn); neither writes. Remote targets
    use the delivery helper program over the same SSH transport.
    """
    if (
        not isinstance(marker, str)
        or not marker
        or marker != marker.strip()
        or len(marker) > 512
        or any(char in marker for char in ("\n", "\r", "\x00"))
    ):
        raise ProjectDeliveryError("invalid list marker")
    if target.host == LOCAL_HOST:
        return _withdraw_local(target, marker)
    if (
        not _valid_host(target.host)
        or not _valid_name(target.name)
        or target.key != f"{target.host}:{target.name}"
        or not isinstance(target.ssh_target, str)
        or not _SAFE_SSH_TARGET.fullmatch(target.ssh_target)
    ):
        raise ProjectDeliveryError("invalid remote project target")
    root = _validate_remote_root(str(target.root))
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        {"root": root, "repo": target.directory, "marker": marker, "withdraw": True},
        run=run,
    )
    outcome = response.get("outcome")
    if (
        set(response) != {"ok", "wrote", "outcome"}
        or outcome not in WITHDRAW_OUTCOMES
        or response.get("wrote") is not (outcome == "withdrawn")
    ):
        raise ProjectDeliveryError("remote helper returned an invalid withdrawal response")
    todo = PurePosixPath(root) / target.directory / "docs" / _LIST
    return ProjectWithdrawResult(f"ssh:{target.host}:{todo}#{marker}", str(outcome))


_T = TypeVar("_T")


def _remote_root(target: ProjectTarget) -> str:
    if (
        not _valid_host(target.host)
        or not _valid_name(target.name)
        or target.key != f"{target.host}:{target.name}"
        or not isinstance(target.ssh_target, str)
        or not _SAFE_SSH_TARGET.fullmatch(target.ssh_target)
    ):
        raise ProjectDeliveryError("invalid remote project target")
    return _validate_remote_root(str(target.root))


def _local_list_operation(
    target: ProjectTarget, operate: Callable[[Optional[str]], tuple[Optional[str], _T]],
    *, name: str = _LIST, create: bool = False,
) -> _T:
    """Run ``operate(text)`` on a local ``docs/<name>`` under the delivery lock; write its text if
    changed.

    A missing ``docs`` directory or file reads as ``None`` and is created only with ``create``.
    """
    root_fd, canonical_root = _open_local_root(target)
    todo = canonical_root / target.directory / "docs" / name
    try:
        with _path_lock(todo):
            try:
                repo_fd = os.open(target.directory, _DIRECTORY_OPEN_FLAGS, dir_fd=root_fd)
                try:
                    _open_local_git(repo_fd)
                    try:
                        docs_fd = (_open_local_docs(repo_fd) if create else
                                   os.open("docs", _DIRECTORY_OPEN_FLAGS, dir_fd=repo_fd))
                    except FileNotFoundError:
                        updated, value = operate(None)
                        if updated is not None:
                            raise ProjectDeliveryError(f"project {name} is missing")
                        return value
                    try:
                        existing, mode, original = _read_local_todo(docs_fd, name)
                        updated, value = operate(existing)
                        if updated is None or updated == existing:
                            _require_unchanged_local_todo(docs_fd, original, name)
                        else:
                            _replace_local_todo(docs_fd, updated, mode, original, name)
                            _commit_local(canonical_root / target.directory, name)
                        return value
                    finally:
                        os.close(docs_fd)
                finally:
                    os.close(repo_fd)
            except ProjectDeliveryError:
                raise
            except (OSError, UnicodeError) as exc:
                raise ProjectDeliveryError(
                    f"could not update local project {name}: {exc}"
                ) from exc
    finally:
        os.close(root_fd)


def _project_list(text: Optional[str], version: str) -> ProjectList:
    return ProjectList(
        version,
        tuple(
            ListEntry(
                key=str(entry["key"]),
                result_id=cast(Optional[str], entry["result_id"]),
                checked=bool(entry["checked"]),
                section=str(entry["section"]),
                title=str(entry["title"]),
                text=str(entry["text"]),
            )
            for entry in list_text.list_entries(text)
        ),
    )


def read_project_list(target: ProjectTarget, run: Run = _bounded_subprocess_run) -> ProjectList:
    """The target's ``docs/WIRELINE.md`` entries (Inbox subsections, loose and Done) and version.

    ``version`` is an opaque content token to pass back to ``apply_project_list_review``; a
    missing list reads as no entries. Nothing is written.
    """
    if target.host == LOCAL_HOST:
        return _local_list_operation(
            target, lambda text: (None, _project_list(text, list_text.list_version(text)))
        )
    root = _remote_root(target)
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        {"root": root, "repo": target.directory, "read": True},
        run=run,
        max_output=_MAX_LIST_READ_OUTPUT,
    )
    text = response.get("text")
    if (
        set(response) != {"ok", "text", "version"}
        or not (text is None or isinstance(text, str))
        or response.get("version") != list_text.list_version(text)
    ):
        raise ProjectDeliveryError("remote helper returned an invalid list read")
    return _project_list(text, str(response["version"]))


def _apply_result(wrote: bool, version: str, result: object) -> ApplyResult:
    if not isinstance(result, dict) or set(result) != {"moved", "done", "unknown", "counts"}:
        raise ProjectDeliveryError("list review returned an invalid result")
    keys: dict[str, tuple[str, ...]] = {}
    for field in ("moved", "done", "unknown"):
        values = result[field]
        if not isinstance(values, list) or not all(isinstance(key, str) for key in values):
            raise ProjectDeliveryError("list review returned an invalid result")
        keys[field] = tuple(values)
    counts = result["counts"]
    if not isinstance(counts, dict) or not all(
        isinstance(name, str) and type(count) is int for name, count in counts.items()
    ):
        raise ProjectDeliveryError("list review returned an invalid result")
    return ApplyResult(
        wrote, version, keys["moved"], keys["done"], keys["unknown"], dict(counts)
    )


def apply_project_list_review(
    target: ProjectTarget,
    *,
    levels: Mapping[str, str],
    done: Mapping[str, str],
    expected_version: str,
    today: str,
    run: Run = _bounded_subprocess_run,
) -> ApplyResult:
    """Rank and close out the list read at ``expected_version``; raises ``ProjectListChanged``.

    ``levels`` moves entries (by ``ListEntry.key``) to ``### High|Medium|Low``; ``done`` ticks
    entries and moves them to ``## Done`` with ``  Done: <today> — <note>``. Already ticked Inbox
    entries also move to Done (``ticked``) and loose entries without a level go to Medium. Moved
    blocks keep their bytes; Done entries are never deleted. Unknown keys are reported, and an
    unchanged list is not rewritten.
    """
    levels, done, today = list_text.validated_review(dict(levels), dict(done), today)
    if not isinstance(expected_version, str) or not expected_version:
        raise ProjectDeliveryError("invalid list version")
    if target.host == LOCAL_HOST:

        def operate(text: Optional[str]) -> tuple[Optional[str], ApplyResult]:
            if list_text.list_version(text) != expected_version:
                raise ProjectListChanged(f"project {_LIST} changed since it was read")
            updated, result = list_text.review_list_text(text, levels, done, today)
            return updated, _apply_result(
                updated != text, list_text.list_version(updated), result
            )

        return _local_list_operation(target, operate)
    root = _remote_root(target)
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        {
            "root": root,
            "repo": target.directory,
            "review": {
                "levels": levels, "done": done,
                "expected_version": expected_version, "today": today,
            },
        },
        run=run,
    )
    if (
        set(response) != {"ok", "wrote", "stale", "version", "result"}
        or not isinstance(response.get("wrote"), bool)
        or not isinstance(response.get("stale"), bool)
        or not isinstance(response.get("version"), str)
    ):
        raise ProjectDeliveryError("remote helper returned an invalid list review response")
    if response["stale"]:
        raise ProjectListChanged(f"project {_LIST} changed since it was read")
    return _apply_result(bool(response["wrote"]), str(response["version"]), response["result"])


def mark_project_entry_done(
    target: ProjectTarget,
    result_id: str,
    note: str,
    today: str,
    run: Run = _bounded_subprocess_run,
) -> bool:
    """Tick the open Inbox entry for ``result_id`` and move only it to ``## Done``.

    False (nothing written) when there is no open entry for that id.
    """
    list_text.mark_done_text(None, result_id, note, today)  # validate before any IO
    if target.host == LOCAL_HOST:
        return _local_list_operation(
            target, lambda text: list_text.mark_done_text(text, result_id, note, today)
        )
    root = _remote_root(target)
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        {
            "root": root,
            "repo": target.directory,
            "mark_done": {"result_id": result_id, "note": note, "today": today},
        },
        run=run,
    )
    found = response.get("found")
    if (
        set(response) != {"ok", "wrote", "found"}
        or not isinstance(found, bool)
        or response.get("wrote") is not found
    ):
        raise ProjectDeliveryError("remote helper returned an invalid mark-done response")
    return found


def upsert_project_todo(
    target: ProjectTarget,
    result_id: str,
    entry: str,
    lines: list[str],
    run: Run = _bounded_subprocess_run,
) -> bool:
    """Write the card's entry into the repo's own ``docs/TODO.md`` (``## From Wireline``, created
    at the end of the file when missing; the file too) or add the ``lines`` it lacks. Append-only:
    no other byte changes. Returns whether anything was written. Used by every operator send (web
    UI and Library Send, Telegram); only automatic routing writes ``docs/WIRELINE.md``."""
    list_text.todo_upsert_text(None, result_id, entry, lines)  # validate before any IO
    if target.host == LOCAL_HOST:
        return _local_list_operation(
            target, lambda text: list_text.todo_upsert_text(text, result_id, entry, lines),
            name=_TODO, create=True,
        )
    root = _remote_root(target)
    response = _remote_call(
        target.ssh_target,
        _REMOTE_WRITE_PROGRAM,
        {"root": root, "repo": target.directory,
         "todo": {"result_id": result_id, "entry": entry, "lines": list(lines)}},
        run=run,
    )
    added = response.get("added")
    if (
        set(response) != {"ok", "wrote", "added"}
        or not isinstance(added, bool)
        or response.get("wrote") is not added
    ):
        raise ProjectDeliveryError("remote helper returned an invalid to-do response")
    return added
