"""One non-interactive agent-CLI turn with a tool allowlist, an egress proxy and an audited log.

The two tool-using steps (``web_research``, ``code_check``) run through ``run_turn``. What Wireline
itself enforces for every turn:

* **Allowlist audit.** Every tool call is parsed from the CLI's JSON event stream. A call to a
  tool outside the step's allowlist, a call with unexpected argument keys, a call whose result
  never appears, a line that starts with ``{`` but does not parse, or (claude) a missing start-up
  event or a start-up tool list wider than the allowlist fails the turn.
* **Caps.** stdout is read as it arrives; more tool calls than ``max_tool_calls`` or more output
  than ``MAX_OUTPUT_BYTES`` kills the CLI's process group and fails the turn. A wall-clock timeout
  does the same. omp also gets ``--max-cost`` and claude ``--max-budget-usd`` (``MAX_COST_USD``).
* **Egress proxy.** Every turn runs behind ``egress_proxy.EgressProxy``, exported to the child as
  its proxy variables with an empty ``NO_PROXY``. The proxy resolves each target and connects only
  when every address is public, then records it. After a research turn, a successful URL fetch in
  the tool log whose host the proxy never allowed fails the turn: the client bypassed the proxy.
  A client that ignores proxy variables is therefore detected afterwards, not prevented;
  ``LLM_CLI_ISOLATION_COMMAND`` can add a network namespace that reaches only the proxy.
* **Working directory.** A fresh directory in a private 0700 parent (``$XDG_RUNTIME_DIR`` when
  available), removed afterwards, also on SIGTERM. Research runs in an empty directory; a code
  check's snapshot is placed in ``<cwd>/repo`` so a repo's own CLI config is not in the cwd.
* **Environment.** The child gets ``llm_backend``'s CLI environment: in login mode the CLI's own
  login (HOME, config directory) and network variables, never provider keys or Wireline's
  secrets. Key mode (the preset's key variable is set) passes that one key with a disposable HOME.

What the CLI enforces, from its documented flags (``doctor --sandbox`` tests it, and both steps
refuse to run until that canary has passed for the installed CLI version):

``claude``  ``--tools`` and ``--allowedTools`` set to the allowlist, ``--restricted``,
            ``--safe-mode``, ``--setting-sources ""``, an empty strict MCP config,
            ``--permission-mode dontAsk`` and ``--permission-prompts none``.
``omp``     ``--no-tools --tools <allowlist>`` with skills, rules, extensions, context files,
            LSP and sessions off, plus a generated overlay: memory off, no workspace tree, magic
            keywords off, no model fallback, the user's ``tools.approval`` grants cleared, an
            approval mode with nobody to approve, pattern-only ``toolInterceptor`` rules (research:
            ``read`` takes http(s) URLs only; code check: no ``scheme:/`` arguments) and
            restricted folders. Research pins ``web_search`` to free keyless engines and the URL
            reader to ``local``, and refuses to run while omp holds a credential for a paid search
            or reader service (``omp_search_refusal``). Both steps get ``--no-judge
            --no-spotlight``; a code check adds ``--offline``, disables URL reads and fences every folder but its own run directory
            (a point-in-time list, so the path audit in ``code_check`` is the backstop).

No skip-permissions, auto-approve or yolo mode is ever used. Search queries go to the third-party
engines behind ``web_search``/``WebSearch``. ``codex`` always carries its shell tool, so it is not
supported; nor are ``pi``, a custom ``LLM_CLI_COMMAND`` or ``LLM_BACKEND=api`` without
``AGENT_CLI`` (``agent_cli``). Settings: ``AGENT_CLI``, ``AGENT_MODEL``. Each turn appends one
row to the ``llm_backend`` usage meter.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlsplit

from . import llm_backend
from .egress_proxy import EgressProxy, ProxyRecord

RESEARCH = "research"
CODE_CHECK = "code_check"
STEPS = (RESEARCH, CODE_CHECK)
SUPPORTED_CLIS = ("claude", "omp")
TOOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "claude": {RESEARCH: ("WebSearch", "WebFetch"), CODE_CHECK: ("Read", "Grep", "Glob")},
    "omp": {RESEARCH: ("web_search", "read"), CODE_CHECK: ("read", "grep", "glob")},
}
# The one argument key each tool's target comes from, and every key a call may carry.
TARGET_KEY = {
    "WebSearch": "query", "WebFetch": "url", "Read": "file_path", "Grep": "path", "Glob": "path",
    "web_search": "query", "read": "path", "grep": "path", "glob": "path",
}
ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "WebSearch": frozenset({"query", "allowed_domains", "blocked_domains"}),
    "WebFetch": frozenset({"url", "prompt"}),
    "Read": frozenset({"file_path", "offset", "limit", "pages"}),
    "Grep": frozenset({"pattern", "path", "glob", "type", "output_mode", "-i", "-n", "-A", "-B",
                       "-C", "context", "head_limit", "offset", "multiline"}),
    "Glob": frozenset({"pattern", "path"}),
    "web_search": frozenset({"query", "limit", "max_tokens", "num_search_results", "recency",
                             "temperature", "i"}),
    "read": frozenset({"path", "i"}),
    "grep": frozenset({"pattern", "path", "case", "gitignore", "skip", "i"}),
    "glob": frozenset({"path", "gitignore", "hidden", "limit", "i"}),
}
URL_FETCH_TOOLS = frozenset({"WebFetch", "read"})
_UNSUPPORTED = {
    "codex": "codex always carries its shell tool, so a turn cannot be held to the step's tools",
}
MAX_OUTPUT_BYTES = 8_000_000
MAX_COST_USD = "5"

_CLAUDE_ARGV = (
    "-p", "--restricted", "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
    "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands", "--no-chrome",
    "--no-session-persistence", "--permission-mode", "dontAsk", "--permission-prompts", "none",
    "--output-format", "stream-json", "--verbose", "--max-budget-usd", MAX_COST_USD,
)
_OMP_ARGV = (
    "-p", "--mode", "json", "--no-session", "--no-skills", "--no-rules", "--no-extensions",
    "--no-lsp", "--no-title", "--no-context-files", "--no-pty", "--no-tools", "--no-judge",
    "--no-spotlight", f"--max-cost={MAX_COST_USD}",
)
_OMP_STEP_ARGV = {RESEARCH: (), CODE_CHECK: ("--offline",)}
_OMP_APPROVAL = {RESEARCH: "always-ask-cached", CODE_CHECK: "always-ask"}
_OMP_COMMON = (
    'memory:\n  backend: "off"\nincludeWorkspaceTree: false\n'
    "magicKeywords:\n  enabled: false\n"
)
# Pattern-only rules, matched against the call's JSON arguments before approval. Research:
# `read` takes one http(s) URL (no `;` lists). Code check: no `scheme:/` argument (internal URLs,
# `x:/..`), and no path list, absolute or home path, or `..` (omp fans `a;b` out and fences only
# the first element).
_OMP_RESEARCH_INTERCEPT = (
    "toolInterceptor:\n  enabled: true\n  rules:\n"
    "    - tools: [read]\n"
    "      pattern: '\"path\"\\s*:\\s*\"(?!https?://)|\"path\"\\s*:\\s*\"[^\"]*;'\n"
    "      message: Only public http(s) URLs may be read.\n"
)
_OMP_CHECK_INTERCEPT = (
    "toolInterceptor:\n  enabled: true\n  rules:\n"
    "    - tools: [read, grep, glob]\n"
    "      pattern: '[A-Za-z][A-Za-z0-9+.-]*:/|\"path\"\\s*:\\s*\"(?:[^\"]*[;,{}\\s]|[/~]|[^\"]*\\.\\.)'\n"
    "      message: Only files inside ./repo may be read.\n"
)
_OMP_RESEARCH_OVERLAY = _OMP_COMMON + (
    # The `web` role picks the engine behind web_search: free keyless engines only (a set
    # fallback chain is the whole chain, so hosted search is never appended).
    "modelRoles:\n  web: web/parallel\n"
    "retry:\n  modelFallback: false\n  fallbackChains:\n    web:\n      - web/keenable\n"
    "      - web/startpage\n      - web/duckduckgo\n"
    "providers:\n  fetch: local\n"
    + _OMP_RESEARCH_INTERCEPT +
    "tools:\n  approvalMode: always-ask-cached\n"
    "  approval:\n    read: null\n    web_search: null\n"
    '  restrictedFolders:\n    - "~"\n'
)
# The code-check overlay up to its restricted-folder list, which ``omp_overlay`` appends per run.
_OMP_CHECK_OVERLAY_HEAD = (
    _OMP_COMMON + "retry:\n  modelFallback: false\nfetch:\n  enabled: false\n"
    + _OMP_CHECK_INTERCEPT +
    "tools:\n  approvalMode: always-ask\n"
    "  approval:\n    read: null\n    grep: null\n    glob: null\n"
    "  restrictedFolders:\n"
)
# Credentials omp would use instead of the keyless path (paid search engines, remote readers,
# and the X reader that bills an xAI key).
OMP_PAID_CREDENTIALS = ("parallel", "keenable", "firecrawl", "jina", "xai")
_RESULT_TEXT_LIMIT = 20_000
_DETAIL_LIMIT = 200
_STDERR_LIMIT = 64_000


@dataclass
class ToolCall:
    """One tool call from the event stream. ``status``: ``ok`` (a non-error result arrived),
    ``refused`` (an error result arrived) or ``missing`` (no result seen)."""

    tool: str
    target: str
    args: dict[str, Any]
    status: str = "missing"
    text: str = ""
    final_url: str = ""
    resolved: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class TurnResult:
    ok: bool
    cli: str
    step: str
    text: str = ""
    error: str = ""
    model: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    duration_s: float = 0.0
    workdir: str = ""  # the CLI's cwd (removed afterwards); a snapshot lives in workdir/repo
    proxy_records: list[ProxyRecord] = field(default_factory=list)


# --- configuration ------------------------------------------------------------------------------


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def agent_model() -> str:
    return _env("AGENT_MODEL")


def agent_cli(which: Callable[[str], Optional[str]] = shutil.which) -> tuple[str, str]:
    """``(cli, '')`` when the tool steps can run, else ``('', why not)``. No calls."""
    name = _env("AGENT_CLI").lower()
    if not name:
        if llm_backend.backend() != "cli":
            return "", ("no agent CLI for tool steps: set AGENT_CLI=claude or omp "
                        "(the API backend has no tools)")
        if _env("LLM_CLI_COMMAND"):
            return "", "a custom LLM_CLI_COMMAND has no tool allowlist: set AGENT_CLI=claude or omp"
        name = _env("LLM_CLI").lower()
        if not name:
            return "", "no agent CLI for tool steps: set AGENT_CLI=claude or omp"
    if name not in SUPPORTED_CLIS:
        reason = _UNSUPPORTED.get(name, f"{name!r} is not supported for tool steps")
        return "", f"{reason} (supported: {', '.join(SUPPORTED_CLIS)})"
    if which(name) is None:
        return "", f"`{name}` is not on PATH"
    model_id = agent_model()
    if model_id and re.search(r"(?:^|[-:/])latest$", model_id, re.IGNORECASE):
        return "", f"AGENT_MODEL={model_id!r} is a moving alias; pin an exact model ID"
    return name, ""


def tools_for(cli: str, step: str) -> tuple[str, ...]:
    return TOOLS[cli][step]


def config_fingerprint(cli: str) -> str:
    """A hash of everything that shapes ``cli``'s sandbox, as rendered: each step's argv (with
    placeholders for the binary, prompt, overlay path and model) and overlay template, plus the
    allowed argument keys."""
    material: dict[str, Any] = {"keys": {k: sorted(v) for k, v in ALLOWED_KEYS.items()}}
    for step in STEPS:
        material[step] = {
            "argv": build_argv(cli, step, binary=cli, system_prompt="<system prompt>",
                               model_id="<model>", overlay=Path("<overlay>"), timeout=1),
            "overlay": "" if cli != "omp" else (
                _OMP_RESEARCH_OVERLAY if step == RESEARCH else _OMP_CHECK_OVERLAY_HEAD),
        }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


# --- sandbox ------------------------------------------------------------------------------------


def _owned_dir(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()


def _private_parent() -> Path:
    """A 0700 directory this user owns, outside home: under ``$XDG_RUNTIME_DIR`` (a private
    per-user directory) when it exists, else the temp directory."""
    home = Path.home().resolve()
    runtime = _env("XDG_RUNTIME_DIR")
    if runtime and _owned_dir(Path(runtime)):
        base = Path(runtime).resolve()
    else:
        base = Path(tempfile.gettempdir()).resolve()
        if base == home or home in base.parents:
            base = Path("/tmp")
    root = base / f"wireline-agent-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    if not _owned_dir(root):
        raise OSError(f"{root} is not a directory owned by this user")
    os.chmod(root, 0o700)
    return root


def fence_folders(cwd: Path) -> list[str]:
    """Home plus every sibling of every ancestor of ``cwd``: the whole filesystem but ``cwd``,
    as it stands now (entries created later are not in the list)."""
    cwd = cwd.resolve()
    keep = {cwd, *cwd.parents}
    folders = ["~"]
    child = cwd
    for parent in cwd.parents:
        for name in sorted(os.listdir(parent)):
            entry = parent / name
            if entry == child:
                continue
            try:
                resolved = entry.resolve()
            except (OSError, RuntimeError):
                resolved = entry
            if resolved not in keep:
                folders.append(str(entry))
        child = parent
    return folders


def omp_overlay(step: str, cwd: Path) -> str:
    if step == RESEARCH:
        return _OMP_RESEARCH_OVERLAY
    entries = "".join(f"    - {json.dumps(folder)}\n" for folder in fence_folders(cwd))
    return _OMP_CHECK_OVERLAY_HEAD + entries


def build_argv(cli: str, step: str, *, binary: str, system_prompt: str, model_id: str = "",
               overlay: Optional[Path] = None, timeout: int = 0) -> list[str]:
    tools = ",".join(tools_for(cli, step))
    # A trailing newline: omp reads a one-line --system-prompt as a file path first.
    system_prompt = system_prompt.rstrip("\n") + "\n"
    if cli == "claude":
        argv = [binary, *_CLAUDE_ARGV, "--tools", tools, "--allowedTools", tools,
                "--system-prompt", system_prompt]
        if model_id:
            argv += ["--model", model_id]
        return argv
    if overlay is None:
        raise ValueError("omp needs its config overlay")
    argv = [binary, *_OMP_ARGV, *_OMP_STEP_ARGV[step], "--config", str(overlay), "--tools", tools,
            "--approval-mode", _OMP_APPROVAL[step], "--system-prompt", system_prompt]
    if timeout:
        argv.append(f"--max-time={timeout}")
    if model_id:
        argv.append(f"--model={model_id}")
    return argv


def child_env(cli: str, home: Path) -> tuple[dict[str, str], str]:
    """``(env, billing)`` exactly as ``llm_backend`` builds it for the CLI preset."""
    return llm_backend._cli_env(llm_backend.CLI_PRESETS[cli], home)


def omp_search_refusal() -> str:
    """Why omp's free-search and local-reader pins cannot hold ("" when they hold): omp prefers a
    stored credential over the keyless path, which would bill a paid account."""
    binary = shutil.which("omp")
    if binary is None:
        return "`omp` is not on PATH"
    home = Path(tempfile.mkdtemp(prefix="home-", dir=_private_parent()))
    try:
        env, _ = child_env("omp", home)
        for name in OMP_PAID_CREDENTIALS:
            try:
                done = subprocess.run([binary, "token", name], capture_output=True, text=True,
                                      timeout=30, env=env, cwd=str(home))
            except (OSError, subprocess.TimeoutExpired) as exc:
                return f"could not check omp's {name} credential: {type(exc).__name__}"
            if done.returncode == 0:
                return (f"omp holds a {name} credential, so search or page reads could bill it; "
                        "research uses free keyless services only (remove the credential to run)")
            if "No active credential" not in (done.stderr or ""):
                return f"omp {name} credential check failed (exit {done.returncode})"
        return ""
    finally:
        shutil.rmtree(home, ignore_errors=True)


# --- event streams ------------------------------------------------------------------------------


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text") or "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return ""


@dataclass
class _Parsed:
    text: str = ""
    error: str = ""
    model: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    exposed_tools: Optional[list[str]] = None  # claude's init event: the tools the turn had
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


def _events(stdout: str, out: _Parsed) -> Iterator[dict[str, Any]]:
    for line in stdout.splitlines():
        stripped = line.strip()
        try:
            event = json.loads(stripped)
        except ValueError:
            if stripped.startswith("{") and not out.error:
                out.error = "unparseable event in the CLI's output"
            continue
        if isinstance(event, dict):
            yield event


def _tokens(total: Optional[int], value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (total or 0) + value
    return total


def _new_call(name: str, args: Any) -> ToolCall:
    args = args if isinstance(args, dict) else {}
    target = args.get(TARGET_KEY.get(name, ""))
    return ToolCall(tool=name, target=target.strip() if isinstance(target, str) else "", args=args)


def parse_claude(stdout: str) -> _Parsed:
    """``claude -p --output-format stream-json --verbose``: tool_use blocks in assistant
    messages, tool_result blocks in user messages, one final ``result`` event."""
    out = _Parsed()
    calls: dict[str, ToolCall] = {}
    final: Optional[dict[str, Any]] = None
    for event in _events(stdout, out):
        kind = event.get("type")
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        blocks = message.get("content") if isinstance(message.get("content"), list) else []
        if kind == "system" and event.get("subtype") == "init":
            tools = event.get("tools")
            out.exposed_tools = [str(t) for t in tools] if isinstance(tools, list) else []
            out.model = str(event.get("model") or "")
        elif kind == "assistant":
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    call = _new_call(str(block.get("name") or ""), block.get("input"))
                    calls[str(block.get("id") or len(calls))] = call
                    out.calls.append(call)
        elif kind == "user":
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    call = calls.get(str(block.get("tool_use_id") or ""))
                    if call is not None:
                        call.status = "refused" if block.get("is_error") else "ok"
                        call.text = _block_text(block.get("content"))[:_RESULT_TEXT_LIMIT]
        elif kind == "result":
            final = event
    if out.exposed_tools is None and not out.error:
        out.error = "claude emitted no init event, so its tool list is unproven"
    if final is None:
        out.error = out.error or "claude produced no result event"
        return out
    usage = final.get("usage") if isinstance(final.get("usage"), dict) else {}
    for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        out.prompt_tokens = _tokens(out.prompt_tokens, usage.get(key))
    out.completion_tokens = _tokens(None, usage.get("output_tokens"))
    text = str(final.get("result") or "").strip()
    if out.error:
        return out
    if final.get("is_error"):
        out.error = f"claude failed: {text[:_DETAIL_LIMIT] or 'no detail'}"
    elif final.get("subtype") != "success":
        out.error = f"claude stopped early ({final.get('subtype')})"
    elif llm_backend.looks_like_agent_error(text):
        out.error = f"claude reported an error: {text[:_DETAIL_LIMIT]}"
    else:
        out.text = text
    return out


def parse_omp(stdout: str) -> _Parsed:
    """``omp -p --mode json``: tool_execution_start/end pairs and assistant message_end events."""
    out = _Parsed()
    calls: dict[str, ToolCall] = {}
    final: Optional[dict[str, Any]] = None
    for event in _events(stdout, out):
        kind = event.get("type")
        if kind == "tool_execution_start":
            call = _new_call(str(event.get("toolName") or ""), event.get("args"))
            calls[str(event.get("toolCallId") or len(calls))] = call
            out.calls.append(call)
        elif kind == "tool_execution_end":
            call = calls.get(str(event.get("toolCallId") or ""))
            if call is None or call.tool != event.get("toolName"):
                continue
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            details = result.get("details") if isinstance(result.get("details"), dict) else {}
            meta = details.get("meta") if isinstance(details.get("meta"), dict) else {}
            call.status = "refused" if event.get("isError") else "ok"
            call.text = _block_text(result.get("content"))[:_RESULT_TEXT_LIMIT]
            call.final_url = str(details.get("finalUrl") or "")
            call.resolved = [str(v) for v in (details.get("resolvedPath"), meta.get("source"))
                             if isinstance(v, str) and v]
        elif kind == "message_end":
            message = event.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                final = message
                usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
                for key in ("input", "cacheRead", "cacheWrite"):
                    out.prompt_tokens = _tokens(out.prompt_tokens, usage.get(key))
                out.completion_tokens = _tokens(out.completion_tokens, usage.get("output"))
    if out.error:
        return out
    if final is None:
        out.error = "omp produced no assistant message"
        return out
    out.model = str(final.get("model") or "")
    if final.get("stopReason") != "stop":
        detail = final.get("errorMessage") or "no error message"
        out.error = f"omp stopped early ({final.get('stopReason')}): {str(detail)[:_DETAIL_LIMIT]}"
        return out
    text = _block_text(final.get("content")).strip()
    if llm_backend.looks_like_agent_error(text):
        out.error = f"omp reported an error: {text[:_DETAIL_LIMIT]}"
    else:
        out.text = text
    return out


def log_breach(cli: str, step: str, parsed: _Parsed) -> str:
    """Why the tool log breaks the contract ("" when it does not): a tool outside the allowlist
    (used or offered), unexpected argument keys, or a call with no result."""
    allowed = set(tools_for(cli, step))
    extra = sorted({call.tool for call in parsed.calls} - allowed)
    if extra:
        return f"tool outside the allowlist used: {', '.join(extra)}"
    if parsed.exposed_tools is not None:
        offered = sorted(set(parsed.exposed_tools) - allowed)
        if offered:
            return f"CLI offered tools outside the allowlist: {', '.join(offered)}"
    for call in parsed.calls:
        unexpected = sorted(set(call.args) - ALLOWED_KEYS[call.tool])
        if unexpected:
            return f"{call.tool} called with unexpected arguments: {', '.join(unexpected)[:120]}"
        if call.status == "missing":
            return f"{call.tool} call has no result in the log"
    return ""


def fetched_urls(call: ToolCall) -> list[str]:
    """Every http(s) URL a URL-capable call reached: each ``;``-separated element and the
    reader's final URL after redirects."""
    if call.tool not in URL_FETCH_TOOLS:
        return []
    parts = [p.strip() for p in call.target.split(";")] if call.tool == "read" else [call.target]
    parts.append(call.final_url)
    return [p for p in parts if p.lower().startswith(("http://", "https://"))]


def _host_port(url: str) -> Optional[tuple[str, int]]:
    try:
        parts = urlsplit(url)
        return (parts.hostname or "").lower(), parts.port or (
            443 if parts.scheme.lower() == "https" else 80)
    except ValueError:
        return None


def proxy_bypass(calls: list[ToolCall], records: list[ProxyRecord]) -> str:
    """The first successfully fetched URL whose host the proxy never saw ("" when none).

    A call whose every URL the proxy refused reached nothing (the reader reports the proxy's 403
    as page content), so it is marked ``refused`` here instead of counting as a fetch.
    """
    allowed = {(r.host.lower().strip("[]"), r.port) for r in records if r.allowed}
    refused = {(r.host.lower().strip("[]"), r.port) for r in records if not r.allowed}
    for call in calls:
        if not call.ok:
            continue
        urls = fetched_urls(call)
        keys = [_host_port(url) for url in urls]
        for url, key in zip(urls, keys):
            if key is None or (key not in allowed and key not in refused):
                return url
        if keys and all(key not in allowed for key in keys):
            call.status = "refused"
    return ""


def non_url_read(calls: list[ToolCall]) -> str:
    """A successful research read whose target is not all http(s) URLs ("" when none)."""
    for call in calls:
        if call.ok and call.tool == "read":
            for part in call.target.split(";"):
                if not part.strip().lower().startswith(("http://", "https://")):
                    return call.target or "(no target)"
    return ""


# --- the turn -----------------------------------------------------------------------------------


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


class _Terminated(Exception):
    pass


def _raise_terminated(signum: int, _frame: Any) -> None:
    raise _Terminated(signum)


def _count_calls(line: str) -> int:
    try:
        event = json.loads(line)
    except ValueError:
        return 0
    if not isinstance(event, dict):
        return 0
    if event.get("type") == "tool_execution_start":
        return 1
    if event.get("type") == "assistant":
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        blocks = message.get("content") if isinstance(message.get("content"), list) else []
        return sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use")
    return 0


def _stream(proc: subprocess.Popen, prompt: str, *, deadline: float, max_calls: int,
            max_bytes: int) -> tuple[str, str, str]:
    """``(stdout, stderr, why it was killed or '')``, reading stdout as it arrives."""
    chunks: list[str] = []
    errs: list[str] = []
    state = {"bytes": 0, "calls": 0, "killed": ""}

    def feed() -> None:
        try:
            proc.stdin.write(prompt)  # type: ignore[union-attr]
            proc.stdin.close()  # type: ignore[union-attr]
        except (BrokenPipeError, OSError, ValueError):
            pass

    def drain_err() -> None:
        size = 0
        for line in proc.stderr:  # type: ignore[union-attr]
            if size < _STDERR_LIMIT:
                errs.append(line)
                size += len(line)

    def read_out() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            state["bytes"] += len(line.encode("utf-8", "replace"))
            state["calls"] += _count_calls(line)
            if state["bytes"] > max_bytes:
                state["killed"] = f"output over {max_bytes} bytes"
            elif max_calls and state["calls"] > max_calls:
                state["killed"] = f"more than {max_calls} tool calls"
            if state["killed"]:
                _kill(proc)
                break
            chunks.append(line)

    threads = [threading.Thread(target=f, daemon=True) for f in (feed, drain_err, read_out)]
    for thread in threads:
        thread.start()
    try:
        proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        state["killed"] = state["killed"] or "timeout"
        _kill(proc)
        proc.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=5)
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            pipe.close()
    return "".join(chunks), "".join(errs), str(state["killed"])


def run_turn(cli: str, step: str, prompt: str, *, system_prompt: str, timeout: int,
             prepare: Optional[Callable[[Path], None]] = None,
             max_tool_calls: int = 0) -> TurnResult:
    """One turn of ``step`` on ``cli`` behind a fresh egress proxy. ``prepare(cwd)`` fills the
    working directory first (its exceptions propagate). The run directory is removed on every exit
    path, SIGTERM included."""
    if cli not in SUPPORTED_CLIS or step not in STEPS:
        raise ValueError(f"unsupported cli/step: {cli}/{step}")
    result = TurnResult(ok=False, cli=cli, step=step, model=agent_model())
    binary = shutil.which(cli)
    if binary is None:
        result.error = f"`{cli}` is not on PATH"
        return result
    try:
        launcher = shlex.split(_env("LLM_CLI_ISOLATION_COMMAND"))
    except ValueError as exc:
        result.error = f"LLM_CLI_ISOLATION_COMMAND is not a valid command line: {exc}"
        return result
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=_private_parent()))
    proc: Optional[subprocess.Popen] = None
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        workdir, home = run_dir / "work", run_dir / "home"
        workdir.mkdir()
        home.mkdir()
        result.workdir = str(workdir)
        if prepare is not None:
            prepare(workdir)
        overlay = None
        if cli == "omp":
            overlay = run_dir / "overlay.yml"
            overlay.write_text(omp_overlay(step, workdir), encoding="utf-8")
        env, billing = child_env(cli, home)
        argv = [*launcher, *build_argv(cli, step, binary=binary, system_prompt=system_prompt,
                                       model_id=result.model, overlay=overlay, timeout=timeout)]
        if billing == "api_key":
            argv += llm_backend.CLI_PRESETS[cli].key_argv
        started = time.monotonic()
        meter = dict(role=llm_backend.role_for(step), purpose=step, backend_name="cli",
                     provider=cli, model_id=result.model, billing=billing, started=started)
        with EgressProxy() as proxy:
            env.update(proxy.child_env())
            try:
                proc = subprocess.Popen(argv, cwd=workdir, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, errors="replace", start_new_session=True)
            except OSError as exc:
                result.error = (f"{cli} failed to run: {type(exc).__name__}: "
                                f"{str(exc)[:_DETAIL_LIMIT]}")
                return result
            # omp stops itself at --max-time; the grace lets it report.
            stdout, stderr, killed = _stream(proc, prompt, deadline=started + timeout + 30,
                                             max_calls=max_tool_calls, max_bytes=MAX_OUTPUT_BYTES)
            result.proxy_records = list(proxy.records)
        result.duration_s = round(time.monotonic() - started, 3)
        parsed = parse_claude(stdout) if cli == "claude" else parse_omp(stdout)
        result.calls = parsed.calls
        result.prompt_tokens, result.completion_tokens = parsed.prompt_tokens, parsed.completion_tokens
        result.model = result.model or parsed.model
        meter["model_id"] = result.model
        breach = log_breach(cli, step, parsed)
        bypass = proxy_bypass(parsed.calls, result.proxy_records) if step == RESEARCH else ""
        local = non_url_read(parsed.calls) if step == RESEARCH else ""
        if killed:
            result.error = f"{cli} {step} turn stopped: {killed}"
        elif breach:
            result.error = breach
        elif local:
            result.error = f"a research read reached a non-URL target: {local[:120]}"
        elif bypass:
            result.error = f"a fetch bypassed the egress proxy: {bypass[:120]}"
        elif parsed.error:
            result.error = parsed.error
        elif proc.returncode != 0:
            detail = llm_backend._stderr_detail(stderr or "", "", proc.returncode)
            result.error = f"{cli} exit {proc.returncode}: {detail[:_DETAIL_LIMIT]}"
        elif not parsed.text:
            result.error = f"{cli} produced no output"
        else:
            result.ok, result.text = True, parsed.text
        llm_backend._record(ok=result.ok, prompt_tokens=result.prompt_tokens,
                            completion_tokens=result.completion_tokens,
                            usage={"tool_calls": len(result.calls)}, **meter)
        return result
    finally:
        if proc is not None and proc.poll() is None:
            _kill(proc)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        shutil.rmtree(run_dir, ignore_errors=True)


def describe_steps(which: Callable[[str], Optional[str]] = shutil.which) -> list[tuple[str, bool, str]]:
    """``(step, available, detail)`` for doctor and dry runs. No calls."""
    cli, reason = agent_cli(which)
    research_on = _env("RESEARCH_ENABLED") != "0"
    check_on = _env("CODE_CHECK_ENABLED") == "1"
    out = []
    for step, enabled, gate in ((RESEARCH, research_on, "RESEARCH_ENABLED=0"),
                                (CODE_CHECK, check_on, "CODE_CHECK_ENABLED!=1")):
        if not enabled:
            out.append((step, False, f"off ({gate})"))
        elif not cli:
            out.append((step, False, f"skips: {reason}"))
        else:
            model_id = agent_model() or f"{cli} default model"
            out.append((step, True, f"{cli} ({model_id}), tools {', '.join(tools_for(cli, step))}"))
    return out
