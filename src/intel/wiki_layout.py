"""Where the self-building wiki lives and which of its pages Wireline may edit.

The wiki is a folder of plain markdown (an Obsidian vault works as is). ``WIKI_DIR`` picks it;
the default is ``wiki/`` in the state directory (``INTEL_STATE_DIR``, else ``state/``).

- ``sources/<YYYY-MM>/``: one write-up per saved or high-value item, written once, never rewritten.
- ``topics/<area>/``: topic pages (a model-written ``## Summary`` and a ``## Timeline`` of one
  line per source) and the generated ``hub-<area>`` page. A page's folder is its first area;
  areas are the collections in ``configs/collections.json`` plus ``general``.
- ``dossiers/``: one running dossier per Focus area (``configs/focus.json``).
- ``index.md`` (generated below its marker, hand-curated above it) and ``README.md`` (written
  once when absent) stay at the root.
- Every other folder and root page is the owner's: Wireline reads and mirrors it for search, never
  edits it.

Slugs (file stems) are unique across the whole wiki, so ``[[slug]]`` links resolve anywhere.

Hand edits win. ``PageGuard`` remembers the hash of every page Wireline last wrote; a page whose
text no longer matches was edited by hand. Hand-edited topic pages and dossiers get
``summary: manual`` in their frontmatter: Wireline keeps adding timeline and evidence lines but
never rewrites their prose again (set ``summary: auto`` to hand a page back). A hand-edited hub
is left alone. A page changed on disk while a run was in progress is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from .paths import checkout_path, state_dir
from .vocabulary import COLLECTIONS

SOURCES = "sources"
TOPICS = "topics"
DOSSIERS = "dossiers"
GENERAL = "general"
# Folders whose pages Wireline creates and may edit (relative to the wiki root).
MANAGED_FOLDERS = (SOURCES, TOPICS, DOSSIERS)
INDEX = "index.md"
README = "README.md"
ROOT_FILES = frozenset({INDEX, README, "log.md"})
# Never walked: version control, Obsidian settings and trash.
SKIP_DIRS = frozenset({".git", ".obsidian", ".trash"})
SUMMARY_MANUAL = "manual"
SUMMARY_AUTO = "auto"

README_TEXT = """# Wiki

Wireline keeps this folder up to date from what you save and follow.

- `sources/` holds one write-up per saved or high-value item. Wireline writes each once.
- `topics/<area>/` holds topic pages (a summary plus a dated timeline of sources) and one
  `hub-<area>` page per area.
- `dossiers/` holds one running dossier per Focus area.
- `index.md` lists everything. Write your own notes above its marker line; Wireline regenerates
  the part below it.

Any other folder is yours: Wireline reads it for search and never edits it. When you edit a topic
page or dossier by hand, Wireline marks it `summary: manual` and stops rewriting its prose; it
still adds new timeline and evidence lines. Set `summary: auto` to hand the page back.
"""


def wiki_dir() -> Path:
    """``WIKI_DIR``, else ``wiki/`` in the state directory."""
    configured = os.getenv("WIKI_DIR", "").strip()
    return checkout_path(configured) if configured else state_dir() / "wiki"


def default_state_path() -> Path:
    return state_dir() / "wiki.json"


def area_choices() -> list[dict[str, str]]:
    """The collections as ``{key, title, about}``, then ``general``."""
    choices = [{"key": c["slug"], "title": c["title"], "about": c["description"]}
               for c in COLLECTIONS if c["slug"] != GENERAL]
    choices.append({"key": GENERAL, "title": "General",
                    "about": "Anything that fits none of the areas above."})
    return choices


def topic_folder(areas: Iterable[str], known: Iterable[str]) -> str:
    """``topics/<first known area>``; ``topics/general`` when none is known."""
    allowed = set(known)
    for area in areas:
        if area in allowed:
            return f"{TOPICS}/{area}"
    return f"{TOPICS}/{GENERAL}"


class UnsafePath(ValueError):
    """A path that leaves the wiki root or passes through a symlink below it."""


def contained(root: Path, path: Path) -> bool:
    """``path`` is lexically under ``root`` and no existing component below ``root`` is a symlink
    (the root itself may be one). Wireline never reads, writes or mirrors anything else."""
    try:
        rel = Path(os.path.normpath(path)).relative_to(os.path.normpath(root))
    except ValueError:
        return False
    if ".." in rel.parts:
        return False
    current = Path(root)
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return False
    return True


def read_page(root: Path, path: Path) -> Optional[str]:
    """The page's text, ``None`` when it does not exist; ``UnsafePath`` outside the root."""
    if not contained(root, path):
        raise UnsafePath(f"{path} is outside the wiki or behind a symlink")
    return path.read_text(encoding="utf-8") if path.is_file() else None


def walk_pages(root: Path, folder: str = "") -> list[Path]:
    """Every markdown file under ``root/folder``, sorted, skipping ``SKIP_DIRS`` and symlinks
    (linked files and linked directories alike)."""
    top = root / folder if folder else root
    found: list[Path] = []
    if not top.is_dir() or not contained(root, top):
        return found
    for current, dirs, files in os.walk(top):
        dirs[:] = sorted(d for d in dirs
                         if d not in SKIP_DIRS and not (Path(current) / d).is_symlink())
        found.extend(path for name in sorted(files) if name.endswith(".md")
                     and not (path := Path(current) / name).is_symlink())
    return found


def managed_pages(root: Path, folders: Iterable[str] = (TOPICS, DOSSIERS)) -> dict[str, Path]:
    """Every page under ``folders`` by slug. Raises ``ValueError`` when two share a slug."""
    pages: dict[str, Path] = {}
    for folder in folders:
        for path in walk_pages(root, folder):
            if path.name in ROOT_FILES:
                continue
            if path.stem in pages:
                raise ValueError(f"duplicate wiki slug {path.stem!r}: {pages[path.stem]} and {path}")
            pages[path.stem] = path
    return pages


def all_slugs(root: Path) -> set[str]:
    """Every file stem in the wiki, so a new slug never collides with an existing page."""
    stems: set[str] = set()
    if not root.is_dir():
        return stems
    for _current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]  # stems only; nothing is read
        stems.update(Path(name).stem.lower() for name in files)
    return stems


def is_managed(rel: str) -> bool:
    """``rel`` (relative to the wiki root) is ``index.md`` or a page Wireline may write."""
    if rel == INDEX:
        return True
    parts = rel.split("/")
    return (len(parts) >= 2 and parts[0] in MANAGED_FOLDERS and rel.endswith(".md")
            and parts[-1] not in ROOT_FILES)


# --- frontmatter and sections -------------------------------------------------------------------


def _parse_value(raw: str) -> Any:
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
        return [str(_parse_value(part)) for part in value[1:-1].split(",") if part.strip()]
    if len(value) >= 2 and value[0] == value[-1] == '"':
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value[1:-1]
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    return value


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """``(fields, body)`` for a flat ``key: value`` frontmatter block; a key with no value followed
    by ``- item`` lines becomes a list. Never raises: no frontmatter returns ``({}, text)``."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end < 0:
        return {}, text
    fields: dict[str, Any] = {}
    key = ""
    for line in text[4:end].splitlines():
        item = line.strip()
        if item.startswith("- ") and key and (fields[key] == "" or isinstance(fields[key], list)):
            fields[key] = [*(fields[key] or []), str(_parse_value(item[2:]))]
            continue
        if not line or line[0] in " \t#-" or ":" not in line:
            continue
        key, _, raw = line.partition(":")
        key = key.strip()
        if not raw.strip().startswith(('"', "'")):
            raw = raw.split(" #", 1)[0]
        fields[key] = _parse_value(raw)
    body = text[end + 4:]
    return fields, body[1:] if body.startswith("\n") else body


def scalar(value: str) -> str:
    return value if re.fullmatch(r"[a-z0-9][a-z0-9._-]*", value) else json.dumps(value, ensure_ascii=False)


def flow(values: Iterable[str]) -> str:
    return "[" + ", ".join(scalar(v) for v in values) + "]"


def set_frontmatter_field(text: str, key: str, rendered: str) -> str:
    """Set ``key: rendered`` in the frontmatter, replacing an existing line or appending one."""
    end = text.find("\n---", 4) if text.startswith("---\n") else -1
    if end < 0:
        return text
    lines = text[4:end].splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"{key}:"):
            lines[index] = f"{key}: {rendered}"
            break
    else:
        lines.append(f"{key}: {rendered}")
    return "---\n" + "\n".join(lines) + text[end:]


def section(body: str, heading: str) -> str:
    """Text under ``## heading`` up to the next ``## `` heading (empty when absent)."""
    match = re.search(rf"^## {re.escape(heading)}[ \t]*$", body, re.MULTILINE)
    if not match:
        return ""
    rest = body[match.end():]
    following = re.search(r"^## ", rest, re.MULTILINE)
    return (rest[:following.start()] if following else rest).strip()


def replace_section(text: str, heading: str, content: str, *, before: Optional[str] = None) -> str:
    """Replace the body of ``## heading`` (up to the next ``## ``). A missing section is inserted
    before ``## before`` when that exists, else appended."""
    block = f"## {heading}\n\n{content.strip()}\n"
    match = re.search(rf"^## {re.escape(heading)}[ \t]*$", text, re.MULTILINE)
    if match:
        rest = text[match.end():]
        following = re.search(r"^## ", rest, re.MULTILINE)
        tail = rest[following.start():] if following else ""
        return text[:match.start()] + block + ("\n" + tail if tail else "")
    anchor = re.search(rf"^## {re.escape(before)}[ \t]*$", text, re.MULTILINE) if before else None
    if anchor:
        return text[:anchor.start()] + block + "\n" + text[anchor.start():]
    return text.rstrip("\n") + "\n\n" + block


def one_line(text: object) -> str:
    return " ".join(str(text or "").split())


def clip(text: object, limit: int) -> str:
    value = one_line(text)
    if len(value) <= limit:
        return value
    cut = value[:limit - 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit * 0.8 else cut).rstrip(" ,;:") + "…"


def kebab(text: str, *, words: int = 6) -> str:
    parts = re.findall(r"[a-z0-9]+", text.casefold())
    return "-".join(parts[:words])


# --- page guard -----------------------------------------------------------------------------------


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


class PageGuard:
    """Hashes of the text Wireline last wrote per page (``state["written"]``, keyed by path
    relative to the wiki root). Detects hand edits and refuses writes that would clobber them."""

    def __init__(self, root: Path, state: dict[str, Any]):
        self.root = root
        self.written: dict[str, str] = state.setdefault("written", {})

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def hand_edited(self, path: Path, text: str) -> bool:
        """``text`` (the page as read now) differs from what Wireline last wrote there."""
        return self.written.get(self.rel(path)) != text_hash(text)

    def write(self, path: Path, text: str, *, expected: Optional[str]) -> bool:
        """Write ``text`` when the file still holds ``expected`` (``None`` = must not exist).
        False (nothing written) when someone changed the file since it was read, or when the
        path leaves the wiki root or passes through a symlink. The temporary file is created
        exclusively next to the page, then renamed over it."""
        if not contained(self.root, path) or path.exists() and not path.is_file():
            return False
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        if current != expected:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        if not contained(self.root, path):
            return False
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.",
                                   suffix=".wireline.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.written[self.rel(path)] = text_hash(text)
        return True

    def forget(self, path: Path) -> None:
        self.written.pop(self.rel(path), None)


def summary_mode(fields: Mapping[str, Any]) -> str:
    """``manual`` or ``auto`` as set in the page's frontmatter; ``""`` when unset."""
    value = str(fields.get("summary") or "").strip().casefold()
    return value if value in {SUMMARY_MANUAL, SUMMARY_AUTO} else ""


# --- state and git ------------------------------------------------------------------------------


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(p)


def ensure_readme(root: Path) -> Optional[Path]:
    """Write the wiki's ``README.md`` once; an existing one (or a symlink) is never touched."""
    path = root / README
    root.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as handle:  # exclusive: never follows a link
            handle.write(README_TEXT)
    except FileExistsError:
        return None
    return path


def commit(root: Path, paths: Iterable[Path], message: str, *,
           run: Callable[..., Any] = subprocess.run) -> str:
    """Commit exactly ``paths`` when ``root`` is the top of a git repository (never pushes).
    Returns ``""`` on success or a short reason it did not commit."""
    rel = sorted({Path(p).resolve().relative_to(root.resolve()).as_posix() for p in paths})
    if not rel:
        return "nothing to commit"
    top = run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
              capture_output=True, text=True, timeout=30)
    if getattr(top, "returncode", 1) != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        return "the wiki folder is not the top of a git repository"
    added = run(["git", "-C", str(root), "add", "-A", "--", *rel],
                capture_output=True, text=True, timeout=60)
    if getattr(added, "returncode", 1) != 0:
        return "git add failed: " + (added.stderr or "").strip()[:200]
    done = run(["git", "-C", str(root), "commit", "-q", "-m", message, "--", *rel],
               capture_output=True, text=True, timeout=60)
    if getattr(done, "returncode", 1) != 0:
        return "git commit failed: " + ((done.stderr or done.stdout or "").strip()[:200])
    return ""


# --- model plumbing -----------------------------------------------------------------------------

Call = Callable[..., tuple[bool, str, str]]
Log = Callable[[str], object]
CALL_TIMEOUT = 600


class Rejected(ValueError):
    """A model reply that cannot be accepted as a whole."""


def json_object(text: str) -> dict[str, Any]:
    """The reply's JSON object (bare, fenced, or the outermost ``{...}``); ``Rejected`` otherwise."""
    value = (text or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", value, re.DOTALL)
    if fence:
        value = fence.group(1).strip()
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        try:
            data = json.loads(value[start:end + 1]) if 0 <= start < end else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        raise Rejected("reply is not a JSON object")
    return data


def call_validated(call: Call, prompt: str, parse: Callable[[str], Any], *, purpose: str,
                   label: str, log: Log) -> Any:
    """One model call plus one retry that names the rejection; raises ``Rejected``."""
    reason = ""
    for attempt in (1, 2):
        text = prompt if attempt == 1 else (
            prompt + "\n\nYour previous reply was rejected (" + reason[:400]
            + "); reply again with the complete corrected JSON object.")
        log(f"[wiki] {label} attempt {attempt}: prompt {len(text):,} chars")
        ok, out, error = call(text, purpose=purpose, timeout=CALL_TIMEOUT)
        if not ok:
            reason = error or "model call failed"
            log(f"[wiki] {label} attempt {attempt} failed: {reason}")
            continue
        try:
            return parse(out)
        except Rejected as exc:
            reason = str(exc)
            log(f"[wiki] {label} attempt {attempt} rejected: {reason}")
    raise Rejected(f"{label}: no valid reply after 2 attempts: {reason}")
