"""Bridge from the Centre UI to the shared Wireline intelligence modules.

The pipeline's ``src`` is imported directly so the UI reuses its store and classifiers instead of
copying contracts. Every request gets a fresh store connection: Waitress is multi-threaded and
SQLite connections must not cross threads.
"""
from __future__ import annotations

import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Iterator

from .config import Config

_wired = False
# (projects_root, hosts config) -> (monotonic time, error-free discovery). One SSH round trip to
# a remote host costs ~0.7 s; callers that render on every click may reuse a recent answer.
_discovery_cache: dict[tuple[Path, Path], tuple[float, Any]] = {}


def _wire(intel_src: Path) -> None:
    global _wired
    if not _wired:
        path = str(intel_src)
        if path not in sys.path:
            sys.path.insert(0, path)
        _wired = True


@contextmanager
def intel_store(config: Config, *, write: bool = False) -> Iterator["object"]:
    """A per-request `intel.store.ItemStore`. Read-only unless ``write`` (POST actions): a page
    view never creates the store, runs the schema or takes a write lock. A missing store reads
    as an empty in-memory one, so pages render their empty state."""
    _wire(config.intel_src)
    from intel.store import ItemStore

    if write:
        store = ItemStore(config.intel_db)
    elif Path(config.intel_db).exists():
        store = ItemStore(config.intel_db, read_only=True)
    else:
        store = ItemStore(":memory:")
    try:
        yield store
    finally:
        store.close()


@contextmanager
def knowledge_store(config: Config) -> Iterator["object"]:
    """The pipeline's read-only MCP query facade (`intel.mcp_server.IntelKnowledgeStore`), pointed
    at this config's store and project files, so Projects shows what agents get over MCP. A
    missing store opens an empty in-memory one: project lists and local checkouts still read."""
    _wire(config.intel_src)
    from intel.mcp_server import IntelKnowledgeStore

    db = config.intel_db if Path(config.intel_db).exists() else ":memory:"
    store = IntelKnowledgeStore(
        db,
        projects_map=config.projects_map_path,
        project_hosts=config.project_hosts_config,
        projects_root=config.projects_root,
    )
    try:
        yield store
    finally:
        store.close()


def wiki_layout(config: Config):
    """The pipeline's `intel.wiki_layout` module: wiki folder layout and frontmatter parsing."""
    _wire(config.intel_src)
    return importlib.import_module("intel.wiki_layout")


def collection_definitions(config: Config) -> list[dict]:
    """The pipeline's thematic collection definitions (``configs/collections.json``).

    Read through the pipeline's own vocabulary (``intel.vocabulary.COLLECTIONS``) so the
    slug/title/description text the classifier writes against is the text the shelf shows — never
    a UI-side copy. A missing module or unreadable config degrades to no definitions: the rail
    then falls back to bare slugs from the store.
    """
    _wire(config.intel_src)
    try:
        from intel.vocabulary import COLLECTIONS
        return [dict(definition) for definition in COLLECTIONS]
    except (ImportError, ValueError):
        return []


def sources_config_error(config: Config, body: str) -> str:
    """Why ``body`` is not a usable ``configs/sources.json`` ("" when it is), judged by the
    pipeline's own ``intel.sources.normalize_config`` so a typo cannot take collection down."""
    _wire(config.intel_src)
    from intel.sources import SourcesConfigError, normalize_config

    try:
        raw = json.loads(body)
    except ValueError:
        return "must be valid JSON"
    try:
        normalize_config(raw)
    except SourcesConfigError as exc:
        return f"is invalid ({exc})"
    return ""


# --- code-owned model prompts (read-only Config section) ----------------------------------------

def _constant(module: str, name: str) -> Callable[[], str]:
    def load() -> str:
        value = getattr(importlib.import_module(module), name)
        if not isinstance(value, str):
            raise TypeError(f"{module}.{name} is {type(value).__name__}, not text")
        return value
    return load


# (id, group, title, source, when-used caption, loader) in the order a reader meets them. Every
# prompt goes out through the pipeline's configured LLM backend (``intel.llm_backend``).
CODE_PROMPTS: tuple[tuple[str, str, str, str, str, Callable[[], str]], ...] = (
    ("house-voice", "Shared", "House voice", "intel.voice.HOUSE_VOICE",
     "appended to source summaries (not extractions) and the batch triage",
     _constant("intel.voice", "HOUSE_VOICE")),
    ("save-depth", "Source briefs", "Save depth", "intel.brief_engine.SAVE_DEPTH_INSTRUCTIONS",
     "decision mode only, for deliberate saves (X bookmarks, YouTube playlist saves): one-liner vs full depth",
     _constant("intel.brief_engine", "SAVE_DEPTH_INSTRUCTIONS")),
    ("filing", "Source briefs", "Research filing", "intel.brief_engine.FILING_INSTRUCTIONS",
     "added for deliberate saves in both decision and extraction modes: the Research filing contract",
     _constant("intel.brief_engine", "FILING_INSTRUCTIONS")),
    ("brief", "Source briefs", "Brief, decision rule and routing",
     "intel.brief_engine.BRIEF_INSTRUCTIONS",
     "only when SOURCE_DECISIONS_ENABLED=1: Decision rule, routing contract and result JSON",
     _constant("intel.brief_engine", "BRIEF_INSTRUCTIONS")),
    ("source-summary", "Source briefs", "Source summary (Focus mode)",
     "intel.brief_engine.SUMMARY_INSTRUCTIONS",
     "only when SOURCE_DECISIONS_ENABLED=0, for feed posts: summary of the post and its linked page, "
     "plus a reader verdict (proposal/worth_knowing/ignore, project, show_me, lead) for batch triage",
     _constant("intel.brief_engine", "SUMMARY_INSTRUCTIONS")),
    ("source-extraction", "Source briefs", "Source extraction (Focus mode)",
     "intel.brief_engine.EXTRACTION_INSTRUCTIONS",
     "only when SOURCE_DECISIONS_ENABLED=0, for saves and kept references: methods, steps, prompts "
     "and numbers close to verbatim; replaces save depth; reader verdict for batch triage",
     _constant("intel.brief_engine", "EXTRACTION_INSTRUCTIONS")),
    ("batch-triage", "Batch triage", "Personal feed triage", "intel.triage._TASK",
     "scheduled batch review using about-me.md: urgent alerts, project-review proposals, worth "
     "knowing and ignore",
     _constant("intel.triage", "_TASK")),
)


def code_prompts(config: Config) -> list[dict]:
    """Every code-owned prompt above, rendered read-only. Each entry degrades on its own: any
    import or render failure becomes that entry's ``error`` and never reaches the request."""
    _wire(config.intel_src)
    prompts = []
    for prompt_id, group, title, source, caption, load in CODE_PROMPTS:
        try:
            body, error = load(), None
        except Exception as exc:  # a broken intel module must not 500 the Config page
            body, error = "", f"{type(exc).__name__}: {exc}"
        prompts.append({
            "id": prompt_id, "group": group, "title": title, "source": source,
            "caption": caption, "body": body, "size": len(body.encode("utf-8")), "error": error,
        })
    return prompts


# --- project routing (Projects page, manual send-to-project pickers) ----------------------------

def active_project_map(config: Config) -> dict[str, str]:
    """The exact ``{name: description}`` map the pipeline routes to (its own loader)."""
    _wire(config.intel_src)
    from intel.brief_engine import load_project_map

    return load_project_map(config.projects_map_path)


def active_project_targets(config: Config, *, max_age: float = 0.0):
    """Host-aware delivery targets for ACTIVE routing-map projects only, as a
    ``project_delivery.ProjectDiscovery`` (targets + per-host errors).

    The same intersection ``brief_engine.project_routing`` offers the pipeline — active map keys
    that discovery resolved to one canonical host. The routing map is read fresh on every call,
    so an edited map is offered on the next request without a restart. Host discovery is fresh
    too unless ``max_age`` (seconds) allows reusing an error-free discovery that recent; a
    discovery that reported any host error is never reused. Parked, excluded and unknown repos
    never appear; an unreachable host drops only its own projects and reports why.
    """
    _wire(config.intel_src)
    from intel.brief_engine import load_project_map
    from intel.project_delivery import ProjectDiscovery, discover_project_targets

    active = load_project_map(config.projects_map_path)
    if not active:  # nothing routable: skip the SSH round trip, as the pipeline does
        return ProjectDiscovery((), {})
    key = (Path(config.projects_root), Path(config.project_hosts_config))
    cached = _discovery_cache.get(key)
    if max_age > 0 and cached is not None and monotonic() - cached[0] < max_age:
        discovery = cached[1]
    else:
        discovery = discover_project_targets(
            config.projects_root, config_path=config.project_hosts_config
        )
        if discovery.errors:
            _discovery_cache.pop(key, None)
        else:
            _discovery_cache[key] = (monotonic(), discovery)
    return ProjectDiscovery(
        tuple(target for target in discovery.targets if target.name in active),
        discovery.errors,
    )


def run_calibration_review(config: Config, *, sample: int = 25) -> str:
    """Blocking scorer calibration review over the intel store (slow: one LLM call).

    Samples recently-scored items and asks the model to critique the cheap scorer's calibration
    and suggest profile/prompt fixes. Advisory only: it never changes scores or writes
    ``profile.md``. Callers run this off the request thread (it can take a while).
    """
    _wire(config.intel_src)
    from intel.scorer import calibration_review
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    try:
        return calibration_review(store, sample=sample)
    finally:
        store.close()
