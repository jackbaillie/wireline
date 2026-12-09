"""One wiki update: write-ups for new items -> topic pages -> dossiers -> index -> search mirror.

``run_update`` is the whole step (``scripts/wiki_update.py`` runs it). Every page change is
applied at once; there is no approval queue. Hand edits are protected as ``wiki_layout``
describes. Model calls are bounded per run by the ``WIKI_*`` caps; a step with nothing new makes
no call. The ledger (``wiki.json`` in the state directory) is saved after each step, so a crash
never repeats finished work.
"""
from __future__ import annotations

import fcntl
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from . import llm_backend
from . import wiki_layout as wl
from .focus import FocusRegistry
from .library_sync import SyncResult, sync_wiki
from .store import ItemStore
from .wiki_dossiers import DEFAULT_MAX_DOSSIERS, DEFAULT_PER_DOSSIER, DossierResult, run_dossiers
from .wiki_topics import DEFAULT_MAX_SUMMARIES, Ledger, TopicResult, curate, write_index
from .wiki_writeups import DEFAULT_CAP, DEFAULT_FLOOR, WriteupResult, run_writeups


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    root: Path
    state_path: Path
    enabled: bool = True
    max_items: int = DEFAULT_CAP
    item_floor: float = DEFAULT_FLOOR
    max_summaries: int = DEFAULT_MAX_SUMMARIES
    max_dossiers: int = DEFAULT_MAX_DOSSIERS
    per_dossier: int = DEFAULT_PER_DOSSIER
    git_commit: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            root=wl.wiki_dir(),
            state_path=wl.default_state_path(),
            enabled=os.getenv("WIKI_ENABLED", "1").strip() != "0",
            max_items=_int("WIKI_MAX_ITEMS", DEFAULT_CAP),
            item_floor=_float("WIKI_ITEM_FLOOR", DEFAULT_FLOOR),
            max_summaries=_int("WIKI_MAX_SUMMARIES", DEFAULT_MAX_SUMMARIES),
            max_dossiers=_int("WIKI_MAX_DOSSIERS", DEFAULT_MAX_DOSSIERS),
            per_dossier=_int("WIKI_DOSSIER_SOURCES", DEFAULT_PER_DOSSIER),
            git_commit=os.getenv("WIKI_GIT_COMMIT", "0").strip() == "1",
        )


@dataclass
class UpdateResult:
    writeups: WriteupResult = field(default_factory=WriteupResult)
    topics: TopicResult = field(default_factory=TopicResult)
    dossiers: DossierResult = field(default_factory=DossierResult)
    sync: SyncResult = field(default_factory=SyncResult)
    written: list[Path] = field(default_factory=list)
    commit: str = ""  # "" = committed or not asked; else why it did not commit
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return self.writeups.calls + self.topics.calls + self.dossiers.calls

    def summary(self) -> str:
        return (f"{self.calls} model call(s); {len(self.writeups.written)} write-up(s); "
                f"filed {self.topics.filed} onto pages, {self.topics.loose} loose; "
                f"{len(self.topics.pages_created)} new page(s); "
                f"{len(self.topics.summarized)} summary(ies)"
                + (f" ({self.topics.summaries_deferred} deferred)" if self.topics.summaries_deferred else "")
                + f"; {len(self.dossiers.updated) + len(self.dossiers.evidence_only)} dossier(s); "
                f"{len(self.written)} file(s) written; mirror {self.sync.seen} page(s) "
                f"(+{self.sync.added} -{self.sync.deleted})")


@contextmanager
def update_lock(state_path: Path) -> Iterator[None]:
    """One wiki update at a time; a second one exits instead of waiting."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path.with_name(state_path.name + ".lock"), "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another wiki update is running") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_update(store: ItemStore, settings: Settings, *, registry: FocusRegistry,
               call: wl.Call = llm_backend.complete, today: Optional[str] = None,
               run: Callable[..., Any] = subprocess.run, log: wl.Log = print) -> UpdateResult:
    result = UpdateResult()
    root = settings.root
    state = wl.load_state(settings.state_path)
    guard = wl.PageGuard(root, state)
    readme = wl.ensure_readme(root)
    if readme:
        result.written.append(readme)

    result.writeups = run_writeups(store, root, state, guard, call=call, registry=registry,
                                   cap=settings.max_items, floor=settings.item_floor, log=log)
    result.written += [root / rel for rel in result.writeups.written]
    result.failures += result.writeups.failures
    wl.save_state(settings.state_path, state)

    snapshot = Ledger.of(state).snapshot()
    try:
        wiki, result.topics = curate(root, state, guard, call=call,
                                     max_summaries=settings.max_summaries, log=log)
    except ValueError as exc:  # two pages share a slug: links and writes would be ambiguous
        result.failures.append(f"topic pages skipped: {exc}")
    else:
        written, refused = wiki.write(guard)
        result.written += written
        if refused:
            Ledger.of(state).rollback(snapshot, refused)
            result.warnings += [f"page {slug!r} changed during the run; left as is" for slug in refused]
        result.failures += result.topics.failures
        result.warnings += result.topics.warnings
        result.warnings += [f"page {slug!r} was edited by hand; now summary: manual"
                            for slug in result.topics.marked_manual]
        wl.save_state(settings.state_path, state)

    result.dossiers = run_dossiers(root, state, guard, registry=registry, call=call,
                                   max_dossiers=settings.max_dossiers,
                                   per_dossier=settings.per_dossier, today=today, log=log)
    result.written += result.dossiers.written
    result.failures += result.dossiers.failures
    result.warnings += result.dossiers.warnings

    index = write_index(root, guard)
    if index:
        result.written.append(index)
    wl.save_state(settings.state_path, state)

    result.sync = sync_wiki(store, root)
    if settings.git_commit and result.written:
        message = (f"wiki: {len(result.writeups.written)} write-up(s), "
                   f"{len(result.topics.pages_created)} new topic page(s)")
        result.commit = wl.commit(root, result.written, message, run=run)
        if result.commit:
            result.warnings.append(f"not committed: {result.commit}")
    return result
