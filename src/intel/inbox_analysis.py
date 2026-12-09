"""Source selection and Inbox-result orchestration.

The module selects item-tagged project-priority ambient sources plus every deliberate save, runs one
model analysis per selected item (``intel.llm_backend``; one per story for X bookmarks), and
commits each successful brief with its zero-or-more result decisions.
"""

from __future__ import annotations

import fcntl
import functools
import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from . import selection
from . import filing as filings
from .bookmark_proposals import DEFERRED_REASON, defer_bookmark_proposals
from .brief_engine import (
    EXTRACTION_KINDS,
    KEPT_REFERENCE_ADMISSION,
    SAVE_KINDS,
    _LANE_WEBHOOK,
    BriefResult,
    ambient_source_articles,
    format_brief_embed,
    list_projects,
    run_brief,
    select_to_analyse,
    source_decisions_enabled,
)
from .enrich.x_enrich import fetch_article
from .schema import IntelItem, model_input_allowed
from .project_delivery import ProjectTarget, target_by_key, target_for_project
from . import llm_backend
from .store import ItemStore


def _analysis_scope(
    items: list[IntelItem], *, window_hours: Optional[int] = None
) -> list[IntelItem]:
    """Model-eligible saves at any age, plus ambient items first seen inside the window.

    With no window configured (``SELECTION_WINDOW_HOURS=0``) ambient items have no age limit.
    """
    hours = selection_window_hours() if window_hours is None else _window_hours(window_hours)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours) if hours else None
    return [
        item for item in items
        if model_input_allowed(item.source, item.source_kind)
        and (item.source_kind in SAVE_KINDS or cutoff is None or _within_window(item, cutoff))
    ]


def _fenced_sources() -> set[str]:
    """Source families excluded from deep-read candidacy (INBOX_ANALYSIS_EXCLUDE_SOURCES).

    Retiring a lane only stops NEW fetching — its old rows would keep re-entering candidacy every
    run forever, taking prompt slots. Matching is on the source family (text before ':'), so
    'x-following' fences the whole lane. Deliberate saves are NEVER fenced — a save is analysed
    because the operator saved it, regardless of which lane carried it.
    """
    raw = os.getenv("INBOX_ANALYSIS_EXCLUDE_SOURCES", "x-following")
    return {s.strip() for s in raw.split(",") if s.strip()}


def _fence(items: list[IntelItem], fenced: set[str]) -> list[IntelItem]:
    """Drop fenced-source items, save-kinds exempt."""
    if not fenced:
        return items
    return [
        it
        for it in items
        if it.source_kind in SAVE_KINDS or (it.source or "").split(":")[0] not in fenced
    ]


def _as_utc(value: object) -> Optional[datetime]:
    """Best-effort UTC datetime from a store timestamp; None when it is missing or unparseable.

    Accepts a real ``datetime`` (what ``IntelItem.from_dict`` normally yields) as well as the two
    string shapes this store has carried: ISO 'T' and the SQLite space-separated form. A naive
    value is read as UTC, which is what every writer here produces.
    """
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, str) and value.strip():
        try:
            stamp = datetime.fromisoformat(value.strip().replace(" ", "T", 1))
        except ValueError:
            return None
    else:
        return None
    return (
        stamp.replace(tzinfo=timezone.utc)
        if stamp.tzinfo is None
        else stamp.astimezone(timezone.utc)
    )


def _within_window(item: IntelItem, cutoff: datetime) -> bool:
    """Is a SCORED candidate recent enough for deep-read candidacy? (Saves never reach this.)

    Keyed on FIRST SIGHT — ``first_seen_at``, written once by ``store.upsert_item`` and never
    updated. The other stamps are wrong for the question "is this new to me":

    * ``published_at`` excludes a paper published last week and discovered an hour ago, which is
      exactly the item a daily feed scan exists to surface.
    * ``captured_at`` is OVERWRITTEN on every re-fetch (it can move days after first sight), so a
      re-fetched item looks new forever and the
      window silently re-admits stale material instead of ageing it out.

    An item with no usable stamp is INCLUDED — fail-open on purpose, and a NULL (rows written before
    the column existed) must never read as "infinitely old and therefore silently excluded": a
    timestamp change must not starve the deep-read stage, and an over-wide pool is the failure we
    already know how to see (the prompt-budget warning) rather than one that looks like a quiet day.
    """
    stamp = _as_utc(item.first_seen_at)
    return stamp is None or stamp >= cutoff


def _relevance(item: IntelItem) -> float:
    """The cheap scoring model's score every ordering here runs on (``relevance`` as a fallback key)."""
    return float(
        item.scores.get("relevance_to_me", item.scores.get("relevance", 0.0)) or 0.0
    )


#: ``SELECTION_WINDOW_HOURS`` when unset: feed candidates must be first seen in the last day.
WINDOW_HOURS_DEFAULT = 24


def _window_hours(value: object) -> int:
    """Hours of SCORED candidacy. Same defensive parse as SELECTION_CEILING: 0/garbage = off,
    because a typo in a knob must never silently empty the deep-read pool."""
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def selection_window_hours() -> int:
    """``SELECTION_WINDOW_HOURS`` read at call time: unset = ``WINDOW_HOURS_DEFAULT``, 0 = off."""
    return _window_hours(os.getenv("SELECTION_WINDOW_HOURS", str(WINDOW_HOURS_DEFAULT)))


def _env_int(name: str, default: int) -> int:
    """An int knob read at CALL time (``.env`` loads after import), tolerating a bad value.

    Same rule as ``SELECTION_CEILING``/``_window_hours``: a typo degrades to the documented
    default, never to a silent behaviour change.
    """
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    """A float knob read at CALL time, tolerating a bad value (see ``_env_int``)."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def feed_summaries_enabled() -> bool:
    """True unless ``FEED_SUMMARIES_ENABLED=0``: feed items get listwise selection and briefs.

    Off, a run briefs only saves and kept references (the extraction
    pool) and makes no selection call; batch triage reads feed items' own text instead.
    """
    return os.getenv("FEED_SUMMARIES_ENABLED", "1").strip() != "0"


def briefs_enabled() -> bool:
    """True unless ``BRIEFS_ENABLED=0``: the analysis stage reads and briefs the selected items."""
    return os.getenv("BRIEFS_ENABLED", "1").strip() != "0"


# An item whose brief reply cannot be used is picked again on later runs up to
# ``BRIEF_MAX_ATTEMPTS`` times, then no longer, so one bad item does not take a brief slot and a
# call every run. The count lives in enrichment, as condense's does. A failed call (outage,
# rejected key, rate limit) is not the item's doing and does not count.
BRIEF_ATTEMPTS_KEY = "brief_attempts"
DEFAULT_BRIEF_MAX_ATTEMPTS = 3


def brief_max_attempts() -> int:
    """``BRIEF_MAX_ATTEMPTS`` (0 = unlimited), default 3."""
    try:
        return int(os.getenv("BRIEF_MAX_ATTEMPTS", "") or DEFAULT_BRIEF_MAX_ATTEMPTS)
    except ValueError:
        return DEFAULT_BRIEF_MAX_ATTEMPTS


def _selection_state(store: ItemStore) -> tuple[dict, int]:
    """``store.inbox_analysis_state()`` plus every unanalysed item whose brief attempts are used
    up, so no selection path picks it again; and how many those are."""
    state = store.inbox_analysis_state()
    limit = brief_max_attempts()
    if limit <= 0:
        return state, 0
    exhausted = store.item_ids_with_attempts(BRIEF_ATTEMPTS_KEY, limit) - state.keys()
    for item_id in exhausted:
        state[item_id] = {"status": "given-up", "result_ids": [], "no_result_reason": ""}
    return state, len(exhausted)


def _count_brief_failure(store: ItemStore, item_id: str) -> None:
    item = store.get_item(item_id)
    if item is None:
        return
    try:
        attempts = int(item.enrichment.get(BRIEF_ATTEMPTS_KEY) or 0)
    except (TypeError, ValueError):
        attempts = 0
    item.enrichment[BRIEF_ATTEMPTS_KEY] = attempts + 1
    store.upsert_item(item)


def selection_enabled() -> bool:
    """True unless ``SELECTION_ENABLED=0``: a model pass picks which survivors get a brief.

    Off, or when that pass fails, the plain top-scored cutoff (``select_to_analyse``) picks them.
    """
    return os.getenv("SELECTION_ENABLED", "1").strip() != "0"


def queue_judgement_enabled() -> bool:
    """True unless ``SELECTION_TOURNAMENT=0``: model selection judges the queue in batches.

    ``0`` uses the single listwise pass (``selection.run_selection``) instead.
    """
    return os.getenv("SELECTION_TOURNAMENT", "1").strip() != "0"


#: Learned dismiss preferences: gitignored, written by the dashboard's dismiss-with-comment
#: feedback, and already read by the cheap scorer. Module-relative so a runner's cwd cannot
#: silently blank it.
_PREFERENCES_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "preferences-learned.md"
)


def _learned_preferences(path: Optional[Path] = None) -> str:
    """The operator's learned dismiss preferences, ``''`` when the file is absent or unreadable.

    Without it, selection would keep picking shapes the operator had
    explicitly dismissed. The file is gitignored, so ABSENT is a normal state — never an error.
    The default is resolved at CALL time so the path stays overridable.
    """
    try:
        return (path or _PREFERENCES_PATH).read_text(encoding="utf-8")
    except OSError:
        return ""


def _build_pool(
    store: ItemStore,
    state: dict,
    *,
    floor: float,
    kinds=None,
    exclude_kinds=None,
    fenced=None,
    window_hours=None,
) -> tuple[list[IntelItem], list[IntelItem], int, list[IntelItem]]:
    """``build_candidate_pool`` plus what the age window cost: ``(candidates, saves, hours, aged_out)``.

    The public wrapper below is the contract; this fuller-arity variant exists only so the selection
    pass can report — and now USE — what the window dropped without building the pool twice.
    ``aged_out`` holds ambient items that would have been candidates but for the window: same
    filters (unbriefed, unfenced, in-kinds, non-save) and same junk ``floor``, only too old. It is
    the backlog drip's input, which is why it is the items and not just a count.
    """
    fence = set(fenced) if fenced is not None else _fenced_sources()
    hours = selection_window_hours() if window_hours is None else _window_hours(window_hours)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours) if hours else None

    saves: list[IntelItem] = []
    candidates: list[IntelItem] = []
    aged_out: list[IntelItem] = []
    # Selection deliberately sees the WHOLE store's unread survivors, not the runner's fetch
    # window — comparative choice needs the full field. That is also why the age window exists:
    # unbounded, a scored candidate never ages out and the pool only grows until the prompt
    # byte-cap silently hides most of it.
    for item in _fence(store.list_items(limit=store.count_items(), for_model=True), fence):
        if not model_input_allowed(item.source, item.source_kind):
            continue
        if item.id in state:
            continue
        if kinds is not None and item.source_kind not in kinds:
            continue
        if exclude_kinds and item.source_kind in exclude_kinds:
            continue
        if item.source_kind in SAVE_KINDS:
            saves.append(item)
            continue  # a deliberate save is never aged out: an old bookmark is still a save
        if cutoff is not None and not _within_window(item, cutoff):
            if _relevance(item) >= floor:
                aged_out.append(item)  # junk is junk at any age, so the floor applies here too
            continue
        if _relevance(item) >= floor:
            candidates.append(item)

    saves.sort(key=_relevance, reverse=True)
    candidates.sort(key=_relevance, reverse=True)
    return candidates, saves, hours, aged_out


def build_candidate_pool(
    store: ItemStore,
    state: dict,
    *,
    floor: float,
    kinds: Optional[set[str]] = None,
    exclude_kinds: Optional[set[str]] = None,
    fenced: Optional[list[str]] = None,
    window_hours: Optional[int] = None,
) -> tuple[list[IntelItem], list[IntelItem]]:
    """Return ``(candidates, saves)``: exactly the pool the selection pass sees, each sorted by
    relevance descending.

    ``state`` comes from SQLite (already-analysed ids are out); fenced source families never
    enter. Ambient items need first sight inside the window (no window = no age limit), whatever
    their topic. Deliberate saves remain topic- and age-agnostic.
    ``fenced=None`` reads ``INBOX_ANALYSIS_EXCLUDE_SOURCES`` and ``window_hours=None`` reads
    ``SELECTION_WINDOW_HOURS``, so the default call reproduces a live run. Read-only: a reviewer can
    build the real pool without running an analysis.
    """
    candidates, saves, _hours, _aged_out = _build_pool(
        store,
        state,
        floor=floor,
        kinds=kinds,
        exclude_kinds=exclude_kinds,
        fenced=fenced,
        window_hours=window_hours,
    )
    return candidates, saves


def _admit(store: ItemStore, item: IntelItem, entry: dict) -> IntelItem:
    """Record on the item WHY it earned a deep read, persist it, and hand it back.

    Every admitted item carries a ``provenance['selection']`` entry — a judged pick's
    rank/tags/why, or the admission that bypassed judgement entirely — so the reason an item was
    briefed is always recoverable from the store, never only from a log line that scrolled away.
    """
    item.provenance["selection"] = entry
    store.upsert_item(item)
    return item


#: Lanes whose backlog may be resurrected by the drip: only EVERGREEN material. Stale chatter
#: (lists, feeds, forums, chat channels) is dead, but a repo or a tool is as useful a month late
#: as it was on the day.
BACKLOG_SOURCES_DEFAULT = "github"
BACKLOG_PER_RUN_DEFAULT = 20
BACKLOG_FLOOR_DEFAULT = 6.0


def _backlog_kinds() -> set[str]:
    """``source_kind``s eligible for the drip (SELECTION_BACKLOG_SOURCES, comma-separated).

    EMPTY means the drip is OFF: eligibility is explicit opt-in per lane, so clearing the knob can
    never accidentally resurrect a retired one.
    """
    raw = os.getenv("SELECTION_BACKLOG_SOURCES", BACKLOG_SOURCES_DEFAULT)
    return {s.strip() for s in raw.split(",") if s.strip()}


def _backlog_drip(aged_out: list[IntelItem], fenced: set[str]) -> list[IntelItem]:
    """Up to ``SELECTION_BACKLOG_PER_RUN`` pre-window items, highest score first (0 = off).

    The window necessarily strands everything older than itself, and an item does not stop being
    worth reading because it was discovered last month. This drains that stranded set at a fixed
    rate as a SEPARATE slice: it never enters the judgement, so the backlog cannot crowd out today's
    items and today's items cannot starve it.

    Three gates, all deliberate: ``_backlog_kinds`` (evergreen lanes only),
    ``SELECTION_BACKLOG_FLOOR`` (a stale item has to be clearly good to be worth resurrecting), and
    the ``INBOX_ANALYSIS_EXCLUDE_SOURCES`` fence. The fence is applied HERE, not merely inherited
    from ``_build_pool``, because this is the one path where an unfenced item would look like a
    feature: a retired lane is fenced precisely because its old rows would keep re-entering
    candidacy every run, and it can still hold a large high-scoring backlog.
    """
    per_run = _env_int("SELECTION_BACKLOG_PER_RUN", BACKLOG_PER_RUN_DEFAULT)
    kinds = _backlog_kinds()
    if per_run <= 0 or not kinds:
        return []
    backlog_floor = _env_float("SELECTION_BACKLOG_FLOOR", BACKLOG_FLOOR_DEFAULT)
    eligible = [
        it
        for it in _fence(aged_out, fenced)
        if model_input_allowed(it.source, it.source_kind)
        and it.source_kind in kinds and _relevance(it) >= backlog_floor
    ]
    eligible.sort(key=_relevance, reverse=True)
    return eligible[:per_run]


def auto_brief_floor() -> float:
    """The resolved "always briefed, never vetoed" score.

    Public so the production path and ``scripts/selection_review.py`` read the SAME floor. A review
    tool that quietly disagrees with the pipeline it is auditing is worse than no review tool: a
    threshold invented in the tool rather than shared makes its reports misleading.
    """
    return _env_float("SELECTION_AUTO_BRIEF_FLOOR", selection.AUTO_BRIEF_FLOOR_DEFAULT)


def _queue_slices(
    candidates: list[IntelItem],
    aged_out: list[IntelItem],
    *,
    fenced: set[str],
) -> tuple[list[IntelItem], list[IntelItem], list[IntelItem], float]:
    """Split queue mode into automatic, model-judged, and backlog admissions."""
    floor = auto_brief_floor()
    automatic = [item for item in candidates if _relevance(item) >= floor]
    judged = [item for item in candidates if _relevance(item) < floor]
    return automatic, judged, _backlog_drip(aged_out, fenced), floor


#: Focus-mode extraction window when ``SELECTION_WINDOW_HOURS`` is off: one day, so an unset knob
#: never opens the whole save archive.
EXTRACTION_WINDOW_HOURS_DEFAULT = 24


def _extraction_pool(
    store: ItemStore,
    state: dict,
    *,
    kinds: Optional[Iterable[str]],
    exclude_kinds: Optional[Iterable[str]],
) -> tuple[list[IntelItem], list[IntelItem], dict]:
    """Focus mode's outright admissions: ``(sources, kept_references, remaining_state)``.

    With ``SOURCE_DECISIONS_ENABLED=0`` every source that gets an extraction is analysed, never
    judged, capped or left to the backlog drip: every unanalysed deliberate save (any age, as in
    selection mode) and every reference kept inside the window. Explicit
    ``kinds`` filters still apply. ``remaining_state`` marks these ids as taken so the
    unchanged feed selection never sees them. Read-only.
    """
    hours = selection_window_hours() or EXTRACTION_WINDOW_HOURS_DEFAULT
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    wanted = None if kinds is None else set(kinds)
    excluded = set(exclude_kinds or ())
    limit = store.count_items()

    def eligible(item: IntelItem) -> bool:
        return (
            item.id not in state
            and model_input_allowed(item.source, item.source_kind)
            and (wanted is None or item.source_kind in wanted)
            and item.source_kind not in excluded
        )

    saves = [
        item
        for kind in EXTRACTION_KINDS
        for item in store.list_items(source_kind=kind, limit=limit, for_model=True)
        if eligible(item)
    ]
    selected_ids = {item.id for item in saves}
    references: list[IntelItem] = []
    for row in store.list_reference(limit=limit, for_model=True):
        item = row["item"]
        stamp = _as_utc(row["reference_at"])
        if (
            item.id not in selected_ids
            and stamp is not None
            and stamp >= cutoff
            and eligible(item)
        ):
            references.append(item)
    saves.sort(key=_relevance, reverse=True)
    sources = saves
    remaining = {
        **state,
        **{item.id: {"status": "focus-extraction"} for item in (*sources, *references)},
    }
    return sources, references, remaining


def preview_brief_selection(
    store: ItemStore,
    *,
    cap: int = 20,
    floor: float = 2.0,
    kinds: Optional[tuple[str, ...]] = None,
    exclude_kinds: Optional[tuple[str, ...]] = None,
) -> dict[str, object]:
    """Build a read-only, model-free preview from the live selection rules.

    With selection disabled, ``picks`` is the exact top-scored cutoff. With either model selection
    mode enabled, the final count is unknown: the return value separates deterministic admissions
    from the candidates that the model would judge. In Focus mode ``extractions`` lists the
    outright admissions of ``_extraction_pool``; the other keys describe the feed selection
    around them.
    """
    state, _given_up = _selection_state(store)
    fenced = _fenced_sources()
    extractions: list[IntelItem] = []
    if not source_decisions_enabled() or not feed_summaries_enabled():
        sources, references, state = _extraction_pool(
            store, state, kinds=kinds, exclude_kinds=exclude_kinds
        )
        extractions = sources + references
    if not feed_summaries_enabled():
        return {
            "mode": "extractions",
            "exact": True,
            "final_count": len(extractions),
            "extractions": extractions,
        }
    items = _analysis_scope(_fence(store.list_items(limit=4000, for_model=True), fenced))
    if not selection_enabled():
        picks = select_to_analyse(
            items,
            state,
            cap=cap,
            floor=floor,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
        )
        return {
            "mode": "top_scored",
            "exact": True,
            "final_count": len(extractions) + len(picks),
            "extractions": extractions,
            "picks": picks,
        }

    candidates, saves, window_hours, aged_out = _build_pool(
        store,
        state,
        floor=floor,
        kinds=kinds,
        exclude_kinds=exclude_kinds,
        fenced=list(fenced),
    )
    common: dict[str, object] = {
        "exact": False,
        "final_count": None,
        "extractions": extractions,
        "saves": saves,
        "window_hours": window_hours,
        "aged_out_count": len(aged_out),
    }
    if queue_judgement_enabled():
        automatic, judged, backlog, automatic_floor = _queue_slices(
            candidates,
            aged_out,
            fenced=fenced,
        )
        return {
            **common,
            "mode": "queue",
            "auto_floor": automatic,
            "auto_floor_value": automatic_floor,
            "backlog": backlog,
            "model_candidates": judged,
        }
    return {
        **common,
        "mode": "listwise",
        "model_candidates": candidates,
        "ceiling": max(0, _env_int("SELECTION_CEILING", 80)),
    }


def _judge_queue(
    store: ItemStore,
    candidates: list[IntelItem],
    aged_out: list[IntelItem],
    *,
    fenced: set[str],
    oneshot: Callable[..., tuple[bool, str, str]],
    log: Callable[[str], object],
) -> Optional[list[IntelItem]]:
    """The model judges a QUEUE: three slices, unioned, none eliminated.

    * At or above ``SELECTION_AUTO_BRIEF_FLOOR`` -> briefed OUTRIGHT. The cheap scoring
      model's score is trusted at the top of its own range and NO selection pass may veto it: an
      item the scorer is that certain about must not lose its slot because its chunk-mates were
      strong. It never reaches the selection call at all.
    * Below the floor -> ``selection.run_queue_judgement``, which judges each chunk INDEPENDENTLY
      on merit and returns the union. There is no ceiling and no quota: the count is however many
      are genuinely worth a deep read.
    * ``_backlog_drip`` -> a bounded evergreen slice from OUTSIDE the window.

    Returns ``None`` in exactly one case: the judgement failed AND no slice admitted anything, the
    only situation where the top-scored cutoff still beats briefing nothing. An EMPTY list is a real
    verdict — the model read the queue and wanted none of it — and must never be second-guessed by
    that fallback.
    """
    auto, queue, backlog, auto_floor = _queue_slices(
        candidates,
        aged_out,
        fenced=fenced,
    )
    at = datetime.now(timezone.utc).isoformat()

    admitted = [
        _admit(
            store,
            it,
            {
                "admitted": "auto-brief-floor",
                "score": _relevance(it),
                "floor": auto_floor,
                "at": at,
            },
        )
        for it in auto
    ]
    admitted += [
        _admit(
            store, it, {"admitted": "backlog-drip", "score": _relevance(it), "at": at}
        )
        for it in backlog
    ]

    try:
        outcome = selection.run_queue_judgement(
            queue,
            oneshot=functools.partial(oneshot, purpose="selection"),
            timeout=900,
            preferences=_learned_preferences(),
        )
    except Exception as exc:
        outcome = selection.SelectionResult(
            ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}"
        )
    if not outcome.ok:
        log(
            f"[selection] queue judgement failed: {outcome.error or 'unknown failure'}; "
            f"briefing the {len(admitted)} auto-admitted items"
        )
        return admitted or None
    if outcome.error:
        log(f"[selection] queue judgement degraded: {outcome.error}")

    judged = [
        _admit(
            store,
            item,
            {"rank": int(rank), "tags": list(tags), "why": str(why), "at": at},
        )
        for item, rank, tags, why in outcome.picks
    ]
    log(
        f"[selection] queue: {len(auto)} auto-briefed at >= {auto_floor:g}, "
        f"{len(judged)} of {len(queue)} judged worth a deep read, "
        f"{len(backlog)} dripped from the backlog"
    )
    return admitted + judged


def _select_brief_items(
    store: ItemStore,
    items: list[IntelItem],
    state: dict,
    *,
    cap: int,
    floor: float,
    kinds: Optional[tuple[str, ...]],
    exclude_kinds: Optional[tuple[str, ...]],
    oneshot: Callable[..., tuple[bool, str, str]],
    log: Callable[[str], object],
) -> list[IntelItem]:
    """Extractions (``_extraction_pool``), then the feed.

    The extraction pool is used in Focus mode or with ``FEED_SUMMARIES_ENABLED=0``; the latter
    skips the feed selection entirely. Kept references are stamped with their admission; that
    stamp is what makes ``brief_engine.wants_extraction`` give a non-save source the extraction
    prompt.
    """
    extracted: list[IntelItem] = []
    feed_summaries = feed_summaries_enabled()
    if not source_decisions_enabled() or not feed_summaries:
        sources, references, state = _extraction_pool(
            store,
            state,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
        )
        at = datetime.now(timezone.utc).isoformat()
        extracted = [
            it
            if it.source_kind in SAVE_KINDS
            else _admit(store, it, {"admitted": "focus-extraction", "at": at})
            for it in sources
        ] + [
            _admit(store, it, {"admitted": KEPT_REFERENCE_ADMISSION, "at": at})
            for it in references
        ]
        log(
            f"[selection] {len(extracted)} save/kept-reference extraction(s) "
            "admitted outright"
            + ("" if feed_summaries else "; FEED_SUMMARIES_ENABLED=0, no feed selection")
        )
    if not feed_summaries:
        return extracted
    taken = {it.id for it in extracted}
    feed = _select_feed_items(
        store,
        items,
        state,
        cap=cap,
        floor=floor,
        kinds=kinds,
        exclude_kinds=exclude_kinds,
        oneshot=oneshot,
        log=log,
    )
    return extracted + [it for it in feed if it.id not in taken]


def _select_feed_items(
    store: ItemStore,
    items: list[IntelItem],
    state: dict,
    *,
    cap: int,
    floor: float,
    kinds: Optional[tuple[str, ...]],
    exclude_kinds: Optional[tuple[str, ...]],
    oneshot: Callable[..., tuple[bool, str, str]],
    log: Callable[[str], object],
) -> list[IntelItem]:
    """Apply source-analysis scope and optional listwise selection, falling back to the top-scored cutoff."""
    fenced = _fenced_sources()
    items = _analysis_scope(_fence(items, fenced))

    def _top_scored() -> list[IntelItem]:
        return select_to_analyse(
            items,
            state,
            cap=cap,
            floor=floor,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
        )

    if not selection_enabled():
        return _top_scored()
    # The selection pool is the whole store's unread survivors, not the runner's fetch window.
    candidates, saves, window_hours, aged_out = _build_pool(
        store,
        state,
        floor=floor,
        kinds=kinds,
        exclude_kinds=exclude_kinds,
        fenced=list(fenced),
    )
    if window_hours:
        log(
            f"[selection] window {window_hours}h: {len(aged_out)} aged-out candidates left the "
            "fresh pool (the backlog drip's input)"
        )

    if queue_judgement_enabled():
        briefed = _judge_queue(
            store,
            candidates,
            aged_out,
            fenced=fenced,
            oneshot=oneshot,
            log=log,
        )
        return _top_scored() if briefed is None else saves + briefed

    try:
        ceiling = max(0, int(os.getenv("SELECTION_CEILING", "80")))
    except ValueError:
        ceiling = 80
    try:
        outcome = selection.run_selection(
            candidates,
            ceiling=ceiling,
            oneshot=functools.partial(oneshot, purpose="selection"),
            timeout=900,
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:200]}"
        log(f"[selection] fallback: {reason}; using the top {cap} by score")
        return _top_scored()
    if not outcome.ok:
        log(
            f"[selection] fallback: {outcome.error or 'unknown selection failure'}; "
            f"using the top {cap} by score"
        )
        return _top_scored()

    log(
        f"[selection] picked {len(outcome.picks)} of {len(candidates)} "
        f"(shown {outcome.shown}, ceiling {ceiling})"
    )
    if 0 < outcome.shown < len(candidates):
        log(
            f"[selection] ⚠ prompt byte-budget: only {outcome.shown} of {len(candidates)} "
            f"candidates fit the prompt budget; {len(candidates) - outcome.shown} lowest-scored "
            "were never seen by the model"
        )
    selected_at = datetime.now(timezone.utc).isoformat()
    selected = [
        _admit(
            store,
            item,
            {"rank": int(rank), "tags": list(tags), "why": str(why), "at": selected_at},
        )
        for item, rank, tags, why in outcome.picks
    ]
    return saves + selected


_CURATED_SOURCE_KINDS = {
    "x_list",
    "telegram",
    "rss",
    "github",
    "youtube",
}


def source_intent_for_kind(source_kind: str) -> str:
    """The intent vocabulary live ingestion assigns, keyed on the source kind alone."""
    if source_kind in SAVE_KINDS:
        return "saved_by_operator"
    if source_kind in _CURATED_SOURCE_KINDS:
        return "curated_feed"
    return "generic_feed"


def _source_intent(item: IntelItem) -> str:
    return source_intent_for_kind(item.source_kind)


ANALYSIS_LOCK_NAME = "inbox-analyze.lock"


@contextmanager
def analysis_lock(
    state_dir: Path, *, log: Callable[[str], object] = print
) -> Iterator[None]:
    """Exclusive lock held by each ``wireline-inbox-analyze`` run.

    A busy lock is waited for, never skipped, so a manual run and the scheduled run never drop
    work or write analyses concurrently.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    with open(state_dir / ANALYSIS_LOCK_NAME, "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("[inbox] another analysis run holds the lock; waiting for it to finish")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class StoryCall:
    """One brief call: ``item`` is the story primary, ``members`` the posts briefed with it."""

    item: IntelItem
    members: tuple[IntelItem, ...] = ()


def plan_story_calls(
    store: ItemStore, picks: list[IntelItem], state: dict
) -> tuple[list[StoryCall], list[tuple[str, str]]]:
    """Group picked X bookmarks by story; return ``(calls, folds)`` in pick order.

    Picks of one story that arrive together become ONE call whose primary is the story's oldest
    picked post. A pick whose story already has an analysed, unfolded member is a fold
    ``(member, primary)``: it shares that analysis without a new call. Other picks are one call
    each, as before.
    """
    if not any(pick.source_kind == "x_bookmark" for pick in picks):
        return [StoryCall(pick) for pick in picks], []
    stories = store.refresh_bookmark_stories()
    precedence = {item_id: index for index, item_id in enumerate(stories)}
    folded = store.story_folds()
    analysed_primary: dict[str, str] = {}
    for item_id, story_id in stories.items():
        entry = state.get(item_id) or {}
        if entry.get("status") == "analysed" and item_id not in folded:
            analysed_primary.setdefault(story_id, item_id)
    slots: list[object] = []
    groups: dict[str, list[IntelItem]] = {}
    folds: list[tuple[str, str]] = []
    for pick in picks:
        story_id = stories.get(pick.id) if pick.source_kind == "x_bookmark" else None
        if story_id is None:
            slots.append(StoryCall(pick))
        elif story_id in analysed_primary:
            folds.append((pick.id, analysed_primary[story_id]))
        else:
            if story_id not in groups:
                groups[story_id] = []
                slots.append(story_id)
            groups[story_id].append(pick)
    calls: list[StoryCall] = []
    for slot in slots:
        if isinstance(slot, StoryCall):
            calls.append(slot)
            continue
        ordered = sorted(groups[str(slot)], key=lambda item: precedence.get(item.id, 0))
        calls.append(StoryCall(ordered[0], tuple(ordered[1:])))
    return calls, folds


def stage_story_analysis(
    store: ItemStore,
    call: StoryCall,
    result: BriefResult,
    *,
    batch_id: str,
    rank: int,
) -> None:
    """Stage the primary's outcome and store the story's tags on the primary.

    Members receive the brief, tags and evidence links via ``store.fold_story_member`` once the
    primary's outcome is materialized.
    """
    item = call.item
    deferred = defer_bookmark_proposals(item.source_kind) and bool(result.results)
    store.stage_item_analysis(
        item.id,
        batch_id,
        rank,
        result.brief,
        [] if deferred else result.results,
        brief_kind="save" if item.source_kind in SAVE_KINDS else "brief",
        source_intent=_source_intent(item),
        no_result_reason=DEFERRED_REASON if deferred else result.no_result_reason,
        focus_areas=result.focus_areas if result.focus_classified else None,
        focus_lead=result.focus_lead,
        item_verdict=result.item_verdict,
    )
    if item.source_kind in SAVE_KINDS:
        store.set_item_tags(item.id, result.tags)


def _deliver_automatic_routes(
    store: ItemStore,
    targets: list[ProjectTarget],
    *,
    send: Callable,
    log: Callable[[str], object],
) -> tuple[int, int]:
    """Deliver unresolved routes only while they remain in project-routing scope.

    Routing scope is any current decision across all Active Inbox domains. Rechecking
    immediately before routing closes the recovery/archive race without duplicating domain
    policy here.
    """
    delivered = 0
    failed = 0
    for route in store.list_automatic_project_routes():
        result_id = str(route["result_id"])
        if not store.is_project_routable_result(result_id):
            log(f"[inbox] {result_id}: automatic candidate skipped outside routing scope")
            continue
        destination = str(route["suggested_destination"])
        target = target_for_project(targets, destination)
        if target is None:
            error = f"no discovered target for {destination}"
            action = store.request_inbox_action(
                result_id,
                "send_candidate",
                destination=f"unresolved:{destination}",
                actor="classifier",
            )
            if action.id is None:
                raise RuntimeError("persisted automatic failure has no action id")
            store.transition_inbox_action(
                action.id,
                state="failed",
                actor="classifier",
                error=error,
            )
            failed += 1
            log(f"[inbox] {result_id}: automatic candidate failed: {error}")
            continue
        outcome = send(store, result_id, target=target, actor="classifier")
        if outcome.ok:
            delivered += 1
            log(f"[inbox] {result_id}: {outcome.message}")
        else:
            failed += 1
            log(f"[inbox] {result_id}: automatic candidate failed: {outcome.message}")
    for route in store.list_refreshed_automatic_routes():
        result_id = str(route["result_id"])
        result = store.get_inbox_result(result_id)
        action = next((a for a in (result or {}).get("actions", [])
                       if a["id"] == route["action_id"]), None)
        # Refresh the selected send's exact host, never another same-name project's note.
        target = target_by_key(targets, action["destination"]) if action else None
        if target is None or not store.is_project_routable_result(result_id):
            continue
        outcome = send(store, result_id, target=target, actor="classifier", refresh_automatic=True)
        if outcome.ok:
            delivered += 1
            log(f"[inbox] {result_id}: refreshed automatic note: {outcome.message}")
        else:
            failed += 1
            log(f"[inbox] {result_id}: automatic refresh failed: {outcome.message}")
    return delivered, failed


def analyse_store(
    store: ItemStore,
    *,
    cap: int = 20,
    concurrency: int = 3,
    floor: float = 2.0,
    projects: Optional[list[str]] = None,
    kinds: Optional[tuple[str, ...]] = None,
    exclude_kinds: Optional[tuple[str, ...]] = None,
    save_brief_document: bool = False,
    post: Optional[Callable] = None,
    oneshot: Callable[..., tuple[bool, str, str]] = llm_backend.complete,
    fetch: Callable[..., Optional[dict]] = fetch_article,
    project_targets: Optional[list[ProjectTarget]] = None,
    log: Callable[[str], object] = print,
) -> dict:
    """Stage completed brief calls immediately, then consolidate them in pick order.

    Pending outcomes from interrupted older runs are consolidated before selection. A malformed
    model response makes no write. Save delivery and automatic routes run only after the
    corresponding outcome has been consolidated.
    """
    from .delivery import post_to_discord
    from .result_actions import send_project_candidate

    post = post or post_to_discord
    counters = {
        "analysed": 0,
        "results_created": 0,
        "evidence_attached": 0,
        "updates": 0,
        "no_result": 0,
        "automatic_candidates": 0,
        "automatic_failures": 0,
        "failed": 0,
        "filed": 0,
        "filed_failed": 0,
        "flagged": 0,
        "filing_missing": 0,
        "story_folded": 0,
        "given_up": 0,
    }
    last_error: Optional[str] = None
    briefed_saves: list[tuple[IntelItem, str]] = []
    save_entries: dict[str, list[tuple[IntelItem, str]]] = {}
    # story primary id -> member ids briefed in its call, folded once the primary materializes
    pending_folds: dict[str, tuple[str, ...]] = {}

    def note_failure(item_id: str, error: str) -> None:
        nonlocal last_error
        counters["failed"] += 1
        if last_error is None:
            last_error = error
        log(f"[inbox] {item_id}: {error}")

    def fold(member_id: str, primary_id: str) -> None:
        try:
            store.fold_story_member(member_id, primary_id)
        except Exception as exc:
            note_failure(
                member_id,
                f"story fold into {primary_id} failed: {type(exc).__name__}: {str(exc)[:240]}",
            )
            return
        counters["story_folded"] += 1
        log(f"[inbox] {member_id}: folded into story primary {primary_id} (no extra call)")

    def note_materialized(
        pending: dict[str, Any], recorded: dict[str, Any]
    ) -> None:
        counters["analysed"] += 1
        counters["results_created"] += int(recorded["created"])
        counters["evidence_attached"] += int(recorded["attached"])
        counters["updates"] += int(recorded["updates"])
        if pending["no_result_reason"]:
            counters["no_result"] += 1
        for member_id in pending_folds.pop(pending["item_id"], ()):
            fold(member_id, pending["item_id"])
        item = store.get_item(pending["item_id"])
        if item is None:
            raise KeyError(f"unknown materialized item: {pending['item_id']}")
        if item.source_kind not in SAVE_KINDS:
            return
        brief = str(pending["brief_md"])
        briefed_saves.append((item, brief))
        if save_brief_document:
            save_entries.setdefault(item.source_kind, []).append((item, brief))
            return
        result = BriefResult(
            ok=True,
            brief=brief,
            results=pending["drafts"],
            no_result_reason=pending["no_result_reason"],
        )
        _post_save_brief(item, result, post=post, log=log)

    def materialize(pending: dict) -> bool:
        try:
            recorded = store.materialize_pending_item_analysis(pending["item_id"])
            if recorded is None:
                raise RuntimeError("pending analysis disappeared before materialization")
            note_materialized(pending, recorded)
            return True
        except Exception as exc:
            note_failure(
                pending["item_id"],
                f"result persistence failed: {type(exc).__name__}: {str(exc)[:240]}",
            )
            return False

    recovery_blocked = False
    for pending in store.list_pending_item_analyses():
        if not materialize(pending):
            recovery_blocked = True
            break

    picks: list[IntelItem] = []
    if not recovery_blocked:
        state, counters["given_up"] = _selection_state(store)
        items = store.list_items(limit=4000, for_model=True)
        picks = _select_brief_items(
            store,
            items,
            state,
            cap=cap,
            floor=floor,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
            oneshot=oneshot,
            log=log,
        )
    if picks:
        if projects is None:
            # An explicit target list defines the host-aware vocabulary. Without one, callers
            # may still build briefs from local names; automatic delivery stays disabled.
            projects = (
                sorted({target.name for target in project_targets})
                if project_targets is not None
                else list_projects()
            )
        batch_id = (
            f"{datetime.now(timezone.utc).isoformat(timespec='microseconds')}:"
            f"{uuid.uuid4().hex}"
        )
        calls, folds = plan_story_calls(store, picks, state)
        for member_id, primary_id in folds:
            fold(member_id, primary_id)
        pending_folds.update(
            {call.item.id: tuple(m.id for m in call.members) for call in calls if call.members}
        )
        call_by_id = {call.item.id: call for call in calls}
        rank_by_id = {call.item.id: rank for rank, call in enumerate(calls)}
        analyses = _run_briefs(
            calls,
            concurrency=concurrency,
            oneshot=oneshot,
            projects=projects,
            fetch=fetch,
        )
        for item, result in analyses:
            if result.photos:
                log(f"[inbox] photos for {item.id}: {result.photos}")
            if not result.ok:
                counters["failed"] += 1
                if last_error is None:
                    last_error = result.error
                log(f"[inbox] analysis failed for {item.id}: {result.error}")
                if not result.call_failed:
                    _count_brief_failure(store, item.id)
                continue
            try:
                stage_story_analysis(
                    store,
                    call_by_id.get(item.id, StoryCall(item)),
                    result,
                    batch_id=batch_id,
                    rank=rank_by_id[item.id],
                )
            except Exception as exc:
                note_failure(
                    item.id,
                    f"result staging failed: {type(exc).__name__}: {str(exc)[:240]}",
                )
                continue
            if item.source_kind in SAVE_KINDS:
                if result.filing is not None:
                    outcome = filings.file_save(
                        store,
                        item,
                        result.filing,
                        log=log,
                    )
                    if outcome.ok:
                        counters["filed"] += 1
                        counters["flagged"] += int(outcome.telegram_sent)
                        if outcome.notification_error:
                            counters["filed_failed"] += 1
                            log(
                                f"[inbox] filing notification failed for {item.id}: "
                                f"{outcome.notification_error}"
                            )
                    else:
                        counters["filed_failed"] += 1
                        log(f"[inbox] filing {item.id} failed: {outcome.error}")
                elif result.filing_disposition:
                    item.enrichment["filing"] = {
                        "disposition": result.filing_disposition,
                    }
                    store.upsert_item(item)
                elif result.filing_error:
                    counters["filing_missing"] += 1
                    log(
                        f"[inbox] filing missing for {item.id}: "
                        f"{result.filing_error}"
                    )
        for pending in store.list_pending_item_analyses(batch_id=batch_id):
            if not materialize(pending):
                break

    if project_targets is not None:
        (
            counters["automatic_candidates"],
            counters["automatic_failures"],
        ) = _deliver_automatic_routes(
            store,
            project_targets,
            send=send_project_candidate,
            log=log,
        )

    if save_entries:
        from .delivery import build_brief_document

        for kind, entries in save_entries.items():
            hook = os.environ.get(_LANE_WEBHOOK.get(kind, ""))
            if not hook:
                continue
            label = "X bookmarks" if kind == "x_bookmark" else "YouTube playlist saves"
            for message in build_brief_document(entries, label=label):
                try:
                    post(hook, message["content"], embeds=message["embeds"])
                except Exception as exc:
                    log(f"[inbox] save brief document post failed ({kind}): {exc!r}")

    log(
        "[inbox] analysed {analysed}, created {results_created}, evidence-attached "
        "{evidence_attached}, updates {updates}, no-result {no_result}, filed "
        "{filed} ({filed_failed} failed), flagged {flagged}, "
        "filing-missing {filing_missing}, automatic {automatic_candidates} "
        "({automatic_failures} failed), "
        "analysis failures {failed}, given up after {max_attempts} failed attempts "
        "{given_up}".format(**counters, max_attempts=brief_max_attempts())
    )
    return {
        **counters,
        "last_error": last_error,
        "briefed_saves": briefed_saves,
    }


def _run_briefs(
    calls: list[StoryCall],
    *,
    concurrency: int,
    oneshot: Callable[..., tuple[bool, str, str]],
    projects: Optional[list[str]] = None,
    fetch: Optional[Callable[..., Optional[dict]]] = None,
) -> Iterator[tuple[IntelItem, BriefResult]]:
    """Run one brief per call (a story's members ride along), yielding as they complete.

    Each worker first reads an ambient item's linked page with ``fetch`` (best effort, outside any
    store transaction: results are only written by the consuming loop).
    """

    def brief(call: StoryCall) -> BriefResult:
        # One brief's exception is that brief's failure, never the run's, on either path below.
        try:
            return run_brief(
                call.item,
                call=functools.partial(oneshot, purpose="brief"),
                projects=projects,
                members=call.members,
                source_articles=ambient_source_articles(call.item, fetch=fetch),
            )
        except Exception as exc:
            return BriefResult(ok=False, error=repr(exc))

    if concurrency <= 1 or len(calls) <= 1:
        for call in calls:
            yield call.item, brief(call)
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(brief, call): call.item for call in calls}
        for future in as_completed(futures):
            yield futures[future], future.result()


def _post_save_brief(
    item: IntelItem,
    res: BriefResult,
    *,
    post: Callable,
    log: Callable[[str], object],
) -> None:
    """Post a deliberate-save's brief to its lane channel (the lane shows the brief, not the raw save)."""
    hook = os.environ.get(_LANE_WEBHOOK.get(item.source_kind, ""))
    if not hook:
        return
    note = ""
    try:
        post(hook, "", embeds=[format_brief_embed(item, res.brief, note=note)])
    except Exception as exc:  # a lane post failure must not abort the batch
        log(f"[inbox] lane post failed for {item.id}: {exc!r}")
