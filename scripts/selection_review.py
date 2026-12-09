#!/usr/bin/env python3
"""Selection review: how the model's queue judgement compares to the cheap relevance score.

The deep-read judgement writes ``provenance.selection`` onto the items it PICKS and records
nothing at all about the ones it rejects, so the interesting half of the verdict — the items
the model promoted over the scoring model's cheap score, and the ones it dropped despite a high score —
leaves no trace anywhere. This runs a REAL judgement pass over the live candidate pool and
renders both halves as a markdown report.

Read-only: it never upserts an item, never writes state, and never posts to Discord, Telegram,
email or the newsletter. The only writes are the report file and the optional JSON dump.

Usage
-----
    python3 scripts/selection_review.py                     # the live window, whole pool
    python3 scripts/selection_review.py --limit 20 --seed 1 # cheap reproducible smoke run
    python3 scripts/selection_review.py --json state/selection-review.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))

from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)
from intel.inbox_analysis import selection_window_hours  # noqa: E402
from intel.selection import DEFAULT_CHUNKS, DEFAULT_HEAT_ITEM_CHARS as DEFAULT_ITEM_CHARS  # noqa: E402

#: A review of the UNBOUNDED pool is not useful (it is the whole store, thousands of items, and
#: mostly ancient), so SELECTION_WINDOW_HOURS=0 becomes this instead of "no window".
REVIEW_WINDOW_FALLBACK_HOURS = 72
DEFAULT_PROMOTE_BELOW = 6.0
DEFAULT_DOWNGRADE_ABOVE = 7.0
DEFAULT_FLOOR = 2.0
_TITLE_CLIP = 220
_WHY_CLIP = 400


# --- pure comparison -------------------------------------------------------------------------

def cheap_score(item: Any) -> float:
    """The scoring model's cheap relevance score, read exactly as ``selection._score`` reads it."""
    scores = getattr(item, "scores", None) or {}
    return float(scores.get("relevance_to_me", scores.get("relevance", 0.0)) or 0.0)


@dataclass
class ItemRecord:
    """One pool member with the judgement's verdict on it — rejections included."""

    id: str
    title: str
    url: str
    source_kind: str
    cheap_score: float
    picked: bool
    rank: Optional[int] = None
    tags: list[str] = field(default_factory=list)
    why: str = ""


@dataclass
class Bucket:
    score: int
    picked: int
    not_picked: int

    @property
    def total(self) -> int:
        return self.picked + self.not_picked

    @property
    def pick_rate(self) -> float:
        return self.picked / self.total if self.total else 0.0


@dataclass
class Comparison:
    """Where the model and the cheap score disagreed, and by how much."""

    records: list[ItemRecord]
    promoted: list[ItemRecord]
    downgraded: list[ItemRecord]
    agreed_picked: int
    agreed_not_picked: int
    distribution: list[Bucket]
    promote_below: float
    downgrade_above: float

    @property
    def pool(self) -> int:
        return len(self.records)

    @property
    def picked(self) -> int:
        return sum(1 for record in self.records if record.picked)

    @property
    def agreed(self) -> int:
        return self.agreed_picked + self.agreed_not_picked


def compare(
    candidates: Sequence[Any],
    picks: Sequence[tuple],
    promote_below: float = DEFAULT_PROMOTE_BELOW,
    downgrade_above: float = DEFAULT_DOWNGRADE_ABOVE,
) -> Comparison:
    """Compare the judgement's picks against the cheap score. Pure: no model call, no I/O.

    ``picks`` is ``SelectionResult.picks`` — a list of ``(item, rank, tags, why)``. Both
    thresholds are INCLUSIVE: an item at exactly ``promote_below`` that was picked is promoted,
    an item at exactly ``downgrade_above`` that was not picked is downgraded. Items in the gap
    between the two thresholds are neither a disagreement nor an agreement.
    """
    verdicts: dict[str, tuple[int, list[str], str]] = {}
    for item, rank, tags, why in picks:
        verdicts[getattr(item, "id", "")] = (int(rank), [str(t) for t in (tags or [])], str(why or ""))

    records: list[ItemRecord] = []
    seen: set[str] = set()

    def _record(item: Any) -> ItemRecord:
        item_id = getattr(item, "id", "")
        verdict = verdicts.get(item_id)
        return ItemRecord(
            id=item_id,
            title=str(getattr(item, "title", "") or ""),
            url=str(getattr(item, "url", "") or ""),
            source_kind=str(getattr(item, "source_kind", "") or ""),
            cheap_score=cheap_score(item),
            picked=verdict is not None,
            rank=verdict[0] if verdict else None,
            tags=list(verdict[1]) if verdict else [],
            why=verdict[2] if verdict else "",
        )

    for item in candidates:
        seen.add(getattr(item, "id", ""))
        records.append(_record(item))
    # A pick outside the pool cannot happen through run_queue_judgement, but counting it would
    # silently break the "distribution sums to the pool" invariant, so admit it explicitly.
    for item, _rank, _tags, _why in picks:
        if getattr(item, "id", "") not in seen:
            seen.add(getattr(item, "id", ""))
            records.append(_record(item))

    promoted = [r for r in records if r.picked and r.cheap_score <= promote_below]
    promoted.sort(key=lambda r: (r.cheap_score, r.rank if r.rank is not None else 0))
    downgraded = [r for r in records if not r.picked and r.cheap_score >= downgrade_above]
    downgraded.sort(key=lambda r: (-r.cheap_score, r.title))

    agreed_picked = sum(1 for r in records if r.picked and r.cheap_score >= downgrade_above)
    agreed_not_picked = sum(
        1 for r in records if not r.picked and r.cheap_score <= promote_below
    )

    counts: dict[int, Bucket] = {}
    for record in records:
        bucket = counts.setdefault(math.floor(record.cheap_score), Bucket(0, 0, 0))
        bucket.score = math.floor(record.cheap_score)
        if record.picked:
            bucket.picked += 1
        else:
            bucket.not_picked += 1

    return Comparison(
        records=records,
        promoted=promoted,
        downgraded=downgraded,
        agreed_picked=agreed_picked,
        agreed_not_picked=agreed_not_picked,
        distribution=[counts[score] for score in sorted(counts, reverse=True)],
        promote_below=promote_below,
        downgrade_above=downgrade_above,
    )


# --- pure rendering --------------------------------------------------------------------------

@dataclass
class RunParams:
    """Everything the report header states about how the run was produced."""

    generated_at: str
    window_hours: int
    chunks: int
    item_chars: int
    seed: Optional[int]
    floor: float
    auto_floor: float
    auto_admitted: int
    limit: Optional[int]
    saves: int
    shown: int
    preferences: bool
    pool: int
    seconds: float
    ok: bool
    error: str
    promote_below: float
    downgrade_above: float


def _md_text(value: object, *, clip: int = _TITLE_CLIP) -> str:
    """Collapse to a single line, clip, then neutralise the characters that break tables/links."""
    text = " ".join(str(value or "").split())
    if len(text) > clip:
        text = text[: clip - 1].rstrip() + "…"
    return (text.replace("\\", "\\\\").replace("|", "\\|")
                .replace("[", "\\[").replace("]", "\\]"))


def _md_link(title: str, url: str) -> str:
    label = _md_text(title) or "(untitled)"
    clean = " ".join(str(url or "").split())
    if not clean:
        return f"{label} — (no url)"
    target = f"<{clean}>" if any(ch in clean for ch in " ()<>") else clean
    return f"[{label}]({target})"


def _score_text(value: float) -> str:
    return f"{value:g}"


def render_markdown(comparison: Comparison, params: RunParams) -> str:
    """Render the review as GitHub-readable markdown. Pure function of its two arguments."""
    lines: list[str] = []
    lines.append(f"# Selection review — {params.generated_at}")
    lines.append("")
    lines.append("The model's full-text queue judgement (`llm_backend`) versus the cheap relevance score. "
                 "The store keeps no record of rejections, so this file is the only place the "
                 "downgrades exist.")
    lines.append("")
    lines.append("| parameter | value |")
    lines.append("| --- | --- |")
    lines.append(f"| window | {params.window_hours}h |")
    lines.append(f"| pool (scored candidates) | {params.pool} |")
    lines.append(f"| deliberate saves (never judged) | {params.saves} |")
    lines.append(f"| chunks | {params.chunks} × ~{max(1, params.pool // max(1, params.chunks))} |")
    lines.append(f"| item chars per candidate | {params.item_chars} |")
    lines.append(f"| learned dismiss preferences | {'shown to the model' if params.preferences else 'withheld'} |")
    lines.append(f"| relevance floor | {_score_text(params.floor)} |")
    lines.append(f"| auto-brief floor | {_score_text(params.auto_floor)}+ briefed outright "
                 f"({params.auto_admitted} items, never sent to the model) |")
    lines.append(f"| seed | {params.seed if params.seed is not None else 'none (unseeded shuffle)'} |")
    lines.append(f"| pool cap (--limit) | {params.limit if params.limit else 'none'} |")
    lines.append(f"| thresholds | promoted ≤ {_score_text(params.promote_below)} · "
                 f"downgraded ≥ {_score_text(params.downgrade_above)} |")
    lines.append("")
    status = "OK"
    if params.error and params.ok:
        status = "DEGRADED but usable"
    elif not params.ok:
        status = "FAILED"
    lines.append(f"**Headline:** {params.pool} candidates · "
                 f"**{params.auto_admitted} auto-briefed at {_score_text(params.auto_floor)}+** "
                 f"· {params.shown} judged by the model · "
                 f"**{comparison.picked} briefed in total** · {params.seconds:.0f}s · **{status}**")
    if params.error:
        note = ("Some of the run degraded — the picks below are real but INCOMPLETE, so a missing "
                "item may be a dead chunk rather than a rejection:" if params.ok
                else "The run failed:")
        lines.append("")
        lines.append(f"> {note} {_md_text(params.error, clip=600)}")
    if params.shown < params.pool:
        lines.append("")
        lines.append(f"> {params.pool - params.shown} candidate(s) were never shown to the model; "
                     "they are counted as not-picked below.")
    lines.append("")

    lines.append("## Promoted — the model picked these despite a low cheap score")
    lines.append("")
    lines.append(f"Picked with a cheap score of {_score_text(comparison.promote_below)} or below. "
                 "The `why` is the model's own one-line reason, verbatim — it is the evidence that the "
                 "model read the body rather than the metadata.")
    lines.append("")
    if not comparison.promoted:
        lines.append("_None — the judgement picked nothing the cheap score had written off._")
    for record in comparison.promoted:
        rank = f"#{record.rank}" if record.rank is not None else "#?"
        lines.append(f"- **{_score_text(record.cheap_score)}** · rank {rank} · "
                     f"{_md_link(record.title, record.url)}")
        lines.append(f"  - tags: {_md_text(', '.join(record.tags)) or '(none)'}")
        lines.append(f"  - why: {_md_text(record.why, clip=_WHY_CLIP) or '(none given)'}")
    lines.append("")

    lines.append("## Downgraded — the model rejected these despite a high cheap score")
    lines.append("")
    lines.append(f"Not picked, cheap score {_score_text(comparison.downgrade_above)} or above. "
                 "There is no `why` here: the judgement only explains its PICKS, so a rejection "
                 "carries no model-written reason — the disagreement itself is the signal.")
    lines.append("")
    if not comparison.downgraded:
        lines.append("_None — every high-scoring candidate survived._")
    else:
        lines.append("| score | item | source kind |")
        lines.append("| --- | --- | --- |")
        for record in comparison.downgraded:
            lines.append(f"| {_score_text(record.cheap_score)} | "
                         f"{_md_link(record.title, record.url)} | "
                         f"{_md_text(record.source_kind) or '—'} |")
    lines.append("")

    lines.append("## Where they agreed")
    lines.append("")
    lines.append(f"- picked **and** scored ≥ {_score_text(comparison.downgrade_above)}: "
                 f"**{comparison.agreed_picked}**")
    lines.append(f"- rejected **and** scored ≤ {_score_text(comparison.promote_below)}: "
                 f"**{comparison.agreed_not_picked}**")
    lines.append(f"- total agreement: **{comparison.agreed}** of {comparison.pool} "
                 f"(disagreement: {len(comparison.promoted) + len(comparison.downgraded)})")
    lines.append("")

    lines.append("## Score distribution")
    lines.append("")
    lines.append("| cheap score | picked | not picked | total | pick rate |")
    lines.append("| --- | --- | --- | --- | --- |")
    for bucket in comparison.distribution:
        lines.append(f"| {bucket.score} | {bucket.picked} | {bucket.not_picked} | "
                     f"{bucket.total} | {bucket.pick_rate * 100:.0f}% |")
    lines.append(f"| **all** | **{comparison.picked}** | "
                 f"**{comparison.pool - comparison.picked}** | **{comparison.pool}** | |")
    lines.append("")
    return "\n".join(lines)


def json_record(comparison: Comparison, params: RunParams) -> dict[str, Any]:
    """The durable artifact: run parameters plus every pool member, rejections included."""
    return {
        "run": asdict(params),
        "summary": {
            "pool": comparison.pool,
            "picked": comparison.picked,
            "promoted": len(comparison.promoted),
            "downgraded": len(comparison.downgraded),
            "agreed": comparison.agreed,
        },
        "items": [asdict(record) for record in comparison.records],
    }


# --- CLI -------------------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _effective(value: int, default: int, env_name: str) -> int:
    """Mirror ``run_queue_judgement``'s late env override so the report states the value used."""
    return _env_int(env_name, default) if value == default else value


def _sample(candidates: Sequence[Any], limit: int) -> list[Any]:
    """Thin a score-sorted pool to ``limit`` items by even stride, keeping its order.

    A ``candidates[:limit]`` head would be the highest scorers only, so a smoke run could never
    put anything in PROMOTED — the very section the review exists for. Striding keeps the full
    score range and stays deterministic.
    """
    if limit <= 0 or limit >= len(candidates):
        return list(candidates)
    step = len(candidates) / limit
    return [candidates[min(len(candidates) - 1, int(index * step))] for index in range(limit)]


def main() -> int:
    load_settings(STACK_ROOT)

    window_default = selection_window_hours() or REVIEW_WINDOW_FALLBACK_HOURS
    ap = argparse.ArgumentParser(
        description="Run a real model queue judgement over the live pool and write a markdown "
                    "review of where its judgement disagreed with the cheap relevance score. "
                    "Read-only: never writes the item store, never delivers anywhere.",
    )
    ap.add_argument("--window-hours", type=int, default=window_default,
                    help="age bound on scored candidates (default SELECTION_WINDOW_HOURS, and "
                         f"{REVIEW_WINDOW_FALLBACK_HOURS} when that knob is 0 — reviewing "
                         "the unbounded pool is the whole store and is not useful)")
    ap.add_argument("--chunks", type=int, default=_env_int("SELECTION_CHUNKS", DEFAULT_CHUNKS),
                    help="how many parts the pool is split into — one model call each, sized to "
                         "fit, nothing eliminated between them (default SELECTION_CHUNKS, else 4)")
    ap.add_argument("--item-chars", type=int,
                    default=_env_int("SELECTION_HEAT_ITEM_CHARS", DEFAULT_ITEM_CHARS),
                    help="body characters shown per candidate (default SELECTION_HEAT_ITEM_CHARS, "
                         f"else {DEFAULT_ITEM_CHARS})")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed the shuffle so the run is reproducible")
    ap.add_argument("--out", type=Path, default=None,
                    help="markdown report path (default state/selection-review-<date>.md)")
    ap.add_argument("--json", dest="json_path", type=Path, default=None,
                    help="also dump the full per-item record, rejections included, as JSON")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap the pool to N candidates spread evenly across the score range, "
                         "for a cheap smoke run instead of the full pool (a top-N head would "
                         "hold no low scorers, so nothing could ever land in PROMOTED)")
    ap.add_argument("--floor", type=float,
                    default=float(os.getenv("INBOX_ANALYSIS_FLOOR", str(DEFAULT_FLOOR))),
                    help="drop candidates below this score (default INBOX_ANALYSIS_FLOOR, else 2.0)")
    ap.add_argument("--promote-below", type=float, default=DEFAULT_PROMOTE_BELOW,
                    help="a pick at or below this cheap score counts as PROMOTED (default 6)")
    ap.add_argument("--downgrade-above", type=float, default=DEFAULT_DOWNGRADE_ABOVE,
                    help="a non-pick at or above this cheap score counts as DOWNGRADED (default 7)")
    ap.add_argument("--no-preferences", dest="preferences", action="store_false",
                    help="withhold the learned dismiss preferences the live judgement is given, "
                         "to see what they are actually buying")
    args = ap.parse_args()

    chunks = max(1, _effective(args.chunks, DEFAULT_CHUNKS, "SELECTION_CHUNKS"))
    item_chars = max(1, _effective(args.item_chars, DEFAULT_ITEM_CHARS,
                                   "SELECTION_HEAT_ITEM_CHARS"))
    from intel import paths, selection

    out_path = args.out or (paths.state_dir() /
                            f"selection-review-{datetime.now(timezone.utc):%Y-%m-%d}.md")

    from intel.brief_engine import load_state
    from intel.inbox_analysis import auto_brief_floor, _learned_preferences, build_candidate_pool
    from intel.store import ItemStore

    store = ItemStore(paths.db_path(), read_only=True)
    try:
        state = load_state()
        candidates, saves = build_candidate_pool(
            store, state, floor=args.floor, window_hours=args.window_hours,
        )
    finally:
        store.close()

    if args.limit and args.limit > 0:
        candidates = _sample(candidates, args.limit)
    if not candidates:
        print(f"[review] no candidates in the last {args.window_hours}h at floor {args.floor} — "
              "nothing to review", flush=True)
        return 1

    # Mirror production exactly: at/above the floor is briefed outright and NEVER sent to the model;
    # only the remainder is judged. Reading the floor from inbox_analysis keeps the tool and the
    # pipeline on one number (see inbox_analysis.auto_brief_floor).
    auto_floor = auto_brief_floor()
    auto = [it for it in candidates if cheap_score(it) >= auto_floor]
    to_judge = [it for it in candidates if cheap_score(it) < auto_floor]

    # _chunked keeps one part when the pool is smaller than the requested count.
    parts = 1 if chunks <= 1 or len(to_judge) < chunks else chunks
    preferences = _learned_preferences() if args.preferences else ""
    print(f"[review] {len(candidates)} candidates ({len(saves)} saves excluded) → "
          f"{len(auto)} auto-briefed at {auto_floor:g}+, {len(to_judge)} judged in "
          f"{parts} chunk(s), learned preferences "
          f"{'on' if preferences else 'off'}", flush=True)

    started = time.monotonic()
    result = selection.run_queue_judgement(
        to_judge, timeout=900, chunks=chunks, item_chars=item_chars,
        seed=args.seed, preferences=preferences,
    )
    seconds = time.monotonic() - started

    if not result.ok and not auto:
        print(f"[review] judgement FAILED after {seconds:.0f}s: "
              f"{result.error or 'unknown selection failure'}", flush=True)
        return 1

    # Auto-admissions are real briefs, so they belong in the comparison as picks. They carry no
    # model `why` because no model ever saw them — say so rather than inventing a rationale.
    auto_picks = [
        (item, rank, ["auto"], f"auto-briefed: cheap score {cheap_score(item):g} >= {auto_floor:g} "
                               "(never sent to the model)")
        for rank, item in enumerate(sorted(auto, key=cheap_score, reverse=True), start=1)
    ]
    offset = len(auto_picks)
    judged_picks = [(it, rank + offset, tags, why) for it, rank, tags, why in result.picks]
    comparison = compare(candidates, auto_picks + judged_picks,
                         args.promote_below, args.downgrade_above)
    params = RunParams(
        generated_at=f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        window_hours=args.window_hours,
        chunks=parts,
        item_chars=item_chars,
        seed=args.seed,
        floor=args.floor,
        auto_floor=auto_floor,
        auto_admitted=len(auto),
        limit=args.limit,
        saves=len(saves),
        shown=result.shown,
        preferences=bool(preferences),
        pool=comparison.pool,
        seconds=seconds,
        ok=result.ok,
        error=result.error or "",
        promote_below=args.promote_below,
        downgrade_above=args.downgrade_above,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown(comparison, params), encoding="utf-8")
    if args.json_path:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps(json_record(comparison, params), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    degraded = " (DEGRADED but usable)" if result.error else ""
    print(f"[review] {comparison.picked} picked of {comparison.pool} in {seconds:.0f}s{degraded}; "
          f"promoted {len(comparison.promoted)}, downgraded {len(comparison.downgraded)} → "
          f"{out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
