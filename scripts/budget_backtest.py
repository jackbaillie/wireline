#!/usr/bin/env python3
"""Deterministic, zero-LLM replay of score floors versus per-run budgets.

The live SQLite database is opened with ``mode=ro`` through ``ItemStore(read_only=True)``.
No network or model client is imported or called. ``--split-date`` reports the runs before and
from that moment separately (e.g. when the scoring model changed), never pooled.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intel import paths  # noqa: E402
from intel.brief_engine import SAVE_KINDS  # noqa: E402
from intel.schema import IntelItem, model_input_allowed  # noqa: E402
from intel.store import ItemStore  # noqa: E402

DAYS = 14
RUN_HOURS = 12
SANITY_BOUND = 2.0
K_VALUES = (10, 15, 20, 25)
REFERENCE_K = 20
EXAMPLE_K = 25
CONSUMERS = (
    ("Brief analysis", 4.0),
    ("Newsletter", 6.0),
    ("Keep candidate", 3.0),
)


class ScoredItem(NamedTuple):
    id: str
    title: str
    source_kind: str
    captured_at: datetime
    score: float
    category: str


class Cohort(NamedTuple):
    start: datetime
    items: tuple[ScoredItem, ...]


class Selection(NamedTuple):
    selected: tuple[ScoredItem, ...]
    promoted: tuple[ScoredItem, ...]
    demoted: tuple[ScoredItem, ...]
    floor_selected: tuple[ScoredItem, ...]


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def run_window_start(value: datetime) -> datetime:
    """Map UTC captures into [00:00,12:00) or [12:00,24:00) windows."""
    value = as_utc(value)
    return value.replace(hour=0 if value.hour < 12 else 12, minute=0, second=0, microsecond=0)


def eligible_scored_items(items: Iterable[IntelItem]) -> tuple[list[ScoredItem], dict[str, int]]:
    """Apply the unchanged deliberate-save bypass and keep personally scored items."""
    out: list[ScoredItem] = []
    excluded = collections.Counter()
    for item in items:
        if not model_input_allowed(item.source, item.source_kind):
            excluded["blocked_model_source"] += 1
            continue
        if item.source_kind in SAVE_KINDS:
            excluded["deliberate_saves"] += 1
            continue
        raw_score = item.scores.get("relevance_to_me")
        if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
            excluded["not_personally_scored"] += 1
            continue
        score = float(raw_score)
        category = str(item.provenance.get("topic_tag") or "uncategorized").strip() or "uncategorized"
        title = " ".join((item.title or "(untitled)").split())
        out.append(ScoredItem(item.id, title, item.source_kind, as_utc(item.captured_at), score, category))
    out.sort(key=lambda item: (item.captured_at, item.id))
    return out, dict(sorted(excluded.items()))


def reconstruct_cohorts(
    items: Sequence[ScoredItem],
    days: int = DAYS,
    *,
    final_window_start: datetime | None = None,
) -> tuple[list[Cohort], datetime, datetime]:
    """Return ``days * 2`` cohorts ending after an explicit final run window."""
    if days <= 0:
        raise ValueError("days must be positive")
    if not items:
        raise ValueError("no eligible scored items")
    final_start = as_utc(final_window_start) if final_window_start else max(
        run_window_start(item.captured_at) for item in items
    )
    final_start = run_window_start(final_start)
    newest_item_start = max(run_window_start(item.captured_at) for item in items)
    if newest_item_start > final_start:
        raise ValueError("final run window precedes the newest eligible scored item")
    end = final_start + timedelta(hours=RUN_HOURS)
    start = end - timedelta(days=days)
    grouped: dict[datetime, list[ScoredItem]] = collections.defaultdict(list)
    for item in items:
        bucket = run_window_start(item.captured_at)
        if start <= bucket < end:
            grouped[bucket].append(item)
    cohorts = []
    cursor = start
    while cursor < end:
        ranked = tuple(sorted(grouped.get(cursor, ()), key=lambda item: (-item.score, item.captured_at, item.id)))
        cohorts.append(Cohort(cursor, ranked))
        cursor += timedelta(hours=RUN_HOURS)
    return cohorts, start, end


def select(cohort: Cohort, floor: float, k: int, sanity_bound: float = SANITY_BOUND) -> Selection:
    if k <= 0:
        raise ValueError("k must be positive")
    floor_selected = tuple(item for item in cohort.items if item.score >= floor)
    selected = tuple(item for item in cohort.items if item.score >= sanity_bound)[:k]
    floor_ids = {item.id for item in floor_selected}
    selected_ids = {item.id for item in selected}
    promoted = tuple(item for item in selected if item.id not in floor_ids)
    demoted = tuple(item for item in floor_selected if item.id not in selected_ids)
    return Selection(selected, promoted, demoted, floor_selected)


def volume_stats(values: Sequence[int]) -> dict[str, float | int]:
    if not values:
        return {"mean": 0.0, "variance": 0.0, "sd": 0.0, "cv": 0.0, "min": 0, "max": 0}
    mean = statistics.mean(values)
    variance = statistics.pvariance(values)
    return {
        "mean": mean,
        "variance": variance,
        "sd": variance ** 0.5,
        "cv": (variance ** 0.5 / mean) if mean else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _score_hist(items: Iterable[ScoredItem]) -> dict[str, int]:
    counts = collections.Counter()
    for item in items:
        if 2.0 <= item.score < 3.0:
            counts["2–<3"] += 1
        elif 3.0 <= item.score < 4.0:
            counts["3–<4"] += 1
        elif 4.0 <= item.score < 5.0:
            counts["4–<5"] += 1
        elif 5.0 <= item.score < 6.0:
            counts["5–<6"] += 1
        elif 6.0 <= item.score < 7.0:
            counts["6–<7"] += 1
        else:
            counts["other"] += 1
    return dict(counts)


def _category_mix(items: Iterable[ScoredItem]) -> list[tuple[str, int]]:
    return collections.Counter(item.category for item in items).most_common()


def analyse_consumer(cohorts: Sequence[Cohort], floor: float, k: int) -> dict[str, Any]:
    selections = [(cohort, select(cohort, floor, k)) for cohort in cohorts]
    promoted = tuple(item for _cohort, result in selections for item in result.promoted)
    demoted = tuple(item for _cohort, result in selections for item in result.demoted)
    selected = tuple(item for _cohort, result in selections for item in result.selected)
    floor_selected = tuple(item for _cohort, result in selections for item in result.floor_selected)
    floor_volumes = [len(result.floor_selected) for _cohort, result in selections]
    budget_volumes = [len(result.selected) for _cohort, result in selections]
    loudest = max(selections, key=lambda pair: (len(pair[1].floor_selected), pair[0].start), default=None)
    demoted_examples: list[dict[str, Any]] = []
    if loudest:
        cohort, result = loudest
        demoted_examples = [
            {"run": cohort.start.isoformat(), "score": item.score, "title": item.title}
            for item in result.demoted[:3]
        ]
    return {
        "floor": floor,
        "k": k,
        "selected": len(selected),
        "floor_selected": len(floor_selected),
        "promoted": len(promoted),
        "demoted": len(demoted),
        "promoted_3_5": sum(3.0 <= item.score < 6.0 for item in promoted),
        "promoted_items": promoted,
        "demoted_items": demoted,
        "score_hist": _score_hist(promoted),
        "category_mix": _category_mix(promoted),
        "floor_volume": volume_stats(floor_volumes),
        "budget_volume": volume_stats(budget_volumes),
        "demoted_examples": demoted_examples,
    }


def parse_split_date(value: str) -> datetime:
    """An ISO date or datetime; a date means midnight UTC, a naive datetime is UTC."""
    return as_utc(datetime.fromisoformat(value))


def era_names(split: datetime | None) -> tuple[str, ...]:
    if split is None:
        return ("all runs",)
    return (f"before {split.isoformat()}", f"from {split.isoformat()}")


def analyse(cohorts: Sequence[Cohort], split: datetime | None = None) -> dict[str, Any]:
    """Per-era results: one era without ``split``, else runs before / from it, never pooled."""
    eras: dict[str, Any] = {}
    for index, era in enumerate(era_names(split)):
        era_cohorts = [
            cohort for cohort in cohorts
            if split is None or (cohort.start >= split) == bool(index)
        ]
        consumers: dict[str, Any] = {}
        for name, floor in CONSUMERS:
            sensitivity = {str(k): analyse_consumer(era_cohorts, floor, k) for k in K_VALUES}
            consumers[name] = {"floor": floor, "sensitivity": sensitivity}
        eras[era] = {
            "runs": len(era_cohorts),
            "items": sum(len(cohort.items) for cohort in era_cohorts),
            "consumers": consumers,
        }
    return eras


def promoted_examples(era: dict[str, Any], k: int, limit: int = 10) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for name, _floor in CONSUMERS:
        result = era["consumers"][name]["sensitivity"][str(k)]
        for item in result["promoted_items"]:
            if not 3.0 <= item.score < 6.0:
                continue
            row = by_id.setdefault(item.id, {"item": item, "consumers": []})
            row["consumers"].append(name)
    priority = {name: index for index, (name, _floor) in enumerate(CONSUMERS)}
    rows = sorted(
        by_id.values(),
        key=lambda row: (
            min(priority[name] for name in row["consumers"]),
            abs(row["item"].score - 4.0),
            row["item"].captured_at,
            row["item"].id,
        ),
    )
    return rows[:limit]


def database_row_counts(path: Path) -> dict[str, int]:
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]) for table in tables}


def latest_collection_window(path: Path) -> datetime:
    """Anchor the replay to the latest recorded collection run, even if its cohort is empty."""
    uri = f"file:{path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        row = conn.execute("SELECT MAX(started_at) FROM collection_runs").fetchone()
    if not row or not row[0]:
        raise RuntimeError("collection_runs has no run boundary")
    return run_window_start(datetime.fromisoformat(str(row[0])))


def load_snapshot(db_path: Path) -> tuple[list[ScoredItem], dict[str, int], int]:
    store = ItemStore(db_path, read_only=True)
    try:
        total = store.count_items()
        items = store.list_items(limit=total)
    finally:
        store.close()
    eligible, excluded = eligible_scored_items(items)
    return eligible, excluded, total




def _fmt_mix(mix: Sequence[tuple[str, int]], total: int, limit: int = 6) -> str:
    if not total:
        return "—"
    return "; ".join(f"{name} {count} ({count / total:.0%})" for name, count in mix[:limit])


def _run_label(value: str) -> str:
    start = datetime.fromisoformat(value)
    return f"{start:%Y-%m-%d} {'morning' if start.hour == 0 else 'evening'} UTC"


def _serializable(value: Any) -> Any:
    if isinstance(value, ScoredItem):
        return {
            "id": value.id,
            "title": value.title,
            "source_kind": value.source_kind,
            "captured_at": value.captured_at.isoformat(),
            "score": value.score,
            "category": value.category,
        }
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


def analysis_hash(data: dict[str, Any]) -> str:
    payload = json.dumps(_serializable(data), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def render_report(data: dict[str, Any]) -> str:
    start: datetime = data["start"]
    end: datetime = data["end"]
    eras = data["eras"]
    split: datetime | None = data.get("split")
    if split is None:
        split_line = "- All runs are reported as one set (no `--split-date`)."
    else:
        before, after = (eras[name] for name in era_names(split))
        split_line = (
            f"- Split at `{split.isoformat()}`: **{before['runs']} runs / {before['items']:,} items** "
            f"before and **{after['runs']} runs / {after['items']:,} items** from it. The two sets "
            "are reported separately and never pooled"
            + ("; one side has no cohorts in this snapshot." if not (before["runs"] and after["runs"])
               else ".")
        )
    lines = [
        "# Budget backtest — floors versus per-run top-K",
        "",
        "**Scope:** evidence only; zero LLM calls, no routing change, live DB opened read-only.",
        "",
        "## Executive read",
        "",
        f"- Replayed **{data['in_window_items']:,}** ordinary scored items in **{len(data['cohorts'])}** twice-daily cohorts over `{start.isoformat()}` ≤ capture < `{end.isoformat()}`.",
        split_line,
        f"- The reference comparison is **top-{REFERENCE_K}/run** for all three consumers so their displacement is comparable. The sensitivity table is the decision surface for N/K ∈ {{10, 15, 20, 25}}; it does not assert newsletter N.",
        "- Budgets rank by the existing `relevance_to_me` score only. This backtest measures volume adaptation, not selection quality.",
        "",
        "## Method and fences",
        "",
        "- **Window rule:** UTC captures in `[00:00, 12:00)` are the morning cohort; captures in `[12:00, 24:00)` are the evening cohort. The final window is anchored to the latest `collection_runs.started_at`, not the newest eligible item, so a run with zero ordinary scored items remains an empty cohort. The replay covers that window plus the preceding 27 windows (14 days).",
        f"- **Budget pool:** numeric personalized score ≥ {SANITY_BOUND:g}, a coarse sanity bound. Rank is score descending, then `captured_at` ascending, then stable item id ascending for deterministic tie-breaking.",
        "- **Current-floor set:** all cohort items at or above that consumer's current floor. `PROMOTED = top-K − floor-set`; `DEMOTED = floor-set − top-K`.",
        "- **Isolation:** current carry-over ledgers, story dedup, recency decay, and downstream caps are intentionally not replayed. The experiment isolates one change—floor-only eligibility versus a fresh top-K budget inside each captured run cohort—so prior delivery state cannot confound it.",
        "- Sources ineligible for model input and deliberate saves (`x_bookmark`, `youtube_save`) are excluded from the ordinary-item budget.",
        f"- Snapshot exclusions before the 14-day cut: `{data['excluded']}`. Of {data['eligible_all']:,} eligible scored ordinary items in the DB, {data['in_window_items']:,} fall in the replay window.",
        "",
    ]

    for era_name in era_names(split):
        era = eras[era_name]
        lines += [f"## Results: {era_name}", ""]
        if not era["runs"]:
            lines += ["No cohorts in this set.", ""]
            continue
        lines += [
            f"**Cohorts:** {era['runs']} · **eligible items:** {era['items']:,}",
            "",
            f"### Reference top-{REFERENCE_K}: run-to-run volume and displacement",
            "",
            "| Consumer | Floor | Floor total | Floor mean / variance / SD / CV | Floor min–max | Budget total | Budget mean / variance / SD / CV | Budget min–max | PROMOTED | DEMOTED |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, floor in CONSUMERS:
            result = era["consumers"][name]["sensitivity"][str(REFERENCE_K)]
            fv, bv = result["floor_volume"], result["budget_volume"]
            lines.append(
                f"| {name} | {floor:g} | {result['floor_selected']:,} | "
                f"{fv['mean']:.2f} / {fv['variance']:.2f} / {fv['sd']:.2f} / {fv['cv']:.1%} | "
                f"{fv['min']}–{fv['max']} | {result['selected']:,} | "
                f"{bv['mean']:.2f} / {bv['variance']:.2f} / {bv['sd']:.2f} / {bv['cv']:.1%} | "
                f"{bv['min']}–{bv['max']} | {result['promoted']:,} | {result['demoted']:,} |"
            )
        lines += [
            "",
            "The floor variance is the blind spot: it expands and contracts directly with run loudness. A budget is nearly flat, falling below K only when the ≥2 candidate pool itself is short.",
            "",
            "### Sensitivity: K ∈ {10, 15, 20, 25}",
            "",
            "| Consumer | Floor | K | Budget-selected | PROMOTED | PROMOTED score 3–5 | DEMOTED |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, floor in CONSUMERS:
            for k in K_VALUES:
                result = era["consumers"][name]["sensitivity"][str(k)]
                lines.append(
                    f"| {name} | {floor:g} | {k} | {result['selected']:,} | {result['promoted']:,} | "
                    f"{result['promoted_3_5']:,} | {result['demoted']:,} |"
                )
        lines += [
            "",
            f"### PROMOTED evidence at top-{REFERENCE_K}",
            "",
            "#### Score histogram",
            "",
            "| Consumer | 2–<3 | 3–<4 | 4–<5 | 5–<6 | 6–<7 | Other | Total |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, _floor in CONSUMERS:
            result = era["consumers"][name]["sensitivity"][str(REFERENCE_K)]
            hist = result["score_hist"]
            lines.append(
                f"| {name} | {hist.get('2–<3', 0)} | {hist.get('3–<4', 0)} | "
                f"{hist.get('4–<5', 0)} | {hist.get('5–<6', 0)} | {hist.get('6–<7', 0)} | "
                f"{hist.get('other', 0)} | {result['promoted']:,} |"
            )
        lines += [
            "",
            "#### Category mix",
            "",
            "| Consumer | PROMOTED | Category mix (top six) |",
            "|---|---:|---|",
        ]
        for name, _floor in CONSUMERS:
            result = era["consumers"][name]["sensitivity"][str(REFERENCE_K)]
            lines.append(f"| {name} | {result['promoted']:,} | {_fmt_mix(result['category_mix'], result['promoted'])} |")
        lines += ["", f"### DEMOTED examples at top-{REFERENCE_K}", ""]
        for name, _floor in CONSUMERS:
            result = era["consumers"][name]["sensitivity"][str(REFERENCE_K)]
            lines.append(f"**{name}: {result['demoted']:,} demoted across this set.**")
            if result["demoted_examples"]:
                for row in result["demoted_examples"]:
                    lines.append(f"- `{_run_label(row['run'])}` · score {row['score']:g} · {row['title']}")
            else:
                lines.append("- No above-floor item was displaced at this K.")
            lines.append("")

        reference_example_count = len(promoted_examples(era, REFERENCE_K, limit=100_000))
        examples = promoted_examples(era, EXAMPLE_K)
        lines += [
            "### Ten concrete PROMOTED score-3-to-5 examples",
            "",
            f"These are ordinary, non-save items selected at K={EXAMPLE_K} in the sensitivity replay but missed by at least one current floor. K={EXAMPLE_K} is used here because this set's reference top-{REFERENCE_K} contains {reference_example_count} unique promoted score-3-to-5 items.",
            "",
            "| # | Score | Captured | Kind | Consumer(s) | Title |",
            "|---:|---:|---|---|---|---|",
        ]
        for index, row in enumerate(examples, 1):
            item: ScoredItem = row["item"]
            consumers = ", ".join(row["consumers"])
            safe_title = item.title.replace("|", "\\|")
            lines.append(
                f"| {index} | {item.score:g} | {item.captured_at.isoformat()} | {item.source_kind} | {consumers} | {safe_title} |"
            )
        if len(examples) < 10:
            lines.append(f"| — | — | — | — | — | Only {len(examples)} qualifying unique examples existed. |")
        lines.append("")

    lines += [
        "## Read-only and reproducibility evidence",
        "",
        "The script opens SQLite with `mode=ro`; it aborts if any table count changes during the run. Counts observed:",
        "",
        "| Table | Before | After | Delta |",
        "|---|---:|---:|---:|",
    ]
    for table, before in data["counts_before"].items():
        after = data["counts_after"][table]
        lines.append(f"| {table} | {before:,} | {after:,} | {after - before:+d} |")
    digest = data["analysis_sha256"]
    prior_digest = data.get("verified_prior_hash")
    if prior_digest:
        lines += [
            "",
            "Two actual consecutive invocations produced the same canonical analysis hash:",
            "",
            "```text",
            f"prior invocation analysis_sha256={prior_digest}",
            f"current invocation analysis_sha256={digest}",
            "```",
        ]
    else:
        lines += [
            "",
            f"Current invocation only: `analysis_sha256={digest}`. Pass a prior invocation's hash with `--verified-prior-hash` to attest a rerun.",
        ]
    test_evidence = str(data.get("test_evidence") or "").strip()
    if test_evidence:
        lines += [
            "",
            "Focused test command/output captured after implementation:",
            "",
            "```text",
            test_evidence,
            "```",
        ]
    lines.append("")
    return "\n".join(lines)


def build_data(db_path: Path, days: int = DAYS, split: datetime | None = None) -> dict[str, Any]:
    counts_before = database_row_counts(db_path)
    eligible, excluded, total_items = load_snapshot(db_path)
    final_window = latest_collection_window(db_path)
    cohorts, start, end = reconstruct_cohorts(eligible, days, final_window_start=final_window)
    in_window = [item for cohort in cohorts for item in cohort.items]
    eras = analyse(cohorts, split)
    core: dict[str, Any] = {
        "db_path": str(db_path),
        "days": days,
        "start": start,
        "end": end,
        "total_items": total_items,
        "eligible_all": len(eligible),
        "in_window_items": len(in_window),
        "excluded": excluded,
        "cohorts": cohorts,
        "eras": eras,
        "split": split,
        "counts_before": counts_before,
    }
    core["analysis_sha256"] = analysis_hash(core)
    counts_after = database_row_counts(db_path)
    if counts_after != counts_before:
        raise RuntimeError(f"database row counts changed during read-only replay: {counts_before} -> {counts_after}")
    core["counts_after"] = counts_after
    return core


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=paths.db_path())
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--report", type=Path, default=paths.state_dir() / "budget-backtest.md")
    parser.add_argument("--verified-prior-hash", help="analysis hash printed by an actual prior invocation")
    parser.add_argument("--test-evidence", type=Path, help="captured focused-test command output to embed")
    parser.add_argument("--split-date", type=parse_split_date,
                        help="ISO date/datetime (UTC): report runs before and from it separately")
    args = parser.parse_args()
    data = build_data(args.db, args.days, args.split_date)
    if args.verified_prior_hash:
        if args.verified_prior_hash != data["analysis_sha256"]:
            raise RuntimeError(
                f"prior analysis hash differs: {args.verified_prior_hash} != {data['analysis_sha256']}"
            )
        data["verified_prior_hash"] = args.verified_prior_hash
    if args.test_evidence:
        data["test_evidence"] = args.test_evidence.read_text(encoding="utf-8")
    report = render_report(data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(f"analysis_sha256={data['analysis_sha256']}")
    print(f"report_sha256={hashlib.sha256(report.encode()).hexdigest()}")
    print(f"items={data['in_window_items']} cohorts={len(data['cohorts'])}")
    print(f"db_rows_before={sum(data['counts_before'].values())} db_rows_after={sum(data['counts_after'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
