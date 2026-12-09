#!/usr/bin/env python3
"""Compare a scoring model with the scores already in the store. Read-only on the store.

Re-scores a stratified sample of recently scored items (and the items behind Inbox results you
acted on or dismissed) with the configured scoring role, or with ``--model``/``--backend`` for a
candidate, then reports agreement with the stored scores and how well each separates your own
approvals from dismissals:

    python3 scripts/scorer_eval.py --model vendor/candidate-2026-01-01 --sample 60

Every call is metered under purpose ``scorer_eval`` (``scripts/usage_report.py``); the report
includes the cost the API reported, if any. The sample size bounds the spend: about
``sample / SCORER_BATCH_SIZE`` batch calls plus single-item retries and the outcome cohort.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intel import llm_backend, paths  # noqa: E402
from intel.envfile import load_settings  # noqa: E402
from intel.schema import IntelItem, model_input_allowed  # noqa: E402
from intel.scorer import BackendClient, ProfileScorer  # noqa: E402
from intel.store import ItemStore  # noqa: E402
from intel.usage_report import load_rows, row_cost  # noqa: E402

EVAL_PURPOSE = "scorer_eval"
Result = tuple[float, str, str]

_POSITIVE_INBOX_ACTIONS = {
    "acknowledge",
    "install",
    "keep",
    "queue",
    "send_candidate",
    "track",
}


def _inbox_outcome_items(
    store: ItemStore, *, limit_per_outcome: int = 1000
) -> list[tuple[str, IntelItem]]:
    """Build the human-outcome cohort from unified Inbox results and their evidence.

    A dismissed result is negative. Only a completed action is positive;
    merely opening or marking a result seen is not an approval. Evidence that received conflicting
    outcomes is excluded rather than training both sides of the comparison.
    """
    labels: dict[str, set[str]] = {}
    items: dict[str, IntelItem] = {}
    order: list[str] = []
    for result in store.list_inbox_results(scope="all", review_state=None, limit=5000):
        outcome = ""
        if result.get("review_state") == "dismissed":
            outcome = "dismissed"
        elif any(
            action.get("delivery_state") == "succeeded"
            and action.get("action_kind") in _POSITIVE_INBOX_ACTIONS
            for action in result.get("actions", [])
        ):
            outcome = "approved"
        if not outcome:
            continue
        for evidence in result.get("evidence", []):
            item_id = str(evidence.get("item_id") or "")
            if not item_id:
                continue
            item = items.get(item_id)
            if item is None:
                item = store.get_item(item_id, for_model=True)
                if item is None:
                    continue
                items[item_id] = item
                order.append(item_id)
            labels.setdefault(item_id, set()).add(outcome)

    rows: list[tuple[str, IntelItem]] = []
    for outcome in ("approved", "dismissed"):
        accepted = [
            item_id for item_id in order
            if labels.get(item_id) == {outcome}
        ][:max(0, limit_per_outcome)]
        rows.extend((outcome, items[item_id]) for item_id in accepted)
    return rows


def mean_absolute_error(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("MAE requires equal, non-empty sequences")
    return sum(abs(a - b) for a, b in zip(left, right)) / len(left)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman_rank(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman requires equal sequences with at least two values")
    a, b = _ranks(left), _ranks(right)
    a_mean, b_mean = statistics.mean(a), statistics.mean(b)
    numerator = sum((x - a_mean) * (y - b_mean) for x, y in zip(a, b))
    denominator = math.sqrt(
        sum((x - a_mean) ** 2 for x in a) * sum((y - b_mean) ** 2 for y in b)
    )
    return numerator / denominator if denominator else 0.0


def threshold_flip_count(left: Sequence[float], right: Sequence[float], floor: float) -> int:
    if len(left) != len(right):
        raise ValueError("flip count requires equal sequences")
    return sum((a >= floor) != (b >= floor) for a, b in zip(left, right))


def topic_agreement(left: Sequence[str], right: Sequence[str]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("topic agreement requires equal, non-empty sequences")
    return sum(a == b for a, b in zip(left, right)) / len(left)


def rank_auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Probability a random positive outranks a random negative; ties count as one half."""
    if not positive or not negative:
        raise ValueError("AUC requires both classes")
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def score_band(score: float) -> str:
    if score < 3:
        return "0-2.9"
    if score < 4:
        return "3-3.9"
    if score < 6:
        return "4-5.9"
    if score < 7:
        return "6-6.9"
    return "7-10"


def item_category(item: IntelItem) -> str:
    return str(item.provenance.get("topic_tag") or "uncategorized")


def _stored(item: IntelItem) -> float | None:
    value = item.scores.get("relevance_to_me")
    return float(value) if isinstance(value, (int, float)) else None


def stratified_recent_sample(
    items: Sequence[IntelItem], size: int, *, seed: int = 20260728, recent_pool: int = 3000
) -> list[IntelItem]:
    """Round-robin across source kind × stored topic category × score band; at most ``size``."""
    eligible = [
        item
        for item in items[:recent_pool]
        if model_input_allowed(item.source, item.source_kind) and _stored(item) is not None
    ]
    strata: dict[tuple[str, str, str], list[IntelItem]] = collections.defaultdict(list)
    for item in eligible:
        key = (item.source_kind, item_category(item), score_band(_stored(item)))
        strata[key].append(item)
    rng = random.Random(seed)
    keys = list(strata)
    rng.shuffle(keys)
    keys.sort(key=lambda key: len(strata[key]), reverse=True)
    selected: list[IntelItem] = []
    while keys and len(selected) < size:
        remaining = []
        for key in keys:
            bucket = strata[key]
            if bucket and len(selected) < size:
                selected.append(bucket.pop(0))
            if bucket:
                remaining.append(key)
        keys = remaining
    return selected


def score_items(
    scorer: ProfileScorer, items: Sequence[IntelItem], *, batch_size: int, concurrency: int
) -> tuple[dict[str, Result], int]:
    """Fresh ``(score, reason, tag)`` per item id, batched like the live scorer, plus a failure
    count. Batch entries the model dropped are retried one at a time, as in ``score_store``."""
    size = max(1, batch_size)
    chunks = [items[offset:offset + size] for offset in range(0, len(items), size)]
    results: dict[str, Result] = {}
    failures = 0

    def run_chunk(chunk: Sequence[IntelItem]) -> tuple[dict[str, Result], int]:
        try:
            parsed = scorer._score_chunk(chunk)
        except Exception:  # noqa: BLE001 — a failed batch falls back to single items
            parsed = {}
        out: dict[str, Result] = {}
        failed = 0
        for index, item in enumerate(chunk, 1):
            result = parsed.get(index)
            if result is None:
                try:
                    result = scorer.score(item)
                except Exception:  # noqa: BLE001 — counted, reported, never fatal
                    failed += 1
                    continue
            out[item.id] = result
        return out, failed

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for future in as_completed([pool.submit(run_chunk, chunk) for chunk in chunks]):
            chunk_results, chunk_failures = future.result()
            results.update(chunk_results)
            failures += chunk_failures
    return results, failures


def agreement(items: Sequence[IntelItem], fresh: dict[str, Result],
              floors: dict[str, float]) -> dict[str, Any]:
    """Stored vs fresh scores over the items scored both ways."""
    both = [item for item in items if item.id in fresh and _stored(item) is not None]
    if not both:
        return {"n": 0}
    stored = [_stored(item) for item in both]
    new = [fresh[item.id][0] for item in both]
    grouped: dict[str, list[IntelItem]] = collections.defaultdict(list)
    for item in both:
        grouped[item_category(item)].append(item)
    categories = []
    for category, group in grouped.items():
        s = [_stored(item) for item in group]
        f = [fresh[item.id][0] for item in group]
        categories.append({
            "category": category, "n": len(group), "mae": mean_absolute_error(f, s),
            "spearman": spearman_rank(f, s) if len(group) > 1 else None,
        })
    return {
        "n": len(both),
        "mae": mean_absolute_error(new, stored),
        "spearman": spearman_rank(new, stored) if len(both) > 1 else None,
        "mean_shift": statistics.mean(new) - statistics.mean(stored),
        "topic_agreement": topic_agreement(
            [item_category(item) for item in both], [fresh[item.id][2] or "uncategorized"
                                                    for item in both]),
        "floors": {
            name: {"floor": floor, "flips": threshold_flip_count(new, stored, floor)}
            for name, floor in floors.items()
        },
        "categories": sorted(categories, key=lambda row: (-row["n"], row["category"])),
    }


def behavior_stats(
    approved_ids: Sequence[str], dismissed_ids: Sequence[str], scores: dict[str, float],
) -> dict[str, float] | None:
    """How well ``scores`` separate approved from dismissed items; None without both classes."""
    approved = [scores[item_id] for item_id in approved_ids if item_id in scores]
    dismissed = [scores[item_id] for item_id in dismissed_ids if item_id in scores]
    if not approved or not dismissed:
        return None
    return {
        "approved_n": len(approved),
        "dismissed_n": len(dismissed),
        "approved_mean": statistics.mean(approved),
        "dismissed_mean": statistics.mean(dismissed),
        "mean_gap": statistics.mean(approved) - statistics.mean(dismissed),
        "auc": rank_auc(approved, dismissed),
    }


def meter_summary(since: datetime, path: Path | None = None) -> dict[str, Any]:
    rows = [row for row in load_rows(path, since=since) if row.get("purpose") == EVAL_PURPOSE]
    costs = [row_cost(row) for row in rows]
    return {
        "calls": len(rows),
        "failed": sum(row.get("ok") is False for row in rows),
        "costed_calls": sum(cost is not None for cost in costs),
        "cost": sum(cost for cost in costs if cost is not None),
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in rows),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in rows),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(data: dict[str, Any]) -> str:
    live, meter = data["agreement"], data["meter"]
    lines = [
        "# Scorer evaluation",
        "",
        f"- Date: {data['date']}",
        f"- Candidate: backend `{data['backend']}`, model `{data['model'] or '(CLI default)'}`",
        f"- Store: `{data['db_path']}` (read-only); sample {data['sample_n']} of the "
        f"{data['recent_pool']} most recent scored items, stratified by source kind × topic × "
        f"score band; batches of {data['batch_size']}, concurrency {data['concurrency']}",
        f"- Items that failed to score: {data['failures']}",
        f"- Calls: {meter['calls']} ({meter['failed']} failed), tokens "
        f"{meter['prompt_tokens']:,} in / {meter['completion_tokens']:,} out, reported cost "
        + (f"${meter['cost']:.4f}" + (" (some calls without cost)"
                                      if meter['costed_calls'] < meter['calls'] else "")
           if meter["costed_calls"] else "n/a"),
        "",
        "## Agreement with stored scores",
        "",
    ]
    if not live["n"]:
        lines.append("No sampled item was scored both ways.")
    else:
        lines += [
            "| Metric | Value |",
            "|---|---:|",
            f"| Items | {live['n']} |",
            f"| Mean absolute difference | {live['mae']:.3f} |",
            f"| Spearman rank correlation | {_fmt(live['spearman'])} |",
            f"| Mean shift (candidate − stored) | {live['mean_shift']:+.2f} |",
            f"| Same topic tag | {live['topic_agreement']:.1%} |",
        ]
        for name, row in live["floors"].items():
            lines.append(f"| {name} floor {row['floor']:g}: items crossing it | {row['flips']} |")
        lines += ["", "| Category | n | MAE | Spearman |", "|---|---:|---:|---:|"]
        for row in live["categories"]:
            lines.append(f"| {row['category']} | {row['n']} | {row['mae']:.3f} | "
                         f"{_fmt(row['spearman'])} |")
    lines += ["", "## Your outcomes", ""]
    behavior = data["behavior"]
    if behavior["stored"] is None or behavior["candidate"] is None:
        lines.append("Not enough acted-on and dismissed Inbox results to compare.")
    else:
        lines += [
            "AUC is the chance an item you acted on outranks one you dismissed (0.5 = chance).",
            "",
            "| Scores | Acted on (n, mean) | Dismissed (n, mean) | Gap | AUC |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, key in (("stored", "stored"), ("candidate", "candidate")):
            b = behavior[key]
            lines.append(f"| {label} | {b['approved_n']}, {b['approved_mean']:.2f} | "
                         f"{b['dismissed_n']}, {b['dismissed_mean']:.2f} | {b['mean_gap']:+.2f} | "
                         f"{b['auc']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    load_settings(ROOT)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", help="candidate model ID (sets SCORING_MODEL for this run)")
    parser.add_argument("--backend", choices=llm_backend.BACKENDS,
                        help="candidate backend (sets SCORING_BACKEND for this run)")
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--outcomes", type=int, default=40,
                        help="max acted-on and max dismissed Inbox items to add (0 = none)")
    parser.add_argument("--recent-pool", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--db", type=Path, default=paths.db_path())
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/profile.md")
    parser.add_argument("--report", type=Path, default=paths.state_dir() / "scorer-eval.md")
    args = parser.parse_args(argv)

    if args.model:
        os.environ["SCORING_MODEL"] = args.model
    if args.backend:
        os.environ["SCORING_BACKEND"] = args.backend
    problem = llm_backend.configuration_error(llm_backend.SCORING)
    if problem:
        print(f"scoring role not configured: {problem}", file=sys.stderr)
        return 2
    batch_size = int(os.environ.get("SCORER_BATCH_SIZE", "8"))
    concurrency = int(os.environ.get("SCORER_CONCURRENCY", "4"))
    floors = {"Newsletter": float(os.environ.get("NEWSLETTER_FLOOR", "6")),
              "Inbox analysis": float(os.environ.get("INBOX_ANALYSIS_FLOOR", "2.0"))}

    store = ItemStore(args.db, read_only=True)
    try:
        sample = stratified_recent_sample(
            store.list_items(limit=args.recent_pool, for_model=True), args.sample,
            seed=args.seed, recent_pool=args.recent_pool)
        outcomes = _inbox_outcome_items(store, limit_per_outcome=args.outcomes)
    finally:
        store.close()
    union = list({item.id: item for item in [*sample, *(item for _, item in outcomes)]}.values())
    if not union:
        print("no scored items to evaluate", file=sys.stderr)
        return 1

    started = datetime.now(timezone.utc)
    scorer = ProfileScorer.from_path(BackendClient(purpose=EVAL_PURPOSE), args.profile)
    fresh, failures = score_items(scorer, union, batch_size=batch_size, concurrency=concurrency)

    approved = [item.id for outcome, item in outcomes if outcome == "approved"]
    dismissed = [item.id for outcome, item in outcomes if outcome == "dismissed"]
    stored_scores = {item.id: _stored(item) for item in union if _stored(item) is not None}
    data = {
        "date": started.date().isoformat(),
        "backend": llm_backend.backend(llm_backend.SCORING),
        "model": llm_backend.model(llm_backend.SCORING),
        "db_path": str(args.db),
        "recent_pool": args.recent_pool,
        "sample_n": len(sample),
        "batch_size": batch_size,
        "concurrency": concurrency,
        "failures": failures,
        "agreement": agreement(sample, fresh, floors),
        "behavior": {
            "stored": behavior_stats(approved, dismissed, stored_scores),
            "candidate": behavior_stats(approved, dismissed,
                                        {k: v[0] for k, v in fresh.items()}),
        },
        "meter": meter_summary(started),
    }
    report = render_report(data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    print(f"REPORT: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
