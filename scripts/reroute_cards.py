#!/usr/bin/env python3
"""Re-route unreviewed automatic Inbox candidates to another project and Focus area (type).

The plan is a JSON list of ``{"result_id", "destination", "focus_area"}`` (``focus_area`` null
keeps the card's area; optional ``title``/``why`` are review notes and ignored). A row that names
the card's current project and no area changes nothing and is skipped; a new area within the same
project is refused (its filed entry is not rewritten). Default is a dry run: a
per-destination/per-area summary and the cards that would be refused, with no writes. ``--apply``
re-routes each card
(``ItemStore.reroute_result``), withdraws its earlier ``docs/WIRELINE.md`` entries elsewhere and
files it in the new project's list (``send_project_candidate``), one line per card.

    PYTHONPATH=src python3 scripts/reroute_cards.py --plan /tmp/plan.json
    PYTHONPATH=src python3 scripts/reroute_cards.py --plan /tmp/plan.json --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))

from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


def _load_plan(path: Path) -> list[dict]:
    """Validated plan rows; raises ValueError naming the first bad row."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(rows, list):
        raise ValueError(f"{path}: the plan must be a JSON list")
    plan, seen = [], set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or set(row) - {"result_id", "destination", "focus_area",
                                                    "title", "why"}:
            raise ValueError(f"{path}: row {index} must have only result_id, destination, "
                             "focus_area (and optional title, why)")
        result_id, destination = row.get("result_id"), row.get("destination")
        area = row.get("focus_area")
        if not (isinstance(result_id, str) and result_id.strip()
                and isinstance(destination, str) and destination.strip()):
            raise ValueError(f"{path}: row {index} needs non-blank result_id and destination")
        if area is not None and not (isinstance(area, str) and area.strip()):
            raise ValueError(f"{path}: row {index} focus_area must be a key or null")
        if result_id.strip() in seen:
            raise ValueError(f"{path}: row {index} repeats {result_id.strip()}")
        seen.add(result_id.strip())
        plan.append({"result_id": result_id.strip(), "destination": destination.strip(),
                     "focus_area": area.strip() if area else None})
    return plan


def _refusal(store, row: dict, *, projects, targets, area_keys) -> str:
    """Why the card cannot be re-routed as planned, or "" when it can."""
    from intel.project_delivery import target_for_project

    result = store.get_inbox_result(row["result_id"])
    if result is None:
        return "unknown card"
    if result["review_state"] != "new" or result["route_mode"] != "auto_candidate":
        return (f"not an unreviewed automatic candidate "
                f"({result['review_state']}, {result['route_mode']})")
    if row["destination"] not in projects or target_for_project(targets, row["destination"]) is None:
        return f"no discovered ACTIVE project {row['destination']!r}"
    if row["focus_area"] is not None and row["focus_area"] not in area_keys:
        return f"unknown Focus area {row['focus_area']!r}"
    if row["destination"] == result["suggested_destination"]:
        return "already in that project: a new type alone would not rewrite its filed entry"
    return ""


def _apply(store, row: dict, *, targets) -> tuple[bool, str]:
    """Re-route one card, withdraw its other list entries, file it in the new project."""
    from intel.project_delivery import target_for_project
    from intel.result_actions import send_project_candidate, withdraw_result_deliveries

    target = target_for_project(targets, row["destination"])
    if not store.reroute_result(row["result_id"], destination=row["destination"],
                                focus_area=row["focus_area"]):
        return False, "refused: no longer an unreviewed automatic candidate, or its new type is taken"
    notes, ok = [], True
    for withdrawn in withdraw_result_deliveries(
        store, row["result_id"], targets=targets, keep_destination=target.key, actor="operator",
    ):
        ok = ok and withdrawn.ok
        notes.append(withdrawn.message)
    sent = send_project_candidate(store, row["result_id"], target=target, actor="reroute")
    notes.append(sent.message)
    return ok and sent.ok, "; ".join(notes)


def main(argv: list[str] | None = None) -> int:
    load_settings(STACK_ROOT)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True, help="JSON list of re-routes")
    parser.add_argument("--apply", action="store_true",
                        help="re-route, withdraw and re-file; default is a read-only dry run")
    args = parser.parse_args(argv)
    try:
        plan = _load_plan(args.plan)
    except ValueError as exc:
        parser.error(str(exc))

    from intel.focus import load_focus_registry
    from intel.brief_engine import project_routing
    from intel.inbox_analysis import analysis_lock
    from intel import paths
    from intel.store import ItemStore

    area_keys = set(load_focus_registry().keys)
    routing = project_routing()
    store = ItemStore(paths.db_path(), read_only=not args.apply)
    try:
        unchanged = {
            row["result_id"] for row in plan
            if row["focus_area"] is None
            and (store.get_inbox_result(row["result_id"]) or {}).get("suggested_destination")
            == row["destination"]
        }
        if unchanged:
            print(f"[reroute] {len(unchanged)} card(s) already in their planned project; skipped")
            plan = [row for row in plan if row["result_id"] not in unchanged]
        refused = {}
        for row in plan:
            reason = _refusal(store, row, projects=routing.projects, targets=routing.targets,
                              area_keys=area_keys)
            if reason:
                refused[row["result_id"]] = reason
        if not args.apply:
            summary: dict[str, Counter] = defaultdict(Counter)
            for row in plan:
                if row["result_id"] in refused:
                    continue
                current = store.result_focus_areas(row["result_id"])
                area = row["focus_area"] or (current[0] if current else "(no area)")
                summary[row["destination"]][area] += 1
            for destination in sorted(summary):
                areas = ", ".join(f"{area} {count}" for area, count in sorted(summary[destination].items()))
                print(f"[reroute] {destination}: {sum(summary[destination].values())} ({areas})")
            for result_id, reason in refused.items():
                print(f"[reroute] refused {result_id}: {reason}")
            print(f"[reroute] dry run: {len(plan) - len(refused)} of {len(plan)} card(s) would be "
                  "re-routed; nothing written (use --apply)")
            return int(bool(refused))
        done = 0
        with analysis_lock(paths.state_dir()):
            for row in plan:
                result_id = row["result_id"]
                if result_id in refused:
                    print(f"[reroute] FAILED {result_id}: {refused[result_id]}")
                    continue
                ok, message = _apply(store, row, targets=routing.targets)
                done += ok
                area = row["focus_area"] or "area unchanged"
                print(f"[reroute] {'ok' if ok else 'FAILED'} {result_id} → "
                      f"{row['destination']} ({area}): {message}")
        print(f"[reroute] {done} of {len(plan)} card(s) re-routed and re-filed")
        return int(done != len(plan))
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
