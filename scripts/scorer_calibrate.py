#!/usr/bin/env python3
"""Re-score operator-flagged items against the CURRENT configs/profile.md — a quick calibration check.

Run after editing the scoring rubric (profile.md / SCORER_SYSTEM) to confirm the items you flagged as
"scored too low" now clear the digest threshold. Read-only on the store; one cheap scorer call per item.

    python3 scripts/scorer_calibrate.py title-substring [title-substring ...]

Pass one or more title substrings of the items you flagged. Exit code is non-zero if any checked
item is still below the target band (default 6; override with CALIBRATE_TARGET).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)

def calibration_target() -> float:
    return float(os.getenv("CALIBRATE_TARGET", "6"))


def select_calibration_items(store, *, matches, max_items: int | None = None):
    """Return the existing newest-first calibration matches."""

    if max_items is None:
        max_items = int(os.getenv("CALIBRATE_MAX", "15"))
    if max_items <= 0:
        return []

    subs = [s.lower() for s in matches]
    selected = []
    seen: set[str] = set()
    for item in store.list_items(limit=4000, for_model=True):
        title = item.title or ""
        if (
            item.id in seen
            or not any(sub in title.lower() for sub in subs)
        ):
            continue
        seen.add(item.id)
        selected.append(item)
        if len(selected) >= max_items:
            break
    return selected


def main() -> int:
    load_settings(STACK_ROOT)
    from intel import paths
    from intel.store import ItemStore
    from intel.scorer import BackendClient, ProfileScorer

    matches = sys.argv[1:]
    if not matches:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    target = calibration_target()
    store = ItemStore(paths.db_path(), read_only=True)
    scorer = ProfileScorer.from_path(BackendClient(), STACK_ROOT / "configs/profile.md")

    items = select_calibration_items(store, matches=matches)
    low = 0
    for it in items:
        title = it.title or ""
        old = it.scores.get("relevance_to_me")
        try:
            new, reason, _tag = scorer.score(it)
        except Exception as exc:
            print(f"  ERR {title[:60]}: {exc!r}")
            continue
        below = new < target
        low += below
        mark = "  <-- still below target" if below else ""
        old_s = f"{old:.0f}" if isinstance(old, (int, float)) else "?"
        print(f"[{old_s} -> {new:.0f}] {it.source_kind}: {title[:68]}{mark}")
        print(f"    {reason[:150]}")
    print(f"\n{len(items)} item(s) checked · {low} below target {target:g}")
    return 1 if low else 0


if __name__ == "__main__":
    raise SystemExit(main())
