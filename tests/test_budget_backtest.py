from __future__ import annotations

import importlib.util
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from intel.schema import IntelItem


SPEC = importlib.util.spec_from_file_location(
    "budget_backtest", Path(__file__).resolve().parents[1] / "scripts/budget_backtest.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load scripts/budget_backtest.py")
budget_backtest = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = budget_backtest
SPEC.loader.exec_module(budget_backtest)

UTC = timezone.utc


def scored(
    native_id: str,
    score: float,
    *,
    captured_at: datetime | None = None,
    source: str = "feed",
    kind: str = "rss",
    category: str = "ai",
) -> IntelItem:
    return IntelItem(
        source=source,
        source_kind=kind,
        native_id=native_id,
        title=f"Title {native_id}",
        url=f"https://example.com/{native_id}",
        captured_at=captured_at or datetime(2026, 7, 28, 6, tzinfo=UTC),
        scores={"relevance_to_me": score},
        provenance={"topic_tag": category},
    )


class BudgetBacktestTests(unittest.TestCase):
    def test_run_window_boundaries_and_exact_span(self):
        self.assertEqual(
            budget_backtest.run_window_start(datetime(2026, 7, 28, 11, 59, tzinfo=UTC)),
            datetime(2026, 7, 28, 0, tzinfo=UTC),
        )
        self.assertEqual(
            budget_backtest.run_window_start(datetime(2026, 7, 28, 12, 0, tzinfo=UTC)),
            datetime(2026, 7, 28, 12, tzinfo=UTC),
        )
        items, _ = budget_backtest.eligible_scored_items(
            [scored("newest", 5, captured_at=datetime(2026, 7, 27, 18, tzinfo=UTC))]
        )
        cohorts, start, end = budget_backtest.reconstruct_cohorts(
            items, days=14, final_window_start=datetime(2026, 7, 28, 12, tzinfo=UTC)
        )
        self.assertEqual(len(cohorts), 28)
        self.assertEqual(end - start, budget_backtest.timedelta(days=14))
        self.assertEqual(end, datetime(2026, 7, 29, 0, tzinfo=UTC))
        self.assertEqual(cohorts[-1].items, ())

    def test_budget_selection_promotes_and_demotes(self):
        items, _ = budget_backtest.eligible_scored_items(
            [scored(str(index), score) for index, score in enumerate((8, 7, 6, 5, 4, 3.5, 2.5, 1))]
        )
        cohort = budget_backtest.Cohort(
            datetime(2026, 7, 28, 0, tzinfo=UTC),
            tuple(sorted(items, key=lambda item: (-item.score, item.captured_at, item.id))),
        )
        quiet = budget_backtest.select(cohort, floor=4, k=7)
        self.assertEqual([item.score for item in quiet.promoted], [3.5, 2.5])
        self.assertEqual(budget_backtest._score_hist(quiet.promoted), {"2–<3": 1, "3–<4": 1})
        self.assertEqual(quiet.demoted, ())

        loud = budget_backtest.select(cohort, floor=4, k=2)
        self.assertEqual(loud.promoted, ())
        self.assertEqual([item.score for item in loud.demoted], [6, 5, 4])

    def test_ties_are_deterministic(self):
        items = [
            budget_backtest.ScoredItem("b", "B", "rss", datetime(2026, 7, 28, 6, tzinfo=UTC), 5, "ai"),
            budget_backtest.ScoredItem("a", "A", "rss", datetime(2026, 7, 28, 6, tzinfo=UTC), 5, "ai"),
        ]
        cohorts, _start, _end = budget_backtest.reconstruct_cohorts(items, days=1)
        self.assertEqual([item.id for item in cohorts[-1].items], ["a", "b"])
        self.assertEqual([item.id for item in budget_backtest.select(cohorts[-1], 4, 1).selected], ["a"])

    def test_source_save_and_unscored_exclusions(self):
        items, excluded = budget_backtest.eligible_scored_items(
            [
                scored("ordinary", 5),
                scored("save", 9, kind="x_bookmark"),
                scored("disguised-save", 9, source="sessions", kind="x_bookmark"),
                scored("disguised-feed", 9, kind="miner"),
                IntelItem(
                    source="feed", source_kind="rss", native_id="raw", title="raw",
                    url="https://example.com/raw",
                ),
            ]
        )
        self.assertEqual([item.title for item in items], ["Title ordinary"])
        self.assertEqual(
            excluded,
            {"blocked_model_source": 2, "deliberate_saves": 1, "not_personally_scored": 1},
        )

    def test_report_is_deterministic_and_complete(self):
        items, excluded = budget_backtest.eligible_scored_items(
            [scored(str(index), score) for index, score in enumerate((8, 7, 6, 5, 4, 3, 2))]
        )
        cohorts, start, end = budget_backtest.reconstruct_cohorts(items, days=1)
        core = {
            "db_path": "state/intel.sqlite3",
            "days": 1,
            "start": start,
            "end": end,
            "total_items": len(items),
            "eligible_all": len(items),
            "in_window_items": len(items),
            "excluded": excluded,
            "cohorts": cohorts,
            "eras": budget_backtest.analyse(cohorts),
            "counts_before": {"items": 7},
        }
        core["analysis_sha256"] = budget_backtest.analysis_hash(core)
        core["counts_after"] = {"items": 7}
        left = budget_backtest.render_report(core)
        right = budget_backtest.render_report(core)
        self.assertEqual(left, right)
        for expected in (
            "Window rule",
            "Sensitivity: K ∈ {10, 15, 20, 25}",
            "PROMOTED evidence",
            "DEMOTED examples",
            "Ten concrete PROMOTED",
            "All runs are reported as one set",
            "## Results: all runs",
            "Delta",
            core["analysis_sha256"],
        ):
            self.assertIn(expected, left)

    def test_split_date_reports_each_side_separately(self):
        split = budget_backtest.parse_split_date("2026-07-28")
        self.assertEqual(split, datetime(2026, 7, 28, tzinfo=UTC))
        self.assertEqual(budget_backtest.parse_split_date("2026-07-28T12:00:00+02:00"),
                         datetime(2026, 7, 28, 10, tzinfo=UTC))
        items, excluded = budget_backtest.eligible_scored_items([
            scored("early", 6, captured_at=datetime(2026, 7, 27, 6, tzinfo=UTC)),
            scored("late-a", 7, captured_at=datetime(2026, 7, 28, 6, tzinfo=UTC)),
            scored("late-b", 5, captured_at=datetime(2026, 7, 28, 18, tzinfo=UTC)),
        ])
        cohorts, start, end = budget_backtest.reconstruct_cohorts(
            items, days=2, final_window_start=datetime(2026, 7, 28, 12, tzinfo=UTC))
        eras = budget_backtest.analyse(cohorts, split)
        before, after = (eras[name] for name in budget_backtest.era_names(split))
        self.assertEqual((before["items"], after["items"]), (1, 2))
        self.assertEqual(before["runs"] + after["runs"], len(cohorts))
        whole = budget_backtest.analyse(cohorts)
        self.assertEqual(list(whole), ["all runs"])
        self.assertEqual(whole["all runs"]["items"], 3)
        core = {
            "db_path": "db", "days": 2, "start": start, "end": end, "total_items": 3,
            "eligible_all": 3, "in_window_items": 3, "excluded": excluded, "cohorts": cohorts,
            "eras": eras, "split": split, "counts_before": {}, "counts_after": {},
            "analysis_sha256": "hash",
        }
        report = budget_backtest.render_report(core)
        self.assertIn("Split at `2026-07-28T00:00:00+00:00`", report)
        self.assertIn("## Results: before 2026-07-28T00:00:00+00:00", report)
        self.assertIn("## Results: from 2026-07-28T00:00:00+00:00", report)


if __name__ == "__main__":
    unittest.main()
