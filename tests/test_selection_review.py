"""Tests for the selection-review comparison and rendering — pure logic, no model call."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

from intel.schema import IntelItem

SPEC = importlib.util.spec_from_file_location(
    "selection_review", Path(__file__).resolve().parents[1] / "scripts/selection_review.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load scripts/selection_review.py")
selection_review = importlib.util.module_from_spec(SPEC)
sys.modules["selection_review"] = selection_review   # dataclasses resolve annotations via sys.modules
SPEC.loader.exec_module(selection_review)


def _item(native_id: str, score: float, *, title: str = "", kind: str = "rss") -> IntelItem:
    item = IntelItem(
        source="rss",
        source_kind=kind,
        native_id=native_id,
        title=title or f"Item {native_id}",
        url=f"https://example/{native_id}",
    )
    item.scores = {"relevance_to_me": score}
    return item


def _pick(item: IntelItem, rank: int, *, tags=("actionable",), why: str = "because") -> tuple:
    return (item, rank, list(tags), why)


def _params(**overrides):
    defaults = dict(
        generated_at="2026-07-31 12:00 UTC", window_hours=72, chunks=4, item_chars=1500,
        seed=7, floor=2.0, auto_floor=8.0, auto_admitted=1, limit=None, saves=3, shown=4,
        preferences=True, pool=4,
        seconds=12.0, ok=True, error="", promote_below=6.0, downgrade_above=7.0,
    )
    defaults.update(overrides)
    return selection_review.RunParams(**defaults)


class CheapScoreTests(unittest.TestCase):
    def test_fallback_relevance_key_and_default(self):
        fallback = _item("fallback", 0.0)
        fallback.scores = {"relevance": 8.0}
        self.assertEqual(selection_review.cheap_score(fallback), 8.0)
        self.assertEqual(selection_review.cheap_score(_item("profile", 4.5)), 4.5)
        unscored = _item("none", 0.0)
        unscored.scores = {}
        self.assertEqual(selection_review.cheap_score(unscored), 0.0)


class CompareTests(unittest.TestCase):
    def test_promoted_downgraded_and_agreed_partition(self):
        low_pick = _item("low", 6.0)          # picked at the promote threshold -> PROMOTED
        high_drop = _item("drop", 8.0)        # not picked at a high score      -> DOWNGRADED
        high_pick = _item("keep", 8.0)        # picked at a high score          -> AGREED
        low_drop = _item("skip", 3.0)         # not picked at a low score       -> AGREED
        candidates = [high_drop, high_pick, low_pick, low_drop]
        picks = [_pick(high_pick, 1, why="on-profile"), _pick(low_pick, 2, why="body is the point")]

        result = selection_review.compare(candidates, picks, 6.0, 7.0)

        self.assertEqual([r.id for r in result.promoted], [low_pick.id])
        self.assertEqual([r.id for r in result.downgraded], [high_drop.id])
        self.assertEqual(result.agreed_picked, 1)
        self.assertEqual(result.agreed_not_picked, 1)
        self.assertEqual(result.agreed, 2)
        self.assertEqual(result.pool, 4)
        self.assertEqual(result.picked, 2)

    def test_picked_high_scorer_is_never_downgraded(self):
        high_pick = _item("keep", 8.0)
        result = selection_review.compare([high_pick], [_pick(high_pick, 1)], 6.0, 7.0)
        self.assertEqual(result.downgraded, [])
        self.assertEqual(result.agreed_picked, 1)

    def test_thresholds_are_inclusive_and_the_gap_is_neither(self):
        at_promote = _item("at6", 6.0)
        just_above = _item("above6", 6.5)     # in the gap, picked: neither promoted nor agreed
        at_downgrade = _item("at7", 7.0)
        just_below = _item("below7", 6.5)     # in the gap, not picked: neither side
        candidates = [at_promote, just_above, at_downgrade, just_below]
        picks = [_pick(at_promote, 1), _pick(just_above, 2)]

        result = selection_review.compare(candidates, picks, 6.0, 7.0)

        self.assertEqual([r.id for r in result.promoted], [at_promote.id])
        self.assertEqual([r.id for r in result.downgraded], [at_downgrade.id])
        self.assertEqual(result.agreed_picked, 0)
        self.assertEqual(result.agreed_not_picked, 0)

    def test_promoted_sorts_by_score_then_rank_and_downgraded_by_score_desc(self):
        a = _item("a", 2.0)
        b = _item("b", 2.0)
        c = _item("c", 5.0)
        d = _item("d", 9.0)
        e = _item("e", 7.0)
        picks = [_pick(c, 1), _pick(b, 2), _pick(a, 3)]

        result = selection_review.compare([a, b, c, d, e], picks, 6.0, 7.0)

        self.assertEqual([r.id for r in result.promoted], [b.id, a.id, c.id])
        self.assertEqual([r.id for r in result.downgraded], [d.id, e.id])

    def test_records_carry_the_verdict_including_rejections(self):
        picked = _item("p", 4.0)
        rejected = _item("r", 9.0)
        result = selection_review.compare(
            [picked, rejected], [_pick(picked, 3, tags=("keep-worthy",), why="the body earns it")],
            6.0, 7.0,
        )
        by_id = {record.id: record for record in result.records}
        self.assertEqual(by_id[picked.id].rank, 3)
        self.assertEqual(by_id[picked.id].tags, ["keep-worthy"])
        self.assertEqual(by_id[picked.id].why, "the body earns it")
        self.assertTrue(by_id[picked.id].picked)
        self.assertFalse(by_id[rejected.id].picked)
        self.assertIsNone(by_id[rejected.id].rank)
        self.assertEqual(by_id[rejected.id].why, "")

    def test_distribution_buckets_sum_to_the_pool(self):
        candidates = [_item(str(i), float(i % 10) + 0.5) for i in range(25)]
        picks = [_pick(item, rank) for rank, item in enumerate(candidates[:9], start=1)]

        result = selection_review.compare(candidates, picks, 6.0, 7.0)

        self.assertEqual(sum(b.total for b in result.distribution), result.pool)
        self.assertEqual(sum(b.picked for b in result.distribution), 9)
        self.assertEqual(sum(b.not_picked for b in result.distribution), len(candidates) - 9)
        self.assertEqual([b.score for b in result.distribution],
                         sorted({int(c.scores["relevance_to_me"]) for c in candidates},
                                reverse=True))
        for bucket in result.distribution:
            self.assertAlmostEqual(bucket.pick_rate, bucket.picked / bucket.total)


class SampleTests(unittest.TestCase):
    def test_stride_keeps_the_score_range_not_just_the_head(self):
        pool = [_item(str(i), float(20 - i)) for i in range(20)]   # score-sorted, 20.0 … 1.0
        thinned = selection_review._sample(pool, 4)
        self.assertEqual(len(thinned), 4)
        self.assertEqual([selection_review.cheap_score(i) for i in thinned],
                         [20.0, 15.0, 10.0, 5.0])

    def test_limit_at_or_above_pool_size_is_the_whole_pool(self):
        pool = [_item(str(i), float(i)) for i in range(3)]
        self.assertEqual(selection_review._sample(pool, 3), pool)
        self.assertEqual(selection_review._sample(pool, 99), pool)
        self.assertEqual(selection_review._sample(pool, 0), pool)


class RenderTests(unittest.TestCase):
    def test_report_quotes_the_why_verbatim_and_lists_every_section(self):
        promoted = _item("low", 3.0, title="A quiet paper on kernel fuzzing")
        downgraded = _item("hype", 9.0, title="Another LLM launch", kind="x-list")
        why = "the body describes a reusable harness, the title hides it"
        comparison = selection_review.compare(
            [promoted, downgraded], [_pick(promoted, 1, tags=("actionable",), why=why)], 6.0, 7.0,
        )

        markdown = selection_review.render_markdown(comparison, _params(pool=2, shown=2))

        self.assertIn(why, markdown)
        self.assertIn("A quiet paper on kernel fuzzing", markdown)
        self.assertIn("https://example/low", markdown)
        self.assertIn("https://example/hype", markdown)
        self.assertIn("## Promoted — the model picked these despite a low cheap score", markdown)
        self.assertIn("## Downgraded — the model rejected these despite a high cheap score", markdown)
        self.assertIn("## Where they agreed", markdown)
        self.assertIn("## Score distribution", markdown)
        self.assertLess(markdown.index("## Promoted"), markdown.index("## Downgraded"))
        self.assertLess(markdown.index("## Downgraded"), markdown.index("## Where they agreed"))
        self.assertLess(markdown.index("## Where they agreed"), markdown.index("## Score distribution"))
        self.assertIn("x-list", markdown)

    def test_pipes_and_newlines_in_titles_cannot_break_a_row(self):
        nasty = _item("nasty", 9.0, title="Pipe | and\nnewline [bracket]")
        comparison = selection_review.compare([nasty], [], 6.0, 7.0)

        markdown = selection_review.render_markdown(comparison, _params(pool=1, shown=1))

        row = next(line for line in markdown.splitlines() if "newline" in line)
        self.assertEqual(row.count("|"), row.count("\\|") + 4)   # 4 real table delimiters
        self.assertIn("\\[bracket\\]", row)
        self.assertNotIn("\n", row)

    def test_degraded_run_is_surfaced_as_usable_not_failed(self):
        item = _item("x", 8.0)
        comparison = selection_review.compare([item], [_pick(item, 1)], 6.0, 7.0)

        markdown = selection_review.render_markdown(
            comparison, _params(pool=1, shown=1, ok=True, error="chunk 2/4: timeout"),
        )

        self.assertIn("DEGRADED but usable", markdown)
        self.assertNotIn("FAILED", markdown)
        self.assertIn("chunk 2/4: timeout", markdown)

    def test_empty_disagreement_sections_say_so(self):
        item = _item("x", 8.0)
        comparison = selection_review.compare([item], [_pick(item, 1)], 6.0, 7.0)
        markdown = selection_review.render_markdown(comparison, _params(pool=1, shown=1))
        self.assertIn("_None — the judgement picked nothing the cheap score had written off._",
                      markdown)
        self.assertIn("_None — every high-scoring candidate survived._", markdown)

    def test_json_record_keeps_rejections(self):
        picked = _item("p", 4.0)
        rejected = _item("r", 9.0)
        comparison = selection_review.compare([picked, rejected], [_pick(picked, 1)], 6.0, 7.0)

        record = selection_review.json_record(comparison, _params(pool=2, shown=2))

        self.assertEqual(record["summary"], {"pool": 2, "picked": 1, "promoted": 1,
                                             "downgraded": 1, "agreed": 0})
        self.assertEqual({entry["id"] for entry in record["items"]}, {picked.id, rejected.id})
        self.assertEqual(record["run"]["window_hours"], 72)
        entry = next(e for e in record["items"] if e["id"] == rejected.id)
        self.assertEqual(
            set(entry),
            {"id", "title", "url", "source_kind", "cheap_score", "picked", "rank", "tags", "why"},
        )


if __name__ == "__main__":
    unittest.main()
