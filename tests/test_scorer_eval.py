from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from intel.schema import InboxResultDraft, IntelItem
from intel.scorer import ProfileScorer
from intel.store import ItemStore

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scorer_eval = _load("scorer_eval")
scorer_calibrate = _load("scorer_calibrate")


def _item(native_id: str, *, kind: str = "rss", score: float | None = 5.0, tag: str = "ai",
          title: str | None = None) -> IntelItem:
    item = IntelItem(source="feed", source_kind=kind, native_id=native_id,
                     title=title or native_id, url=f"https://example.com/{native_id}",
                     text=native_id, provenance={"topic_tag": tag})
    if score is not None:
        item.scores["relevance_to_me"] = score
    return item


class ScorerCalibrateTests(unittest.TestCase):
    def test_calibration_settings_are_read_after_import(self):
        store = ItemStore(":memory:")
        try:
            for i in range(2):
                store.upsert_item(_item(f"anchor-{i}", title=f"Example anchor {i}"))
            with patch.dict("os.environ", {"CALIBRATE_TARGET": "7.5", "CALIBRATE_MAX": "1"}):
                self.assertEqual(scorer_calibrate.calibration_target(), 7.5)
                self.assertEqual(
                    len(scorer_calibrate.select_calibration_items(store, matches=["anchor"])), 1
                )
        finally:
            store.close()


class ScorerEvalMetricTests(unittest.TestCase):
    def test_mae_and_tied_spearman(self):
        self.assertAlmostEqual(
            scorer_eval.mean_absolute_error([1, 2, 4], [2, 2, 1]), 4 / 3
        )
        self.assertAlmostEqual(
            scorer_eval.spearman_rank([1, 2, 2, 4], [1, 2, 2, 4]), 1.0
        )
        self.assertAlmostEqual(scorer_eval.spearman_rank([1, 2, 3], [3, 2, 1]), -1.0)

    def test_operational_flip_count_treats_floor_as_inclusive(self):
        self.assertEqual(
            scorer_eval.threshold_flip_count([2.9, 3.0, 4.0], [3.0, 2.9, 4.1], 3.0),
            2,
        )

    def test_topic_agreement_is_exact(self):
        self.assertEqual(
            scorer_eval.topic_agreement(["ai", "other"], ["ai", "Other"]), 0.5
        )

    def test_rank_auc_counts_ties_as_half(self):
        self.assertAlmostEqual(scorer_eval.rank_auc([3, 5], [2, 5]), 0.625)

    def test_behavior_stats_reports_mean_gap_and_auc(self):
        scores = {"a": 8.0, "b": 6.0, "c": 4.0, "d": 2.0}
        result = scorer_eval.behavior_stats(["a", "b", "missing"], ["c", "d"], scores)
        self.assertEqual(result["approved_n"], 2)
        self.assertEqual(result["approved_mean"], 7.0)
        self.assertEqual(result["dismissed_mean"], 3.0)
        self.assertEqual(result["mean_gap"], 4.0)
        self.assertEqual(result["auc"], 1.0)
        self.assertIsNone(scorer_eval.behavior_stats(["a"], ["missing"], scores))

    def test_stratified_sample_stays_in_recent_pool_and_mixes_strata(self):
        items = [
            _item("a", score=1, tag="ai"),
            _item("b", score=5, tag="security"),
            _item("c", kind="x_list", score=8, tag="ai"),
            _item("d", kind="x_list", score=9, tag="ai"),
        ]
        masked_source = _item("masked-source", score=10)
        masked_source.source = "sessions"
        masked_kind = _item("masked-kind", kind="miner", score=10)
        unscored = _item("unscored", score=None)
        self.assertEqual(
            {entry.id for entry in scorer_eval.stratified_recent_sample(
                [masked_source, masked_kind, unscored, *items], 3, recent_pool=6,
            )},
            {entry.id for entry in items[:3]},
        )
        selected = scorer_eval.stratified_recent_sample(items, 3, recent_pool=3)
        self.assertEqual({entry.id for entry in selected}, {entry.id for entry in items[:3]})
        self.assertEqual(len(scorer_eval.stratified_recent_sample(items, 10)), 4)

    def test_agreement_compares_fresh_with_stored(self):
        items = [_item("a", score=2, tag="ai"), _item("b", score=6, tag="ai"),
                 _item("c", score=8, tag="security"), _item("d", score=5)]
        fresh = {items[0].id: (3.0, "", "ai"), items[1].id: (5.0, "", "ai"),
                 items[2].id: (8.0, "", "markets")}
        result = scorer_eval.agreement(items, fresh, {"Newsletter": 6.0})
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mae"], 2 / 3)
        self.assertAlmostEqual(result["mean_shift"], 0.0)
        self.assertAlmostEqual(result["topic_agreement"], 2 / 3)
        self.assertEqual(result["floors"]["Newsletter"]["flips"], 1)
        self.assertEqual([row["category"] for row in result["categories"]], ["ai", "security"])
        self.assertEqual(scorer_eval.agreement(items, {}, {}), {"n": 0})

    def test_inbox_outcome_cohort_uses_actions_and_excludes_ambiguous_evidence(self):
        store = ItemStore(":memory:")
        try:

            def item(native_id: str) -> IntelItem:
                value = _item(native_id, score=None)
                store.upsert_item(value)
                return value

            def draft(subject: str) -> InboxResultDraft:
                return InboxResultDraft(
                    category="learning",
                    domain="markets",
                    subject_identity=subject,
                    title=subject,
                    body=f"Review the release notes from {subject}",
                    decision_question=(
                        f"Should the build pipeline adopt {subject} before the next release?"
                    ),
                    admission_reason=(
                        f"The source makes {subject} relevant to a concrete release decision."
                    ),
                )

            dismissed = item("dismissed")
            store.record_item_analysis(
                dismissed.id, "brief", [draft("dismissed subject")], brief_kind="brief",
                source_intent="curated_feed", review_state="dismissed",
            )
            acted = item("acted")
            acted_result = store.record_item_analysis(
                acted.id, "brief", [draft("acted subject")], brief_kind="brief",
                source_intent="curated_feed",
            )["result_ids"][0]
            action = store.request_inbox_action(acted_result, "track")
            self.assertIsNotNone(action.id)
            self.assertTrue(store.transition_inbox_action(
                action.id, state="succeeded", actor="operator", receipt="file:/tmp/todo"))
            seen_only = item("seen-only")
            seen_result = store.record_item_analysis(
                seen_only.id, "brief", [draft("seen subject")], brief_kind="brief",
                source_intent="curated_feed",
            )["result_ids"][0]
            self.assertTrue(store.set_inbox_review_state(seen_result, "seen"))
            ambiguous = item("ambiguous")
            ambiguous_results = store.record_item_analysis(
                ambiguous.id, "brief", [draft("positive facet"), draft("negative facet")],
                brief_kind="brief", source_intent="curated_feed",
            )["result_ids"]
            ambiguous_action = store.request_inbox_action(ambiguous_results[0], "track")
            self.assertIsNotNone(ambiguous_action.id)
            self.assertTrue(store.transition_inbox_action(
                ambiguous_action.id, state="succeeded", actor="operator",
                receipt="file:/tmp/todo"))
            self.assertTrue(store.set_inbox_review_state(ambiguous_results[1], "dismissed"))

            rows = scorer_eval._inbox_outcome_items(store)
            self.assertEqual(
                {(state, value.native_id) for state, value in rows},
                {("approved", "acted"), ("dismissed", "dismissed")},
            )
        finally:
            store.close()


class ScoreItemsTests(unittest.TestCase):
    def test_batches_then_retries_missing_items_singly(self):
        class Client:
            def __init__(self):
                self.batches = 0
                self.singles = []

            def complete(self, system, user, **kwargs):
                if "CONTENT ITEMS:" in user:
                    self.batches += 1
                    return json.dumps([{"item": 1, "relevance_to_me": 7, "reason": "r",
                                        "topic_tag": "ai"}])
                if "title: broken" in user:
                    raise RuntimeError("model down")
                self.singles.append(user)
                return json.dumps({"relevance_to_me": 4, "reason": "single"})

        client = Client()
        items = [_item("first"), _item("second"), _item("broken")]
        scorer = ProfileScorer(client=client, profile_text="p")
        fresh, failures = scorer_eval.score_items(scorer, items, batch_size=3, concurrency=1)
        self.assertEqual(client.batches, 1)
        self.assertEqual(len(client.singles), 1)
        self.assertEqual(fresh[items[0].id], (7.0, "r", "ai"))
        self.assertEqual(fresh[items[1].id][0], 4.0)
        self.assertNotIn(items[2].id, fresh)
        self.assertEqual(failures, 1)


class ReportTests(unittest.TestCase):
    def test_meter_summary_counts_only_eval_rows_in_window(self):
        now = datetime.now(timezone.utc)
        rows = [
            {"timestamp": now.isoformat(), "purpose": "scorer_eval", "ok": True, "cost": 0.01,
             "prompt_tokens": 100, "completion_tokens": 10},
            {"timestamp": now.isoformat(), "purpose": "scorer_eval", "ok": False, "cost": None},
            {"timestamp": now.isoformat(), "purpose": "scorer", "ok": True, "cost": 5.0},
            {"timestamp": (now - timedelta(days=1)).isoformat(), "purpose": "scorer_eval",
             "cost": 5.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "u.jsonl"
            log.write_text("".join(json.dumps(row) + "\n" for row in rows))
            summary = scorer_eval.meter_summary(now - timedelta(minutes=1), log)
        self.assertEqual(summary, {"calls": 2, "failed": 1, "costed_calls": 1, "cost": 0.01,
                                   "prompt_tokens": 100, "completion_tokens": 10})

    def test_render_report(self):
        data = {
            "date": "2026-07-28", "backend": "api", "model": "vendor/candidate-2026-01-01",
            "db_path": "state/intel.sqlite3", "recent_pool": 3000, "sample_n": 3,
            "batch_size": 8, "concurrency": 4, "failures": 0,
            "agreement": {
                "n": 3, "mae": 0.5, "spearman": 0.9, "mean_shift": -0.2,
                "topic_agreement": 0.66,
                "floors": {"Newsletter": {"floor": 6.0, "flips": 1}},
                "categories": [{"category": "ai", "n": 3, "mae": 0.5, "spearman": None}],
            },
            "behavior": {
                "stored": {"approved_n": 2, "dismissed_n": 2, "approved_mean": 7.0,
                           "dismissed_mean": 3.0, "mean_gap": 4.0, "auc": 1.0},
                "candidate": {"approved_n": 2, "dismissed_n": 2, "approved_mean": 6.0,
                              "dismissed_mean": 4.0, "mean_gap": 2.0, "auc": 0.75},
            },
            "meter": {"calls": 2, "failed": 0, "costed_calls": 0, "cost": 0.0,
                      "prompt_tokens": 10, "completion_tokens": 5},
        }
        report = scorer_eval.render_report(data)
        self.assertIn("model `vendor/candidate-2026-01-01`", report)
        self.assertIn("| Mean absolute difference | 0.500 |", report)
        self.assertIn("| Newsletter floor 6: items crossing it | 1 |", report)
        self.assertIn("| ai | 3 | 0.500 | — |", report)
        self.assertIn("| candidate | 2, 6.00 | 2, 4.00 | +2.00 | 0.750 |", report)
        self.assertIn("reported cost n/a", report)
        data["agreement"] = {"n": 0}
        data["behavior"]["candidate"] = None
        sparse = scorer_eval.render_report(data)
        self.assertIn("No sampled item was scored both ways.", sparse)
        self.assertIn("Not enough acted-on and dismissed Inbox results", sparse)


if __name__ == "__main__":
    unittest.main()
