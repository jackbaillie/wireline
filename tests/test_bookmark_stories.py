"""Bookmark stories and tags."""

from __future__ import annotations

import fcntl
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel import inbox_analysis
from intel.schema import InboxResultDraft, IntelItem
from intel.store import ItemStore, _story_ids
from intel.stories import group_x_stories, story_components, x_story_anchor, x_story_keys
from intel.tags import normalize_tags

_BASE = datetime(2026, 10, 1, tzinfo=timezone.utc)


def _post(native_id: str, *, minutes: int = 0, **thread) -> IntelItem:
    thread.setdefault("root_id", native_id)
    return IntelItem(
        source="x-bookmark",
        source_kind="x_bookmark",
        native_id=native_id,
        title=f"post {native_id}",
        url=f"https://x.com/a/status/{native_id}",
        text=f"text of {native_id}",
        published_at=_BASE + timedelta(minutes=minutes),
        enrichment={"thread": thread},
    )


class StoryIds(unittest.TestCase):
    def test_retweet_reply_quote_and_standalone(self):
        self.assertEqual(x_story_anchor("2", {"root_id": "2", "retweeted_id": "1"}), "x:1")
        self.assertEqual(x_story_anchor("3", {"root_id": "1", "parent_id": "2"}), "x:1")
        self.assertEqual(x_story_anchor("4", {"root_id": "4", "quoted_id": "1"}), "x:4")
        self.assertEqual(x_story_anchor("5", {"root_id": "5"}), "x:5")
        self.assertEqual(x_story_keys("4", {"root_id": "4", "quoted_id": "1"}), {"x:4", "x:1"})
        # A retweet recorded only in ``referenced`` (older enrichment) still links to its original.
        older = {"root_id": "6", "referenced": [{"id": "1", "type": "retweeted"}]}
        self.assertIn("x:1", x_story_keys("6", older))

    def test_quote_joins_its_original_and_unrelated_posts_stay_apart(self):
        posts = [
            ("orig", "1", {"root_id": "1"}),
            ("quote", "4", {"root_id": "4", "quoted_id": "1"}),
            ("reply-to-quote", "7", {"root_id": "4", "parent_id": "4"}),
            ("other", "9", {"root_id": "9"}),
        ]
        stories = group_x_stories(posts)
        self.assertEqual(stories["orig"], "x:1")
        self.assertEqual(stories["quote"], "x:1")
        self.assertEqual(stories["reply-to-quote"], "x:1")
        self.assertEqual(stories["other"], "x:9")

    def test_routing_story_keys_agree_with_ingest_grouping(self):
        posts = [
            ("x-a", "1", {"root_id": "1"}),
            ("x-b", "4", {"root_id": "4", "quoted_id": "1"}),
            ("x-c", "7", {"root_id": "4", "parent_id": "4"}),
            ("x-d", "9", {"root_id": "9"}),
        ]
        import json

        rows = [
            {"item_id": item_id, "result_id": f"r-{item_id}", "native_id": native,
             "thread": json.dumps(thread), "story_id": None}
            for item_id, native, thread in posts
        ]
        components = story_components([_story_ids(row) for row in rows])
        stories = group_x_stories(posts)
        for i, (a, *_rest) in enumerate(posts):
            for j, (b, *_rest2) in enumerate(posts):
                self.assertEqual(components[i] == components[j], stories[a] == stories[b])


class Tags(unittest.TestCase):
    def test_validation_keeps_known_tags_in_order_and_never_raises(self):
        self.assertEqual(
            normalize_tags(["Worth remembering", "AI", "made-up", "worth_remembering", 3]),
            ["worth-remembering", "ai"],
        )
        self.assertEqual(normalize_tags("security"), [])
        self.assertEqual(normalize_tags(None), [])
        self.assertEqual(len(normalize_tags(["security", "finance", "software", "ai",
                                             "policy"])), 4)


class StoreStories(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)
        self.orig = _post("1")
        self.quote = _post("4", minutes=5, quoted_id="1", root_id="4")
        for item in (self.quote, self.orig):
            self.store.upsert_item(item)

    def test_refresh_assigns_one_story_and_is_idempotent(self):
        first = self.store.refresh_bookmark_stories()
        self.assertEqual(first[self.orig.id], first[self.quote.id])
        self.assertEqual(self.store.refresh_bookmark_stories(), first)

    def test_later_member_folds_into_the_analysed_primary_without_a_call(self):
        self.store.refresh_bookmark_stories()
        self.store.record_item_analysis(
            self.orig.id, "story brief", [], brief_kind="save",
            source_intent="saved_by_operator", no_result_reason="reference only",
        )
        self.store.set_item_tags(self.orig.id, ["ai", "bogus"])
        state = self.store.inbox_analysis_state()
        calls, folds = inbox_analysis.plan_story_calls(self.store, [self.quote], state)
        self.assertEqual((calls, folds), ([], [(self.quote.id, self.orig.id)]))
        self.store.fold_story_member(self.quote.id, self.orig.id)
        self.store.fold_story_member(self.quote.id, self.orig.id)  # idempotent
        self.assertEqual(self.store.get_brief(self.quote.id), "story brief")
        self.assertEqual(self.store.get_item_tags(self.quote.id), ["ai"])
        self.assertEqual(
            self.store.inbox_analysis_state()[self.quote.id]["status"], "analysed"
        )
        self.assertEqual(self.store.story_folds(), {self.quote.id: self.orig.id})

    def test_members_arriving_together_share_one_call_led_by_the_oldest(self):
        calls, folds = inbox_analysis.plan_story_calls(
            self.store, [self.quote, self.orig], {}
        )
        self.assertEqual(folds, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].item.id, self.orig.id)
        self.assertEqual([m.id for m in calls[0].members], [self.quote.id])


class StoryFoldEvidence(unittest.TestCase):
    def setUp(self):
        projects = mock.patch(
            "intel.brief_engine.load_project_map",
            return_value={"old-project": "Existing test project", "new-project": "Replacement test project"},
        )
        projects.start()
        self.addCleanup(projects.stop)
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)
        self.primary, self.other = _post("1"), _post("2")
        for item in (self.primary, self.other):
            self.store.upsert_item(item)

    def draft(self, **changes):
        fields = dict(
            category="project_change", domain="markets", subject_identity="market-feed",
            title="Improve market feed", body="Old body", importance="high",
            decision_question="Should we change the market feed?",
            admission_reason="The source demonstrates a concrete latency improvement.",
            suggested_destination="old-project", route_mode="auto_candidate",
            claim_status="supported", claim_text="Old claim", result_kind="new",
        )
        fields.update(changes)
        return InboxResultDraft(**fields)

    def record(self, item, drafts):
        return self.store.record_item_analysis(
            item.id, "brief", drafts, brief_kind="save", source_intent="saved_by_operator",
            no_result_reason="" if drafts else "Reference only",
        )

    def test_fold_keeps_member_decision_with_operator_action(self):
        self.record(self.primary, [])
        rid = self.record(self.other, [self.draft(subject_identity="kept")])["result_ids"][0]
        action = self.store.request_inbox_action(rid, "keep")
        self.store.fold_story_member(self.other.id, self.primary.id)
        result = self.store.get_inbox_result(rid)
        self.assertIsNone(result["archived_at"])
        self.assertEqual(result["actions"][0]["id"], action.id)

    def test_fold_removes_members_obsolete_decision(self):
        old = self.record(self.other, [self.draft(subject_identity="obsolete")])["result_ids"][0]
        current = self.record(self.primary, [self.draft()])["result_ids"][0]
        self.store.fold_story_member(self.other.id, self.primary.id)
        self.assertTrue(self.store.get_inbox_result(old)["archived_at"])
        self.assertEqual(len(self.store.get_inbox_result(current)["evidence"]), 2)
        self.assertEqual([r["result_id"] for r in self.store.list_automatic_project_routes()], [current])


class AnalysisLock(unittest.TestCase):
    def test_lock_is_exclusive_and_released_between_batches(self):
        state = Path(tempfile.mkdtemp())
        lock_path = state / inbox_analysis.ANALYSIS_LOCK_NAME
        with inbox_analysis.analysis_lock(state):
            with open(lock_path, "a+") as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with open(lock_path, "a+") as other:
            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # free after the batch
            fcntl.flock(other.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    unittest.main()
