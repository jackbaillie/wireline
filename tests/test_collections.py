"""Subject collections: store semantics and deterministic assignment."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch


from intel.collections_tag import (
    COLLECTIONS_CHECK_VERSION,
    SUBJECT_KEYS,
    is_eligible,
    run_assignment,
    select_candidates,
    source_labels_from_x_list_specs,
    subject_for_item,
)
from intel.schema import IntelItem, utcnow
from intel.store import ItemStore
from intel.vocabulary import COLLECTIONS, load_collections

_STACK_ROOT = Path(__file__).resolve().parents[1]


def _live_collections(store: ItemStore, item_id: str) -> list[str]:
    """Live (non-tombstoned) memberships of one item, read straight from the table."""
    rows = store._conn.execute(
        "SELECT collection FROM collection_members "
        "WHERE item_id = ? AND removed_at IS NULL ORDER BY collection",
        (item_id,),
    ).fetchall()
    return [row["collection"] for row in rows]


def _item(
    native_id: str,
    *,
    relevance: float = 9.0,
    source: str = "rss",
    source_kind: str = "rss",
    first_seen=None,
    topic_tag: str = "",
) -> IntelItem:
    provenance = {"topic_tag": topic_tag} if topic_tag else {}
    return IntelItem(
        source=source,
        source_kind=source_kind,
        native_id=native_id,
        title=f"Item {native_id}",
        url=f"https://example.test/{native_id}",
        text=f"Body text for {native_id}.",
        scores={"relevance_to_me": relevance},
        provenance=provenance,
        first_seen_at=first_seen,
    )


class StoreCollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        self.addCleanup(self.store.close)
        self.a = _item("a")
        self.b = _item("b")
        self.store.upsert_item(self.a)
        self.store.upsert_item(self.b)

    def test_assign_is_idempotent(self):
        self.assertTrue(self.store.assign_collection(self.a.id, "ai"))
        self.assertFalse(self.store.assign_collection(self.a.id, "ai"))
        self.assertEqual(_live_collections(self.store, self.a.id), ["ai"])

    def test_remove_tombstones_and_auto_never_resurrects(self):
        self.store.assign_collection(self.a.id, "ai")
        self.assertTrue(self.store.remove_collection(self.a.id, "ai"))
        self.assertFalse(self.store.remove_collection(self.a.id, "ai"))
        self.assertFalse(self.store.assign_collection(self.a.id, "ai"))
        self.assertEqual(self.store.list_collection_members("ai"), [])
        tombstone = self.store._conn.execute(
            "SELECT removed_at FROM collection_members WHERE item_id = ? AND collection = ?",
            (self.a.id, "ai"),
        ).fetchone()
        self.assertIsNotNone(tombstone)
        self.assertIsNotNone(tombstone["removed_at"])

    def test_operator_assignment_clears_its_own_tombstone(self):
        self.store.assign_collection(self.a.id, "ai")
        self.store.remove_collection(self.a.id, "ai")
        self.assertTrue(self.store.assign_collection(self.a.id, "ai", source="operator"))
        self.assertEqual(_live_collections(self.store, self.a.id), ["ai"])

    def test_assign_rejects_a_second_live_category_without_replacing_the_first(self):
        self.store.assign_collection(self.a.id, "ai")

        with self.assertRaises(ValueError) as raised:
            self.store.assign_collection(self.a.id, "finance")

        self.assertIn("'ai'", str(raised.exception))
        self.assertIn("'finance'", str(raised.exception))
        self.assertEqual(_live_collections(self.store, self.a.id), ["ai"])

    def test_database_rejects_a_second_live_category(self):
        self.store.assign_collection(self.a.id, "ai")

        with self.assertRaises(sqlite3.IntegrityError):
            self.store._conn.execute(
                "INSERT INTO collection_members (item_id, collection, assigned_at) VALUES (?, ?, ?)",
                (self.a.id, "finance", "2026-08-15T00:00:00+00:00"),
            )

        self.store._conn.rollback()

        self.assertEqual(_live_collections(self.store, self.a.id), ["ai"])

    def test_set_collections_checked_replaces_only_the_verdict(self):
        item = _item("verdict-only", topic_tag="markets")
        item.provenance["unrelated"] = {"nested": ["keep", 7]}
        self.store.upsert_item(item)
        before = self.store.get_item(item.id)
        assert before is not None
        before_payload = before.to_dict()
        verdict = {
            "version": COLLECTIONS_CHECK_VERSION,
            "source_label": "example-list",
            "topic_tag": "markets",
        }

        self.assertTrue(self.store.set_collections_checked(item.id, verdict))
        stored = self.store.get_item(item.id)
        assert stored is not None
        expected = before_payload
        expected["provenance"]["collections_checked"] = verdict
        self.assertEqual(stored.to_dict(), expected)
        self.assertFalse(self.store.set_collections_checked("missing", verdict))

    def test_entries_carry_membership_metadata(self):
        self.store.assign_collection(self.a.id, "ai", note="rule=topic-tag:ai")
        entry = self.store.list_collection_entries("ai")[0]
        self.assertEqual(entry["item"].id, self.a.id)
        self.assertEqual(entry["note"], "rule=topic-tag:ai")
        self.assertEqual(entry["source"], "auto")
        self.assertTrue(entry["assigned_at"])

    def test_candidates_exclude_shelved_items_and_honour_window(self):
        old = _item("old", first_seen=utcnow() - timedelta(days=90))
        self.store.upsert_item(old)
        self.store.assign_collection(self.a.id, "ai")
        since = (utcnow() - timedelta(days=30)).isoformat()
        ids = {row["item"].id for row in self.store.list_collection_candidates(since_iso=since)}
        self.assertNotIn(self.a.id, ids)
        self.assertNotIn(old.id, ids)
        self.assertIn(self.b.id, ids)


class EligibilityTests(unittest.TestCase):
    def test_relevance_floor(self):
        self.assertFalse(is_eligible(_item("low", relevance=5.0)))
        self.assertTrue(is_eligible(_item("ok", relevance=6.0)))

    def test_saves_and_kept_items_bypass_floor(self):
        bookmark = _item("bm", relevance=1.0, source="x-bookmark", source_kind="x_bookmark")
        self.assertTrue(is_eligible(bookmark))
        self.assertTrue(is_eligible(_item("kept", relevance=1.0), reference_at="2026-08-01T00:00:00Z"))


class DeterministicSubjectTests(unittest.TestCase):
    def test_every_slug_and_alias_maps_to_its_collection(self):
        expected = {
            definition["slug"]: definition["slug"]
            for definition in COLLECTIONS
        }
        for definition in COLLECTIONS:
            expected.update({alias: definition["slug"] for alias in definition["aliases"]})
        self.assertEqual(dict(SUBJECT_KEYS), expected)
        self.assertEqual(SUBJECT_KEYS["infosec"], "security")
        self.assertEqual(SUBJECT_KEYS["ai-ml"], "ai")

    def test_every_curated_list_label_has_one_subject(self):
        for index, (label, expected) in enumerate(SUBJECT_KEYS.items()):
            item = _item(
                str(index), source=f"x-list:{index}", source_kind="x_list", topic_tag="policy"
            )
            self.assertEqual(
                subject_for_item(item, source_labels={item.source: label}), expected, label
            )

    def test_configured_list_label_precedes_stored_label_and_topic(self):
        item = _item("x", source="x-list:123", source_kind="x_list", topic_tag="markets")
        item.provenance["list_label"] = "science"
        self.assertEqual(
            subject_for_item(item, source_labels={"x-list:123": "ai-ml"}), "ai"
        )

    def test_future_stored_list_label_precedes_topic(self):
        item = _item("x", source="x-list:123", source_kind="x_list", topic_tag="markets")
        item.provenance["list_label"] = "science"
        self.assertEqual(subject_for_item(item), "science")

    def test_slug_and_alias_topic_tags_map_after_normalisation(self):
        expected = {
            "ai": "ai",
            "world-news": "world-news",
            "security": "security",
            "infosec": "security",
            "privacy": "security",
            "dev-tools": "software",
            "Self_Hosting": "infrastructure",
            "biotech": "science",
            "founder": "business",
            "markets": "finance",
            "regulation": "policy",
            "geopolitics": "world-news",
            "AI ML": "ai",
        }
        for tag, subject in expected.items():
            self.assertEqual(subject_for_item(_item(tag, topic_tag=tag)), subject)

    def test_unknown_or_missing_values_are_unassigned(self):
        self.assertIsNone(subject_for_item(_item("missing")))
        self.assertIsNone(subject_for_item(_item("unknown", topic_tag="invented-topic")))
        x_item = _item("x", source="x-list:1", source_kind="x_list", topic_tag="homelab")
        self.assertIsNone(subject_for_item(x_item, source_labels={x_item.source: "unknown-list"}))

    def test_x_list_setting_parser_uses_source_without_hardcoded_ids(self):
        self.assertEqual(
            source_labels_from_x_list_specs("123:ai-ml:2,456:content,789"),
            {"x-list:123": "ai-ml", "x-list:456": "content"},
        )


class RunAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        self.addCleanup(self.store.close)

    def test_assigns_once_and_stamps_versioned_verdict(self):
        item = _item("good", topic_tag="ai")
        self.store.upsert_item(item)
        first = run_assignment(self.store, progress=lambda _message: None)
        self.assertEqual(first["assigned"], 1)
        self.assertEqual(_live_collections(self.store, item.id), ["ai"])
        stored = self.store.get_item(item.id)
        assert stored is not None
        verdict = stored.provenance["collections_checked"]
        self.assertEqual(verdict["version"], COLLECTIONS_CHECK_VERSION)
        self.assertEqual(verdict["subject"], "ai")
        self.assertEqual(verdict["source_label"], "")
        self.assertEqual(verdict["topic_tag"], "ai")
        self.assertEqual(run_assignment(self.store, progress=lambda _message: None)["selected"], 0)

    def test_new_items_assign_by_slug_and_by_alias(self):
        world = _item("new-world", topic_tag="world-news")
        privacy = _item("new-privacy", topic_tag="privacy")
        self.store.upsert_item(world)
        self.store.upsert_item(privacy)

        summary = run_assignment(self.store, progress=lambda _message: None)

        self.assertEqual(summary["assigned"], 2)
        self.assertEqual(summary["by_collection"], {
            "world-news": 1,
            "security": 1,
        })
        self.assertEqual(_live_collections(self.store, world.id), ["world-news"])
        self.assertEqual(_live_collections(self.store, privacy.id), ["security"])

    def test_unassigned_gets_current_verdict_and_is_not_rechecked(self):
        item = _item("unknown", topic_tag="other")
        self.store.upsert_item(item)
        summary = run_assignment(self.store, progress=lambda _message: None)
        self.assertEqual(summary["unassigned"], 1)
        self.assertEqual(len(select_candidates(self.store)), 0)

    def test_unassigned_is_rechecked_when_its_configured_list_label_changes(self):
        item = _item(
            "list-label-change",
            source="x-list:123",
            source_kind="x_list",
            topic_tag="other",
        )
        self.store.upsert_item(item)
        unknown = {item.source: "not-a-subject"}
        corrected = {item.source: "ai-ml"}

        first = run_assignment(
            self.store,
            source_labels=unknown,
            progress=lambda _message: None,
        )
        self.assertEqual(first["unassigned"], 1)
        self.assertEqual(
            select_candidates(self.store, source_labels=unknown),
            [],
        )
        self.assertEqual(
            [candidate.id for candidate in select_candidates(
                self.store, source_labels=corrected
            )],
            [item.id],
        )

        second = run_assignment(
            self.store,
            source_labels=corrected,
            progress=lambda _message: None,
        )
        self.assertEqual(second["assigned"], 1)
        self.assertEqual(_live_collections(self.store, item.id), ["ai"])

    def test_changed_unassigned_inputs_replace_the_old_verdict(self):
        item = _item(
            "changed-verdict",
            source="x-list:321",
            source_kind="x_list",
            topic_tag="old-unknown-topic",
        )
        item.provenance["unrelated"] = {"nested": ["preserve", 11]}
        self.store.upsert_item(item)
        old_labels = {item.source: "old-unknown-list"}
        new_labels = {item.source: "new-unknown-list"}
        self.assertEqual(
            run_assignment(
                self.store,
                source_labels=old_labels,
                progress=lambda _message: None,
            )["unassigned"],
            1,
        )

        stored = self.store.get_item(item.id)
        assert stored is not None
        stored.provenance["topic_tag"] = "new-unknown-topic"
        with self.store._tx() as conn:  # upsert_item keeps stored provenance, so write the row
            conn.execute(
                "UPDATE items SET payload = ? WHERE id = ?", (stored.to_json(), stored.id)
            )
        self.assertEqual(
            [
                candidate.id
                for candidate in select_candidates(
                    self.store, source_labels=new_labels
                )
            ],
            [item.id],
        )

        self.assertEqual(
            run_assignment(
                self.store,
                source_labels=new_labels,
                progress=lambda _message: None,
            )["unassigned"],
            1,
        )
        stored = self.store.get_item(item.id)
        assert stored is not None
        verdict = stored.provenance["collections_checked"]
        self.assertEqual(
            verdict,
            {
                "version": COLLECTIONS_CHECK_VERSION,
                "checked_at": verdict["checked_at"],
                "source_label": "new-unknown-list",
                "topic_tag": "new-unknown-topic",
                "subject": None,
                "basis": "unassigned",
                "membership_written": False,
            },
        )
        self.assertEqual(
            stored.provenance["unrelated"], {"nested": ["preserve", 11]}
        )
        self.assertEqual(
            select_candidates(self.store, source_labels=new_labels), []
        )

    def test_missing_item_during_verdict_write_is_an_error(self):
        item = _item("missing-at-write", topic_tag="unknown")
        self.store.upsert_item(item)

        with patch.object(
            self.store, "set_collections_checked", return_value=False
        ):
            with self.assertRaisesRegex(RuntimeError, "missing item"):
                run_assignment(self.store, progress=lambda _message: None)

    def test_stale_timestamp_verdict_is_rechecked(self):
        item = _item("stale", topic_tag="markets")
        item.provenance["collections_checked"] = "2026-08-02T00:00:00Z"
        self.store.upsert_item(item)
        self.assertEqual(run_assignment(self.store, progress=lambda _message: None)["assigned"], 1)

    def test_tombstone_is_not_resurrected_but_evaluation_is_stamped(self):
        item = _item("removed", topic_tag="ai")
        self.store.upsert_item(item)
        self.store.assign_collection(item.id, "ai")
        self.store.remove_collection(item.id, "ai")
        summary = run_assignment(self.store, progress=lambda _message: None)
        self.assertEqual(summary["skipped_existing"], 1)
        self.assertEqual(_live_collections(self.store, item.id), [])
        stored = self.store.get_item(item.id)
        assert stored is not None
        verdict = stored.provenance["collections_checked"]
        self.assertEqual(verdict["version"], COLLECTIONS_CHECK_VERSION)

    def test_dry_run_reports_decisions_without_writes(self):
        item = _item("dry", topic_tag="science")
        self.store.upsert_item(item)
        summary = run_assignment(self.store, dry_run=True, progress=lambda _message: None)
        self.assertEqual(summary["would_assign"], 1)
        self.assertEqual(_live_collections(self.store, item.id), [])
        stored = self.store.get_item(item.id)
        assert stored is not None
        self.assertNotIn("collections_checked", stored.provenance)


class CollectionConfigTests(unittest.TestCase):
    def _load(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "collections.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_collections(path)

    def test_shipped_config_is_the_general_purpose_set(self):
        definitions = load_collections()
        self.assertEqual(
            [(entry["slug"], entry["title"]) for entry in definitions],
            [
                ("ai", "AI"),
                ("software", "Software"),
                ("infrastructure", "Infrastructure"),
                ("security", "Security"),
                ("science", "Science"),
                ("business", "Business"),
                ("finance", "Finance"),
                ("policy", "Policy"),
                ("world-news", "World news"),
            ],
        )
        self.assertEqual(tuple(definitions), COLLECTIONS)

    def test_any_number_of_entries_and_normalised_aliases(self):
        loaded = self._load([
            {"slug": "gardening", "title": "Gardening", "description": "d", "guidance": "g",
             "aliases": ["Plant Care", "soil_science"]},
        ])
        self.assertEqual(loaded, [{
            "slug": "gardening", "title": "Gardening", "description": "d", "guidance": "g",
            "aliases": ["plant-care", "soil-science"],
        }])

    def test_invalid_definitions_are_rejected(self):
        good = {"slug": "one", "title": "One", "description": "d", "guidance": "g"}
        bad_configs = {
            "empty": [],
            "not a list": {"slug": "one"},
            "extra field": [{**good, "extra": "no"}],
            "missing field": [{k: v for k, v in good.items() if k != "guidance"}],
            "invalid slug": [{**good, "slug": "Not A Slug"}],
            "outer whitespace": [{**good, "title": " One"}],
            "duplicate slug": [good, {**good, "title": "Again"}],
            "aliases not a list": [{**good, "aliases": "two"}],
            "empty alias": [{**good, "aliases": ["  "]}],
            "alias claimed twice": [
                {**good, "aliases": ["shared"]},
                {**good, "slug": "two", "aliases": ["shared"]},
            ],
            "alias is another slug": [good, {**good, "slug": "two", "aliases": ["one"]}],
        }
        for name, data in bad_configs.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self._load(data)


if __name__ == "__main__":
    unittest.main()
