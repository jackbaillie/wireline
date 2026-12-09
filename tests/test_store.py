"""Unit tests for the intel backbone (schema + store + adapter).

Stdlib unittest so it runs under system python3 with no env:

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel.schema import (
    InboxResultDraft,
    IntelItem,
    make_item_id,
    utcnow,
)
from intel.store import ItemStore, _iso
from intel.adapters.base import SourceAdapter

ACTIVE_PROJECTS_MAP = Path(__file__).parent / "fixtures" / "projects_active.json"


def make(**kw) -> IntelItem:
    base = dict(
        source="rss",
        source_kind="rss",
        native_id="guid-1",
        title="Hello",
        url="https://example.com/a",
    )
    base.update(kw)
    return IntelItem(**base)


class SchemaTests(unittest.TestCase):
    def test_deterministic_id(self):
        self.assertEqual(make_item_id("rss", "x"), make_item_id("rss", "x"))
        self.assertNotEqual(make_item_id("rss", "x"), make_item_id("x-list", "x"))

    def test_derived_id_and_dedupe_key(self):
        it = make()
        self.assertEqual(it.id, make_item_id("rss", "guid-1"))
        self.assertEqual(it.dedupe_key, "https://example.com/a")  # url, no canonical

    def test_canonical_url_wins_dedupe(self):
        it = make(canonical_url="https://example.com/canonical")
        self.assertEqual(it.dedupe_key, "https://example.com/canonical")

    def test_native_id_required(self):
        with self.assertRaises(ValueError):
            make(native_id="")

    def test_json_round_trip_preserves_fields(self):
        it = make(
            published_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
            scores={"relevance": 7.5},
            tags=["ai"],
            enrichment={"expanded_urls": ["https://x"]},
        )
        back = IntelItem.from_dict(it.to_dict())
        self.assertEqual(back.id, it.id)
        self.assertEqual(back.scores, {"relevance": 7.5})
        self.assertEqual(back.tags, ["ai"])
        self.assertEqual(back.published_at, it.published_at)

    def test_from_dict_tolerates_unknown_keys(self):
        d = make().to_dict()
        d["some_future_field"] = 123
        # should not raise
        IntelItem.from_dict(d)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")

    def tearDown(self):
        self.store.close()

    def test_insert_then_update_is_idempotent(self):
        self.assertTrue(self.store.upsert_item(make()))  # new
        self.assertFalse(self.store.upsert_item(make()))  # same -> update
        self.assertEqual(self.store.count_items(), 1)

    def test_identity_is_per_native_id_not_url(self):
        # Two distinct items (different native_id) that share a URL are TWO items:
        # identity is (source, native_id), not the URL. dedupe_key is only a soft hint.
        self.store.upsert_item(make(native_id="a", canonical_url="https://c/1"))
        self.store.upsert_item(make(native_id="b", canonical_url="https://c/1"))
        self.assertEqual(self.store.count_items(), 2)
        # ...but they share the merge hint for later cross-source story-merging.
        keys = {
            r["dedupe_key"]
            for r in self.store._conn.execute("SELECT dedupe_key FROM items").fetchall()
        }
        self.assertEqual(keys, {"https://c/1"})

    def test_reingest_same_native_id_is_idempotent(self):
        self.store.upsert_item(make(native_id="a"))
        self.store.upsert_item(make(native_id="a", title="updated"))
        self.assertEqual(self.store.count_items(), 1)

    def test_reingest_preserves_downstream_state(self):
        # ingest, then simulate scorer + delivery writing downstream state
        self.store.upsert_item(make(native_id="a"))
        scored = make(native_id="a")
        scored.scores["relevance_to_me"] = 9.0
        scored.provenance["relevance_reason"] = "important"
        scored.status = "delivered"
        self.store.upsert_item(scored)
        # now a source adapter re-ingests (fresh payload: no relevance_to_me, status 'scored')
        fresh = make(native_id="a", title="updated title")
        fresh.status = "scored"
        self.store.upsert_item(fresh)

        got = self.store.get_item(scored.id)
        self.assertEqual(
            got.scores["relevance_to_me"], 9.0
        )  # personalized score preserved
        self.assertEqual(got.status, "delivered")  # status not regressed
        self.assertEqual(got.provenance["relevance_reason"], "important")
        self.assertEqual(got.title, "updated title")  # source field still updated
        self.assertEqual(self.store.count_items(), 1)

    def test_fresh_enrichment_flags_overwrite_stale_ones(self):
        # regression: prev-wins froze adapter-owned flags (scraped stuck False ->
        # infinite re-scrape + paid re-summarize)
        first = make(native_id="a")
        first.enrichment = {"scraped": False, "condensed": "keep me"}
        self.store.upsert_item(first)
        second = make(native_id="a")
        second.enrichment = {"scraped": True}
        self.store.upsert_item(second)
        got = self.store.get_item(first.id)
        self.assertTrue(got.enrichment["scraped"])  # fresh adapter flag sticks
        self.assertEqual(
            got.enrichment["condensed"], "keep me"
        )  # prev-only downstream key survives

    def test_different_source_same_native_id_are_distinct(self):
        self.store.upsert_item(make(source="rss"))
        self.store.upsert_item(make(source="x-list", source_kind="x_list"))
        self.assertEqual(self.store.count_items(), 2)

    def test_round_trip_get(self):
        it = make(summary="s", scores={"relevance": 9})
        self.store.upsert_item(it)
        got = self.store.get_item(it.id)
        self.assertIsNotNone(got)
        self.assertEqual(got.summary, "s")
        self.assertEqual(got.scores, {"relevance": 9})

    def test_first_seen_preserved_across_update(self):
        it = make()
        self.store.upsert_item(it)
        first = self.store._conn.execute(
            "SELECT first_seen_at, updated_at FROM items WHERE id=?", (it.id,)
        ).fetchone()
        self.store.upsert_item(make(title="changed"))
        second = self.store._conn.execute(
            "SELECT first_seen_at FROM items WHERE id=?", (it.id,)
        ).fetchone()
        self.assertEqual(first["first_seen_at"], second["first_seen_at"])

    def test_first_seen_survives_a_refetch_while_capture_time_moves(self):
        """The whole reason ``first_seen_at`` exists: the age window keys on it (proposals'
        candidacy window), and ``captured_at`` cannot serve because a re-fetch overwrites it,
        which moves an item's capture time forward every time a list lane sees it again."""
        old = utcnow() - timedelta(days=7)
        self.store.upsert_item(make(captured_at=old, first_seen_at=old))
        refetched = make(title="same item, fetched again", captured_at=utcnow())
        self.store.upsert_item(refetched)

        got = self.store.get_item(refetched.id)
        self.assertEqual(_iso(got.first_seen_at), _iso(old))  # first sight is set once…
        self.assertGreater(got.captured_at, old)  # …capture time is not
        # The column is the source of truth, and no payload copy may shadow it.
        row = self.store._conn.execute(
            "SELECT first_seen_at, payload FROM items WHERE id=?", (refetched.id,)
        ).fetchone()
        self.assertEqual(row["first_seen_at"], _iso(old))
        self.assertNotIn("first_seen_at", json.loads(row["payload"]))

    def test_an_explicit_first_seen_is_honoured_on_insert_only(self):
        # A backfill (or re-inserting a row read out of the store) may declare first sight; once the
        # row exists nothing may reset it, whatever the incoming item claims.
        real = utcnow() - timedelta(days=30)
        self.store.upsert_item(make(first_seen_at=real))
        self.assertEqual(_iso(self.store.get_item(make().id).first_seen_at), _iso(real))
        self.store.upsert_item(make(first_seen_at=utcnow()))
        self.assertEqual(_iso(self.store.get_item(make().id).first_seen_at), _iso(real))

    def test_list_filters(self):
        self.store.upsert_item(make(native_id="1"))
        self.store.upsert_item(make(native_id="2", status="routed"))
        self.store.upsert_item(make(native_id="3", source_kind="x_bookmark"))
        self.assertEqual(len(self.store.list_items()), 3)
        self.assertEqual(len(self.store.list_items(status="routed")), 1)
        self.assertEqual(len(self.store.list_items(source="x-list")), 0)
        self.assertEqual(len(self.store.list_items(source_kind="x_bookmark")), 1)


class AdapterTests(unittest.TestCase):
    def test_collect_logs_run_and_upserts(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)

        class FakeLane(SourceAdapter):
            name = "rss"

            def fetch(self):
                return [make(native_id="1"), make(native_id="2")]

        new, updated = FakeLane(store).collect()
        self.assertEqual((new, updated), (2, 0))
        self.assertEqual(store.count_items(), 2)
        run = store._conn.execute(
            "SELECT status, items_seen, items_new FROM collection_runs"
        ).fetchone()
        self.assertEqual(run["status"], "ok")
        self.assertEqual(run["items_seen"], 2)
        self.assertEqual(run["items_new"], 2)

    def test_collect_records_error_and_reraises(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)

        class BrokenLane(SourceAdapter):
            name = "rss"

            def fetch(self):
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            BrokenLane(store).collect()
        run = store._conn.execute(
            "SELECT status, error FROM collection_runs"
        ).fetchone()
        self.assertEqual(run["status"], "error")
        self.assertIn("boom", run["error"])


if __name__ == "__main__":
    unittest.main()


class OfferFieldsAndBriefs(unittest.TestCase):
    """Coverage for persisted briefs."""

    def _mk_store_with_item(self):
        from intel.schema import IntelItem

        s = ItemStore(":memory:")
        it = IntelItem(
            source="rss", source_kind="rss", native_id="o1", title="t", url="u"
        )
        s.upsert_item(it)
        return s, it

    def test_briefs_persist_and_join(self):
        s, it = self._mk_store_with_item()
        s.add_brief(it.id, "**TL;DR** brief body")
        s.add_brief(it.id, "refreshed body", kind="save")  # idempotent upsert
        rows = s.list_briefs()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["brief_md"], "refreshed body")
        self.assertEqual(rows[0]["kind"], "save")
        self.assertEqual(rows[0]["title"], "t")  # joined item fields
        self.assertEqual(s.list_briefs(kind="brief"), [])
        s.close()


class ReferenceLane(unittest.TestCase):
    """The Keep verb stamps item-level reference fields."""

    def setUp(self):
        self.s = ItemStore(":memory:")

    def tearDown(self):
        self.s.close()

    def _item(self, nid="a", **kw):
        it = make(native_id=nid, url=f"https://{nid}", **kw)
        self.s.upsert_item(it)
        return it

    def _ref_at(self, item_id):
        return self.s._conn.execute(
            "SELECT reference_at, reference_note FROM items WHERE id = ?", (item_id,)
        ).fetchone()

    def test_mark_and_unmark_idempotent(self):
        it = self._item()
        self.assertTrue(self.s.mark_reference(it.id, note="why"))
        row = self._ref_at(it.id)
        self.assertIsNotNone(row["reference_at"])
        self.assertEqual(row["reference_note"], "why")
        first_at = row["reference_at"]
        # re-mark preserves the original keep time; an empty note leaves the stored one alone
        self.assertTrue(self.s.mark_reference(it.id))
        row = self._ref_at(it.id)
        self.assertEqual(row["reference_at"], first_at)  # COALESCE preserved
        self.assertEqual(row["reference_note"], "why")  # empty note didn't clobber
        # unmark clears both, idempotently
        self.assertTrue(self.s.unmark_reference(it.id))
        self.assertTrue(
            self.s.unmark_reference(it.id)
        )  # still True (row exists), no error
        row = self._ref_at(it.id)
        self.assertIsNone(row["reference_at"])
        self.assertEqual(row["reference_note"], "")

    def test_soft_mark_fills_empty_note_but_never_overwrites(self):
        it = self._item()
        # soft mark on a fresh item: stamps time AND fills the empty note
        self.assertTrue(self.s.mark_reference(it.id, note="auto", overwrite_note=False))
        row = self._ref_at(it.id)
        self.assertIsNotNone(row["reference_at"])
        self.assertEqual(row["reference_note"], "auto")
        # operator writes a real note; a later soft re-mark must not clobber it
        self.assertTrue(self.s.mark_reference(it.id, note="operator reason"))
        self.assertTrue(
            self.s.mark_reference(it.id, note="auto again", overwrite_note=False)
        )
        self.assertEqual(self._ref_at(it.id)["reference_note"], "operator reason")
        # the hard (default) path still overwrites
        self.assertTrue(self.s.mark_reference(it.id, note="explicit overwrite"))
        self.assertEqual(self._ref_at(it.id)["reference_note"], "explicit overwrite")

    def test_mark_missing_item_returns_false(self):
        self.assertFalse(self.s.mark_reference("nope"))
        self.assertFalse(self.s.unmark_reference("nope"))
        self.assertFalse(self.s.keep("nope"))

    def test_reingest_preserves_reference_state(self):
        # CRITICAL INVARIANT: the ingest upsert must NEVER touch reference_at/reference_note.
        it = self._item(nid="a")
        self.s.mark_reference(it.id, note="keep this pattern")
        kept_at = self._ref_at(it.id)["reference_at"]
        # a source adapter re-ingests the same item (deterministic id, in-place update)
        fresh = make(native_id="a", title="updated title")
        fresh.status = "scored"
        self.s.upsert_item(fresh)
        row = self._ref_at(it.id)
        self.assertEqual(row["reference_at"], kept_at)  # untouched by re-ingest
        self.assertEqual(row["reference_note"], "keep this pattern")
        self.assertEqual(
            self.s.get_item(it.id).title, "updated title"
        )  # source field still updated

    def test_keep_stamps_item(self):
        it = self._item()
        self.assertTrue(self.s.keep(it.id, note="knowledge, not a build"))
        row = self._ref_at(it.id)
        self.assertIsNotNone(row["reference_at"])
        self.assertEqual(row["reference_note"], "knowledge, not a build")

    def test_set_reference_note_edits_and_clears_without_unkeeping(self):
        it = self._item()
        self.assertFalse(self.s.set_reference_note(it.id, "not kept yet"))
        self.assertIsNone(self._ref_at(it.id)["reference_at"])
        self.assertTrue(self.s.mark_reference(it.id, note="first reason"))
        kept_at = self._ref_at(it.id)["reference_at"]
        self.assertTrue(self.s.set_reference_note(it.id, "  edited reason  "))
        self.assertEqual(self._ref_at(it.id)["reference_note"], "edited reason")
        self.assertTrue(self.s.set_reference_note(it.id, ""))
        row = self._ref_at(it.id)
        self.assertEqual((row["reference_at"], row["reference_note"]), (kept_at, ""))
        self.assertFalse(self.s.set_reference_note("nope", "x"))

    def test_list_reference_filters_and_order(self):
        a = make(native_id="a", source_kind="rss")
        a.provenance["topic_tag"] = "prompt-injection"
        b = make(native_id="b", source_kind="x_bookmark")
        b.provenance["topic_tag"] = "local-ai"
        c = make(native_id="c", source_kind="rss")  # not kept
        self.s.upsert_many([a, b, c])
        self.s.mark_reference(a.id, note="na")
        self.s.mark_reference(b.id)
        # only kept items appear
        ids = {r["item"].id for r in self.s.list_reference()}
        self.assertEqual(ids, {a.id, b.id})
        # kind filter (source_kind column)
        self.assertEqual(
            [r["item"].id for r in self.s.list_reference(kind="x_bookmark")], [b.id]
        )
        # tag filter (provenance.topic_tag in JSON)
        self.assertEqual(
            [r["item"].id for r in self.s.list_reference(tag="prompt-injection")],
            [a.id],
        )
        # note rides along
        self.assertEqual(
            self.s.list_reference(tag="prompt-injection")[0]["reference_note"], "na"
        )
        # limit honoured even though tag/order are Python-side
        self.assertEqual(len(self.s.list_reference(limit=1)), 1)


class OlderStoreOpen(unittest.TestCase):
    """A store written by an earlier schema still opens and accepts writes."""

    def test_store_with_retired_bookmark_archive_column_and_ledger_opens(self):
        retired = "kara" "keep"  # the removed bookmark-archive integration's column/table prefix
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "intel.sqlite3"
            old = make(native_id="old")
            payload = json.loads(old.to_json())
            payload[f"{retired}_id"] = "bm-old"
            now = _iso(utcnow())
            conn = sqlite3.connect(path)
            conn.executescript(
                f"""
                CREATE TABLE items (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, source_kind TEXT NOT NULL,
                    native_id TEXT NOT NULL, dedupe_key TEXT NOT NULL, title TEXT, url TEXT,
                    canonical_url TEXT, author TEXT, status TEXT NOT NULL DEFAULT 'raw',
                    captured_at TEXT NOT NULL, published_at TEXT, {retired}_id TEXT,
                    payload TEXT NOT NULL, first_seen_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    reference_at TEXT, reference_note TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE {retired}_writes (
                    {retired}_id TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
                    remote_id TEXT NOT NULL DEFAULT '', written_at TEXT NOT NULL,
                    PRIMARY KEY ({retired}_id, kind, value)
                );
                """
            )
            conn.execute(
                "INSERT INTO items (id, source, source_kind, native_id, dedupe_key, title, url, "
                f"status, captured_at, {retired}_id, payload, first_seen_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (old.id, old.source, old.source_kind, old.native_id, old.dedupe_key, old.title,
                 old.url, old.status, now, "bm-old", json.dumps(payload), now, now),
            )
            conn.execute(
                f"INSERT INTO {retired}_writes VALUES ('bm-old', 'tag', 'ai', '', ?)", (now,)
            )
            conn.commit()
            conn.close()

            store = ItemStore(path)
            try:
                self.assertEqual(store.get_item(old.id).title, "Hello")
                old.title = "Hello again"
                store.upsert_item(old)
                store.upsert_item(make(native_id="new"))
                self.assertEqual(store.get_item(old.id).title, "Hello again")
                self.assertEqual(store.count_items(), 2)
            finally:
                store.close()


class ReadOnlyOpen(unittest.TestCase):
    """The read-only open guarantee."""

    def test_read_only_open_cannot_write(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "intel.sqlite3"
            store = ItemStore(path)
            it = make(native_id="a")
            store.upsert_item(it)
            store.mark_reference(it.id, note="kept")
            store.close()

            ro = ItemStore(path, read_only=True)
            self.assertTrue(ro.read_only)
            self.assertEqual(len(ro.list_reference()), 1)  # reads fine
            with self.assertRaises(
                sqlite3.OperationalError
            ):  # writes are rejected by the engine
                ro.mark_reference(it.id, note="nope")
            ro.close()


def _draft(**over) -> InboxResultDraft:
    """One normalized result draft; keyword overrides shape the case under test."""
    base = dict(
        category="tool",
        domain="finance",
        subject_identity="Ripgrep",
        title="ripgrep is a fast code search tool",
        body="Recursive search with sane defaults.",
        decision_question="Should we adopt ripgrep for code search?",
        admission_reason=(
            "The source shows a faster search path that could replace the current workflow."
        ),
        result_kind="new",
        claim_status="supported",
        claim_text="ripgrep outruns grep on large trees",
        suggested_destination="",
        route_mode="manual",
    )
    base.update(over)
    if "subject_identity" in over and "decision_question" not in over:
        base["decision_question"] = (
            f"Should we adopt {base['subject_identity']} for the current workflow?"
        )
    return InboxResultDraft(**base)


class InboxResultRecording(unittest.TestCase):
    """``record_item_analysis``: one brief plus all of its result decisions, or nothing at all."""

    def setUp(self):
        self.s = ItemStore(":memory:")

    def tearDown(self):
        self.s.close()

    def _item(self, native_id, *, kind="rss", source="rss"):
        item = IntelItem(
            source=source,
            source_kind=kind,
            native_id=native_id,
            title=f"Item {native_id}",
            url=f"https://{native_id}",
        )
        self.s.upsert_item(item)
        return item

    def _record(self, item, drafts, *, intent="curated_feed", **kw):
        return self.s.record_item_analysis(
            item.id,
            f"brief for {item.native_id}",
            drafts,
            brief_kind=kw.pop("brief_kind", "brief"),
            source_intent=intent,
            **kw,
        )

    def _all(self, **kw):
        kw.setdefault("scope", "all")
        kw.setdefault("review_state", None)
        return self.s.list_inbox_results(**kw)

    def test_no_result_reason_persists_in_the_analysis_ledger(self):
        item = self._item("background-only")
        recorded = self._record(
            item,
            [],
            no_result_reason="  Background context only; no selected route.  ",
        )

        self.assertEqual(
            recorded["no_result_reason"],
            "Background context only; no selected route.",
        )
        self.assertEqual(self.s.get_brief(item.id), "brief for background-only")
        self.assertEqual(self._all(), [])
        ledger = self.s.inbox_analysis_state()[item.id]
        self.assertEqual(ledger["result_ids"], [])
        self.assertEqual(
            ledger["no_result_reason"],
            "Background context only; no selected route.",
        )

    def test_invalid_analysis_routes_write_nothing(self):
        item = self._item("invalid-route")
        invalid = (
            ([_draft()], {"no_result_reason": "Background only."}),
            ([], {}),
        )
        for drafts, routes in invalid:
            with self.subTest(routes=sorted(routes)):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    self._record(item, drafts, **routes)
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    self.s.stage_item_analysis(
                        item.id,
                        "2026-08-21T00:00:00+00:00:test",
                        0,
                        "staged brief for invalid route",
                        drafts,
                        brief_kind="brief",
                        source_intent="curated_feed",
                        **routes,
                    )
        self.assertIsNone(self.s.get_brief(item.id))
        self.assertEqual(self._all(), [])
        self.assertNotIn(item.id, self.s.inbox_analysis_state())
        self.assertEqual(self.s.list_pending_item_analyses(), [])

    def test_staging_rejects_every_final_table_constraint_before_writing(self):
        item = self._item("invalid-staged-value")
        invalid = (
            ("category", _draft(category="unknown"), {}, "curated_feed"),
            ("importance", _draft(importance="urgent"), {}, "curated_feed"),
            ("result_kind", _draft(result_kind="replacement"), {}, "curated_feed"),
            ("route_mode", _draft(route_mode="automatic"), {}, "curated_feed"),
            ("claim_status", _draft(claim_status="maybe"), {}, "curated_feed"),
            ("domain_null", _draft(domain=None), {}, "curated_feed"),
            ("subject_null", _draft(subject_identity=None), {}, "curated_feed"),
            ("title_null", _draft(title=None), {}, "curated_feed"),
            ("body_null", _draft(body=None), {}, "curated_feed"),
            ("claim_text_null", _draft(claim_text=None), {}, "curated_feed"),
            (
                "destination_null",
                _draft(suggested_destination=None),
                {},
                "curated_feed",
            ),
            ("install_target_null", _draft(install_target=None), {}, "curated_feed"),
            ("review_state", _draft(), {"review_state": "pending"}, "curated_feed"),
            ("source_intent", _draft(), {}, "unknown"),
        )
        for label, draft, kwargs, source_intent in invalid:
            with self.subTest(label=label):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.s.stage_item_analysis(
                        item.id,
                        "2026-08-21T00:00:00+00:00:constraints",
                        0,
                        "must not persist",
                        [draft],
                        brief_kind="brief",
                        source_intent=source_intent,
                        **kwargs,
                    )
                self.assertIsNone(self.s.get_brief(item.id))
                self.assertEqual(self.s.list_pending_item_analyses(), [])

    def test_draft_importance_defaults_to_medium(self):
        self.assertEqual(_draft().importance, "medium")

    def test_brief_result_and_primary_evidence_commit_together(self):
        item = self._item("a")
        rec = self._record(item, [_draft(importance="high")])
        self.assertEqual((rec["created"], rec["attached"], rec["updates"]), (1, 0, 0))
        self.assertEqual(self.s.get_brief(item.id), "brief for a")
        [row] = self._all()
        self.assertEqual(rec["result_ids"], [row["id"]])
        self.assertEqual(
            (
                row["category"],
                row["importance"],
                row["review_state"],
                row["decision_question"],
                row["admission_reason"],
                row["inbox_admission"],
            ),
            (
                "tool",
                "high",
                "new",
                "Should we adopt ripgrep for code search?",
                (
                    "The source shows a faster search path that could replace "
                    "the current workflow."
                ),
                "decision",
            ),
        )
        self.assertEqual(row["canonical_key"], "tool:ripgrep")
        [evidence] = row["evidence"]
        self.assertEqual(
            (evidence["item_id"], evidence["evidence_role"]), (item.id, "primary")
        )
        self.assertEqual(evidence["source_intent"], "curated_feed")
        self.assertFalse(row["saved_by_operator"])

    def test_existing_unused_retired_output_column_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "retained-column.sqlite3"
            first = ItemStore(path)
            fresh_cols = {
                row["name"]
                for row in first._conn.execute("PRAGMA table_info(inbox_results)")
            }
            self.assertNotIn("retired_output", fresh_cols)
            first.close()
            conn = sqlite3.connect(path)
            conn.execute(
                "ALTER TABLE inbox_results ADD COLUMN retired_output "
                "TEXT NOT NULL DEFAULT ''"
            )
            conn.commit()
            conn.close()

            reopened = ItemStore(path)
            item = IntelItem(
                source="rss",
                source_kind="rss",
                native_id="retained-column",
                title="Retained column",
                url="https://retained-column",
            )
            reopened.upsert_item(item)
            result_id = reopened.record_item_analysis(
                item.id,
                "brief",
                [
                    _draft(
                        subject_identity="AI audio tool",
                        suggested_destination="studio",
                    )
                ],
                brief_kind="brief",
                source_intent="curated_feed",
            )["result_ids"][0]
            stored = reopened.get_inbox_result(result_id)
            self.assertNotIn("retired_output", stored)
            reopened.close()

    def test_invalid_importance_rolls_the_whole_analysis_back(self):
        item = self._item("a")
        with self.assertRaises(sqlite3.IntegrityError):
            self._record(item, [_draft(importance="urgent")])
        self.assertIsNone(self.s.get_brief(item.id))
        self.assertEqual(self._all(), [])

    def test_invalid_decision_rejects_every_draft_before_any_analysis_write(self):
        for question in (
            "   ",
            None,
            "Review FooTool?",
            "Should we compare Foo and Bar?",
            "Should we decide whether to act on Foo?",
        ):
            with self.subTest(question=question):
                item = self._item(f"invalid-{question!r}")
                drafts = [
                    _draft(subject_identity="Good tool"),
                    _draft(subject_identity="Bad tool", decision_question=question),
                ]
                with self.assertRaisesRegex(
                    ValueError, "result draft 2 is invalid: decision_question"
                ):
                    self._record(item, drafts)
                self.assertIsNone(self.s.get_brief(item.id))
                self.assertNotIn(item.id, self.s.inbox_analysis_state())
                self.assertEqual(
                    self.s.get_inbox_results_for_items([item.id]), {item.id: []}
                )

    def test_missing_admission_reason_rejects_analysis_before_any_write(self):
        item = self._item("missing-admission-reason")
        with self.assertRaisesRegex(
            ValueError, "result draft 1 is invalid: admission_reason is empty"
        ):
            self._record(item, [_draft(admission_reason="  ")])

        self.assertIsNone(self.s.get_brief(item.id))
        self.assertEqual(self._all(), [])

    def test_a_no_result_analysis_still_persists_its_brief(self):
        item = self._item("a")
        rec = self._record(item, [], no_result_reason="No separate result.")
        self.assertEqual(rec["created"], 0)
        self.assertEqual(self.s.get_brief(item.id), "brief for a")
        self.assertEqual(self._all(), [])

    def test_an_unknown_item_writes_nothing(self):
        with self.assertRaises(KeyError):
            self.s.record_item_analysis(
                "ghost",
                "brief",
                [_draft()],
                brief_kind="brief",
                source_intent="curated_feed",
            )
        self.assertEqual(self.s.list_briefs(), [])
        self.assertEqual(self._all(), [])

    def test_a_rejected_result_rolls_the_whole_analysis_back(self):
        item = self._item("a")
        drafts = [
            _draft(subject_identity="Good tool"),
            _draft(category="rumour", subject_identity="Bad tool"),
        ]
        with self.assertRaises(sqlite3.IntegrityError):
            self._record(item, drafts)
        self.assertIsNone(self.s.get_brief(item.id))  # the brief went back with it
        self.assertEqual(self._all(), [])

    def test_many_evidence_items_attach_to_one_result(self):
        first, second = self._item("a"), self._item("b")
        self._record(first, [_draft(importance="high")])
        rec = self._record(
            second,
            [_draft(importance="low", title="a different write-up of the same tool")],
            intent="generic_feed",
        )
        self.assertEqual((rec["created"], rec["attached"]), (0, 1))
        [row] = self._all()
        self.assertEqual(rec["result_ids"], [row["id"]])
        self.assertEqual(row["importance"], "high")
        self.assertEqual(
            [(e["item_id"], e["evidence_role"]) for e in row["evidence"]],
            [(first.id, "primary"), (second.id, "supporting")],
        )
        self.assertEqual(
            row["title"], "ripgrep is a fast code search tool"
        )  # first title stands

    def test_one_source_can_yield_several_results(self):
        item = self._item("a")
        rec = self._record(
            item,
            [
                _draft(subject_identity="Ripgrep"),
                _draft(category="learning", subject_identity="eBPF tracing lab"),
                _draft(category="opportunity", subject_identity="Immunefi Foo bounty"),
            ],
        )
        self.assertEqual(rec["created"], 3)
        self.assertEqual(len(set(rec["result_ids"])), 3)
        rows = self._all()
        self.assertEqual(
            {r["category"] for r in rows}, {"tool", "learning", "opportunity"}
        )
        for row in rows:
            self.assertEqual([e["evidence_role"] for e in row["evidence"]], ["primary"])

    def test_automatic_route_selection_is_any_domain_to_an_active_project(self):
        current = self._item("automatic-current")
        recorded = self._record(
            current,
            [
                _draft(
                    category="tool",
                    domain="finance",
                    subject_identity="Log analytics tool",
                    route_mode="auto_candidate",
                    suggested_destination="studio",
                ),
                _draft(
                    category="learning",
                    domain="ai",
                    subject_identity="Orchard AI security lesson",
                    route_mode="auto_candidate",
                    suggested_destination="orchard",
                ),
                _draft(
                    category="learning",
                    domain="security",
                    subject_identity="Orchard cloud review lesson",
                    route_mode="auto_candidate",
                    suggested_destination="orchard",
                ),
                _draft(
                    category="method",
                    domain="general",
                    subject_identity="Wireline ops method",
                    route_mode="auto_candidate",
                    suggested_destination="wireline",
                ),
                _draft(
                    category="project_change",
                    domain="ai",
                    subject_identity="Manual Wireline change",
                    route_mode="manual",
                    suggested_destination="wireline",
                ),
            ],
        )

        with mock.patch.dict(os.environ, {"PROJECTS_MAP": "/nonexistent/projects.json"}):
            self.assertEqual(self.s.list_automatic_project_routes(), [])

        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            routes = self.s.list_automatic_project_routes()
        ids = recorded["result_ids"]
        # Two Orchard results from the SAME source item collapse to one note.
        orchard = [r for r in routes if r["suggested_destination"] == "orchard"]
        self.assertEqual(len(orchard), 1)
        kept = orchard[0]["result_id"]
        self.assertIn(kept, {ids[1], ids[2]})
        self.assertIn({"result_id": ids[3], "suggested_destination": "wireline"}, routes)
        self.assertEqual(len(routes), 2)
        self.assertTrue(self.s.is_project_routable_result(ids[2]))
        self.assertTrue(self.s.is_active_inbox_result(ids[2]))

        # Once the kept sibling's note lands, the other sibling still never routes.
        action = self.s.request_inbox_action(
            kept, "send_candidate", destination="workstation:orchard", actor="classifier",
        )
        self.s.transition_inbox_action(
            action.id, state="succeeded", actor="classifier", receipt="file:workstation:orchard#x",
        )
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            after = self.s.list_automatic_project_routes()
        self.assertEqual(after, [{"result_id": ids[3], "suggested_destination": "wireline"}])

    def test_a_bookmarked_post_and_its_quote_route_one_note(self):
        """The operator bookmarks a post and a quote of it; the original itself quotes a third
        post. Overlapping tweet ids make one story, so the repo gets one note, not two."""
        def x_bookmark(native_id, *, quoted_id, root_id):
            item = IntelItem(
                source="x-bookmark", source_kind="x_bookmark", native_id=native_id,
                title=f"Post {native_id}", url=f"https://x.com/a/status/{native_id}",
                enrichment={"thread": {"quoted_id": quoted_id, "root_id": root_id, "parent_id": None}},
            )
            self.s.upsert_item(item)
            return item

        original = x_bookmark("100", quoted_id="50", root_id="100")
        quote = x_bookmark("200", quoted_id="100", root_id="200")
        unrelated = x_bookmark("300", quoted_id=None, root_id="300")
        ids = [
            self._record(item, [_draft(
                category="learning", domain="security", subject_identity=f"Lesson {n}",
                route_mode="auto_candidate", suggested_destination="orchard",
            )], intent="saved_by_operator")["result_ids"][0]
            for n, item in enumerate((original, quote, unrelated))
        ]
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            routes = [r["result_id"] for r in self.s.list_automatic_project_routes()]
        self.assertEqual(len(routes), 2)
        self.assertEqual(len({ids[0], ids[1]} & set(routes)), 1)
        self.assertIn(ids[2], routes)

    def _batch_card(self, item_ids, identity, project):
        """Admit a batch-triage proposal as an automatic candidate, the way live triage does."""
        run_id = self.s.start_focus_review_run("", "live", window_start=None, window_end=None)
        proposal_id, added = self.s.upsert_focus_proposal(
            {
                "identity_key": identity, "kind": "Coding workflow", "title": f"Batch {identity}",
                "what_it_is": "A bounded agent code-review loop.",
                "proposal": "Trial the bounded review loop on one repository.",
                "decision_question": "Can one repository use the bounded review loop?",
                "project": project, "evidence": "Author claim.", "evidence_status": "claimed",
                "source_item_ids": list(item_ids), "source_urls": [],
            },
            run_id=run_id, area="", mode="live",
        )
        return self.s.admit_focus_proposal(
            proposal_id, new_source_ids=added, route_mode="auto_candidate"
        )

    def _triage_card(self, item_ids, identity, *, show_me=False, **fields):
        """A live batch-triage proposal admitted as a card; ``fields`` adds importance/check."""
        run_id = self.s.start_focus_review_run("", "live", window_start=None, window_end=None)
        proposal_id, added = self.s.upsert_focus_proposal(
            {
                "identity_key": identity, "kind": "Tool to try", "title": f"Card {identity}",
                "what_it_is": "A tool.", "proposal": "Install it in the setup.",
                "decision_question": "Should the setup use it?", "project": "homelab",
                "evidence": "Author claim.", "evidence_status": "claimed",
                "source_item_ids": list(item_ids), "source_urls": [], **fields,
            },
            run_id=run_id, area="", mode="live",
        )
        return self.s.admit_focus_proposal(proposal_id, new_source_ids=added, show_me=show_me)

    def test_card_takes_proposal_importance_and_check_and_defaults_to_medium(self):
        high = self._triage_card([self._item("high").id], "high", importance="high",
                                 check_question="Which profiles enable browser tools?")
        plain = self._triage_card([self._item("plain").id], "plain")
        self.assertEqual(
            (self.s.get_inbox_result(high)["importance"],
             self.s.get_inbox_result(high)["check_question"]),
            ("high", "Which profiles enable browser tools?"),
        )
        self.assertEqual(
            (self.s.get_inbox_result(plain)["importance"],
             self.s.get_inbox_result(plain)["check_question"]),
            ("medium", ""),
        )
        with self.assertRaises(ValueError):
            self._triage_card([self._item("bad").id], "bad", importance="urgent")

    def test_refresh_takes_new_importance_and_question_only_with_new_sources(self):
        first = self._item("first")
        question = "Which profiles enable browser tools?"
        card = self._triage_card([first.id], "tool", importance="high", check_question=question)

        # Same sources: the card keeps its importance and check question.
        self._triage_card([first.id], "tool", importance="low", check_question="Other?")
        row = self.s.get_inbox_result(card)
        self.assertEqual((row["importance"], row["check_question"]), ("high", question))

        # New source: the new judgment's importance and question.
        second = self._item("second")
        self._triage_card([first.id, second.id], "tool", importance="medium",
                          check_question="Does any job pin v0.22?")
        row = self.s.get_inbox_result(card)
        self.assertEqual(
            (row["importance"], row["check_question"]), ("medium", "Does any job pin v0.22?")
        )

    def _filed_earlier(self, item, *, actor="classifier"):
        """An earlier card on ``item`` whose project note already landed."""
        earlier = self._record(item, [_draft(
            category="method", domain="ai", subject_identity="Bounded agent-review loops",
            route_mode="auto_candidate", suggested_destination="homelab",
        )], intent="saved_by_operator")["result_ids"][0]
        receipt = f"file:server:docs/WIRELINE.md#<!-- inbox-result:{earlier} -->"
        action = self.s.request_inbox_action(
            earlier, "send_candidate", destination="workstation:homelab", actor=actor,
        )
        self.assertTrue(self.s.transition_inbox_action(
            action.id, state="succeeded", actor=actor, receipt=receipt, mark_seen=True,
        ))
        return earlier, receipt

    def test_a_story_filed_automatically_earlier_is_auto_filed_not_written_again(self):
        bookmark = self._item("1000000000000000001", kind="x_bookmark", source="x-bookmark")
        earlier, receipt = self._filed_earlier(bookmark)
        again = self._batch_card([bookmark.id], "bounded-review", "homelab")
        elsewhere = self._batch_card([bookmark.id], "bounded-review-wireline", "wireline")
        fresh = self._item("other-source", kind="x_bookmark", source="x-bookmark")
        new_source = self._batch_card([fresh.id], "other-review", "homelab")

        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            routes = {r["result_id"] for r in self.s.list_automatic_project_routes()}
            counts = self.s.count_inbox_results()
            queue = {r["id"] for r in self.s.list_inbox_results(auto_filed=False)}
            unfiled = {r["id"] for r in self.s.list_inbox_results(
                auto_filed=False, show_me_in_queue=False)}
            filed = self.s.list_inbox_results(auto_filed=True, review_state=None)
            card = self.s.get_inbox_result(again)
            other_project = self.s.get_inbox_result(elsewhere)

        # no second note for the story; another project or a new source still routes
        self.assertEqual(routes, {elsewhere, new_source})
        # the card is built on a bookmark, so it is show_me: auto-filed and still in the default
        # queue, but not in the not-auto-filed view
        self.assertTrue(card["show_me"])
        self.assertEqual(queue, {elsewhere, new_source, again})
        self.assertEqual(unfiled, {elsewhere, new_source})
        self.assertEqual((counts["all"], counts["auto_filed"], counts["unfiled"]), (3, 1, 2))
        self.assertEqual({r["id"] for r in filed}, {earlier, again})
        self.assertTrue(card["auto_filed"])
        self.assertEqual(card["actions"], [])  # the earlier card's receipt, not a copied one
        self.assertEqual(
            {k: card["story_filing"][k] for k in ("result_id", "destination", "receipt")},
            {"result_id": earlier, "destination": "workstation:homelab", "receipt": receipt},
        )
        self.assertIsNone(other_project["story_filing"])
        self.assertFalse(other_project["auto_filed"])

        # a newer decision on the card returns it to the queue; the story note is still not rewritten
        extra = self._item("1000000000000000002", kind="x_bookmark", source="x-bookmark")
        self.assertEqual(
            self._batch_card([bookmark.id, extra.id], "bounded-review", "homelab"), again
        )
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            self.assertNotIn(again, {r["result_id"] for r in self.s.list_automatic_project_routes()})
            self.assertFalse(self.s.get_inbox_result(again)["auto_filed"])
            self.assertEqual(self.s.count_inbox_results()["auto_filed"], 0)

    def test_an_operator_filing_of_the_story_leaves_the_new_card_in_the_queue(self):
        bookmark = self._item("1000000000000000001", kind="x_bookmark", source="x-bookmark")
        self._filed_earlier(bookmark, actor="operator")
        again = self._batch_card([bookmark.id], "bounded-review", "homelab")
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            self.assertEqual(self.s.list_automatic_project_routes(), [])
            card = self.s.get_inbox_result(again)
            self.assertEqual(self.s.count_inbox_results()["auto_filed"], 0)
        self.assertFalse(card["auto_filed"])
        self.assertIsNone(card["story_filing"])

    def test_a_withdrawn_filing_still_blocks_rerouting_but_no_longer_counts_as_filed(self):
        bookmark = self._item("1000000000000000001", kind="x_bookmark", source="x-bookmark")
        earlier, receipt = self._filed_earlier(bookmark)
        action_id = self.s.get_inbox_result(earlier)["actions"][0]["id"]
        self.assertFalse(self.s.record_inbox_action_withdrawal(10_000, actor="operator"))
        self.assertTrue(self.s.record_inbox_action_withdrawal(
            action_id, actor="operator", error="Withdrawal failed: host down"))
        failed = self.s.get_inbox_result(earlier)["actions"][0]
        self.assertEqual((failed["withdrawn_at"], failed["withdraw_error"]),
                         (None, "Withdrawal failed: host down"))
        self.assertTrue(self.s.record_inbox_action_withdrawal(
            action_id, actor="operator", receipt=receipt))
        self.assertFalse(self.s.record_inbox_action_withdrawal(
            action_id, actor="operator", receipt=receipt))
        again = self._batch_card([bookmark.id], "bounded-review", "homelab")
        self.assertTrue(self.s.set_inbox_review_state(earlier, "new"))

        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)}):
            routes = self.s.list_automatic_project_routes()
            counts = self.s.count_inbox_results()
            first = self.s.get_inbox_result(earlier)
            card = self.s.get_inbox_result(again)

        # neither the withdrawn card nor its story sibling is filed again automatically ...
        self.assertEqual(routes, [])
        # ... and neither counts as filed any more
        self.assertEqual(counts["auto_filed"], 0)
        self.assertFalse(first["auto_filed"])
        self.assertFalse(card["auto_filed"])
        self.assertIsNone(card["story_filing"])
        withdrawn = first["actions"][0]
        self.assertIsNotNone(withdrawn["withdrawn_at"])
        self.assertEqual((withdrawn["delivery_state"], withdrawn["receipt"],
                          withdrawn["withdraw_error"]), ("succeeded", receipt, ""))
        events = [row["event_kind"] for row in self.s._conn.execute(
            "SELECT event_kind FROM inbox_result_action_events WHERE action_id = ? ORDER BY id",
            (action_id,))]
        self.assertEqual(events[-2:], ["withdraw_failed", "withdrawn"])

        # an explicit operator send re-requests the withdrawn send as a fresh delivery
        reopened = self.s.request_inbox_action(
            earlier, "send_candidate", destination="workstation:homelab"
        )
        self.assertEqual((reopened.id, reopened.delivery_state, reopened.receipt),
                         (action_id, "pending", ""))
        row = self.s.get_inbox_result(earlier)["actions"][0]
        self.assertEqual((row["withdrawn_at"], row["withdraw_error"]), (None, ""))

    def test_repeating_one_analysis_creates_nothing_new(self):
        item = self._item("a")
        first = self._record(item, [_draft()])
        again = self._record(item, [_draft()])
        self.assertEqual((again["created"], again["attached"]), (0, 0))
        self.assertEqual(again["result_ids"], first["result_ids"])
        [row] = self._all()
        self.assertEqual(len(row["evidence"]), 1)

    def test_an_explicit_update_creates_a_child_result(self):
        parent_item, update_item = self._item("a"), self._item("b")
        parent = self._record(parent_item, [_draft()])["result_ids"][0]
        rec = self._record(
            update_item,
            [
                _draft(
                    result_kind="update", title="ripgrep 15 drops the old regex engine"
                )
            ],
        )
        self.assertEqual((rec["created"], rec["updates"]), (1, 1))
        child = self.s.get_inbox_result(rec["result_ids"][0])
        self.assertNotEqual(child["id"], parent)
        self.assertEqual(
            (child["result_kind"], child["updates_result_id"]), ("update", parent)
        )
        self.assertEqual(child["updates_title"], "ripgrep is a fast code search tool")
        self.assertEqual(self.s.count_inbox_results()["updates"], 1)

    def test_an_update_does_not_link_to_a_parent_hidden_as_reference(self):
        parent_item, update_item = self._item("parent"), self._item("update")
        parent = self._record(parent_item, [_draft()])["result_ids"][0]
        child_id = self._record(
            update_item,
            [_draft(result_kind="update", title="ripgrep changes its regex engine")],
        )["result_ids"][0]
        self.s._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (parent,),
        )
        self.s._conn.commit()

        child = self.s.get_inbox_result(child_id)
        self.assertEqual(child["updates_result_id"], parent)
        self.assertEqual(child["updates_title"], "")

    def test_an_update_with_no_parent_is_recorded_as_a_new_result(self):
        item = self._item("a")
        rec = self._record(
            item, [_draft(result_kind="update", subject_identity="Never seen")]
        )
        self.assertEqual((rec["created"], rec["updates"]), (1, 0))
        row = self.s.get_inbox_result(rec["result_ids"][0])
        self.assertEqual((row["result_kind"], row["updates_result_id"]), ("new", None))

    def _review_events(self, result_id):
        return [
            tuple(e)
            for e in self.s._conn.execute(
                "SELECT from_state, to_state, actor, reason FROM inbox_result_review_events "
                "WHERE result_id = ? ORDER BY id",
                (result_id,),
            ).fetchall()
        ]

    def test_a_new_source_resurfaces_a_dismissed_result(self):
        first, second = self._item("a"), self._item("b")
        result_id = self._record(first, [_draft()])["result_ids"][0]
        self.s.set_inbox_review_state(result_id, "dismissed", reason="not for me")
        rec = self._record(second, [_draft()])
        self.assertEqual((rec["reopened"], rec["attached"]), (1, 1))
        row = self.s.get_inbox_result(result_id)
        self.assertEqual((row["review_state"], row["dismiss_reason"]), ("new", ""))
        self.assertEqual(
            self._review_events(result_id)[-1],
            (
                "dismissed",
                "new",
                "classifier",
                f"new source: {second.id}; previously dismissed: not for me",
            ),
        )
        again = self._record(second, [_draft()])
        self.assertEqual((again["reopened"], again["attached"]), (0, 0))

    def test_a_new_source_resurfaces_a_seen_result(self):
        first, second = self._item("a"), self._item("b")
        result_id = self._record(first, [_draft()])["result_ids"][0]
        self.s.set_inbox_review_state(result_id, "seen")
        rec = self._record(second, [_draft()])
        self.assertEqual(rec["reopened"], 1)
        self.assertEqual(self.s.get_inbox_result(result_id)["review_state"], "new")
        self.assertEqual(
            self._review_events(result_id)[-1],
            ("seen", "new", "classifier", f"new source: {second.id}"),
        )

    def test_resurfacing_uses_the_new_decision_and_primary_source(self):
        for state in ("dismissed", "seen"):
            with self.subTest(state=state):
                first = self._item(f"expired-{state}")
                second = self._item(f"fresh-{state}")
                old = _draft(subject_identity=f"Opportunity {state}", title="Expired offer")
                result_id = self._record(first, [old])["result_ids"][0]
                self.s.set_inbox_review_state(result_id, state, reason="expired")
                prior_events = self._review_events(result_id)
                fresh = _draft(
                    subject_identity=old.subject_identity,
                    title="New application window",
                    body="The next round is open until next month.",
                    decision_question="Should we apply to the new round?",
                    admission_reason="A new application window creates a current choice.",
                    importance="high",
                )
                self._record(second, [fresh])
                row = self.s.get_inbox_result(result_id)
                for field in ("title", "body", "decision_question", "admission_reason", "importance"):
                    self.assertEqual(row[field], getattr(fresh, field))
                self.assertEqual(
                    [(e["item_id"], e["evidence_role"]) for e in row["evidence"]],
                    [(second.id, "primary"), (first.id, "supporting")],
                )
                self.assertEqual(self._review_events(result_id)[:-1], prior_events)
                # Neither old-source nor new-source retries replace the current decision.
                self._record(first, [old])
                self._record(second, [_draft(subject_identity=old.subject_identity)])
                self.assertEqual(self.s.get_inbox_result(result_id)["title"], fresh.title)

    def test_reanalysing_the_same_source_does_not_resurface(self):
        item = self._item("a")
        result_id = self._record(item, [_draft()])["result_ids"][0]
        self.s.set_inbox_review_state(result_id, "dismissed", reason="not for me")
        rec = self._record(item, [_draft()])
        self.assertEqual(rec["reopened"], 0)
        self.assertEqual(
            self.s.get_inbox_result(result_id)["review_state"], "dismissed"
        )

    def test_a_new_source_never_reopens_an_archived_result(self):
        first, second = self._item("a"), self._item("b")
        result_id = self._record(first, [_draft()])["result_ids"][0]
        self.s.set_inbox_review_state(result_id, "dismissed", reason="not for me")
        with self.s._tx() as conn:
            conn.execute(
                "UPDATE inbox_results SET archived_at = ? WHERE id = ?",
                ("2026-01-01T00:00:00+00:00", result_id),
            )
        rec = self._record(second, [_draft()])
        self.assertEqual((rec["reopened"], rec["attached"]), (0, 1))
        row = self.s.get_inbox_result(result_id)
        self.assertEqual(
            (row["review_state"], row["dismiss_reason"]), ("dismissed", "not for me")
        )

    def test_a_deliberate_save_reopens_a_dismissed_result(self):
        first = self._item("a")
        save = self._item("s", kind="x_bookmark", source="x-bookmark")
        result_id = self._record(first, [_draft()])["result_ids"][0]
        self.s.set_inbox_review_state(result_id, "dismissed", reason="not for me")
        rec = self._record(
            save, [_draft()], intent="saved_by_operator", brief_kind="save"
        )
        self.assertEqual(rec["reopened"], 1)
        row = self.s.get_inbox_result(result_id)
        self.assertEqual((row["review_state"], row["dismiss_reason"]), ("new", ""))
        self.assertTrue(row["saved_by_operator"])
        events = self.s._conn.execute(
            "SELECT from_state, to_state, actor FROM inbox_result_review_events "
            "WHERE result_id = ? ORDER BY id",
            (result_id,),
        ).fetchall()
        self.assertEqual(
            [tuple(e) for e in events][-1], ("dismissed", "new", "classifier")
        )

    def test_browse_filters_narrow_the_current_scope(self):
        feed, save = (
            self._item("a"),
            self._item("s", kind="x_bookmark", source="x-bookmark"),
        )
        self._record(
            feed,
            [
                _draft(
                    category="learning",
                    domain="finance",
                    subject_identity="Sigma rules for RDP",
                )
            ],
        )
        self._record(
            save, [_draft(subject_identity="Ripgrep")], intent="saved_by_operator"
        )
        self.assertEqual(len(self.s.list_inbox_results()), 2)
        self.assertEqual(
            [r["category"] for r in self.s.list_inbox_results(category="learning")],
            ["learning"],
        )
        self.assertEqual(
            [r["domain"] for r in self.s.list_inbox_results(domain="finance")],
            ["finance", "finance"],
        )
        saved = self.s.list_inbox_results(saved_only=True)
        self.assertEqual([r["subject_identity"] for r in saved], ["Ripgrep"])
        self.assertEqual(
            [r["domain"] for r in self.s.list_inbox_results(query="sigma")], ["finance"]
        )
        with self.assertRaises(ValueError):
            self.s.list_inbox_results(scope="nonsense")

    def test_current_decisions_span_domains_without_rewriting_review_history(self):
        ids = []
        for domain in ("finance", "ai", "general", "security", "policy"):
            result_id = self._record(
                self._item(f"domain-{domain}"),
                [_draft(domain=domain, subject_identity=f"Decision for {domain}")],
            )["result_ids"][0]
            ids.append(result_id)
        self.assertTrue(self.s.set_inbox_review_state(ids[1], "seen"))
        self.assertTrue(self.s.set_inbox_review_state(ids[2], "dismissed", reason="not now"))
        before = [tuple(row) for row in self.s._conn.execute(
            "SELECT * FROM inbox_result_review_events ORDER BY id"
        )]
        rows = self.s.list_inbox_results(review_state=None)
        self.assertEqual({row["id"] for row in rows}, set(ids))
        self.assertTrue(all(row["is_active"] for row in rows))
        self.assertEqual(self.s.count_inbox_results()["all"], 3)
        self.assertEqual(self.s.count_inbox_results()["archive"], 0)
        summary = self.s.inbox_last_analysis_summary()
        self.assertEqual(summary["analysed"], 5)
        self.assertEqual(summary["decisions"], 5)
        self.assertEqual(
            [row["id"] for row in self.s.list_inbox_results(domain="ai", review_state=None)],
            [ids[1]],
        )
        self.assertEqual(self.s.get_inbox_result(ids[2])["dismiss_reason"], "not now")
        self.assertEqual(before, [tuple(row) for row in self.s._conn.execute(
            "SELECT * FROM inbox_result_review_events ORDER BY id"
        )])
        action = self.s.request_inbox_action(ids[3], "acknowledge")
        self.assertIsNotNone(action.id)

    def test_reference_admission_is_hidden_from_current_lists(self):
        visible_item, reference_item = self._item("visible"), self._item("reference")
        visible_id = self._record(
            visible_item, [_draft(subject_identity="Visible tool")]
        )["result_ids"][0]
        reference_id = self._record(
            reference_item, [_draft(subject_identity="Reference tool")]
        )["result_ids"][0]
        self.s._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (reference_id,),
        )
        self.s._conn.commit()

        self.assertEqual(
            [row["id"] for row in self.s.list_inbox_results(scope="current", review_state=None)],
            [visible_id],
        )
        self.assertEqual(
            self.s.list_inbox_results(scope="current", review_state=None)[0]["id"],
            visible_id,
        )
        self.assertEqual(self.s.count_inbox_results()["all"], 1)
        self.assertEqual(
            self.s.get_inbox_result(reference_id)["inbox_admission"], "reference"
        )
        self.assertEqual(
            [row["id"] for row in self.s.list_inbox_results(scope="archive", review_state=None)],
            [reference_id],
        )
        self.assertFalse(self.s.set_inbox_review_state(reference_id, "seen"))
        self.assertEqual(
            self.s.get_inbox_result(reference_id)["review_state"],
            "new",
        )

        history = self.s.get_inbox_results_for_items([reference_item.id])
        self.assertEqual(
            [row["id"] for row in history[reference_item.id]], [reference_id]
        )

    def test_archived_result_preserves_history_and_never_reactivates(self):
        old_item = self._item("archive-old")
        old_draft = _draft(subject_identity="Archived tooling decision")
        old_id = self._record(old_item, [old_draft])["result_ids"][0]
        action = self.s.request_inbox_action(old_id, "acknowledge")
        self.assertTrue(
            self.s.transition_inbox_action(
                action.id,
                state="succeeded",
                actor="operator",
                receipt="ack:archive-old",
            )
        )
        self.assertTrue(self.s.set_inbox_review_state(old_id, "seen"))
        self.assertTrue(self.s.set_inbox_review_state(old_id, "new"))
        pending = self.s.request_inbox_action(
            old_id, "queue", destination="in-flight-project"
        )

        active_item = self._item("archive-active")
        active_id = self._record(
            active_item,
            [_draft(subject_identity="New tooling decision")],
        )["result_ids"][0]
        off_topic_item = self._item("archive-off-topic")
        off_topic_id = self._record(
            off_topic_item,
            [_draft(domain="ai", subject_identity="Generic coding tool")],
        )["result_ids"][0]
        with self.s._tx() as conn:
            conn.execute(
                "UPDATE inbox_results SET archived_at = ? WHERE id = ?",
                ("2026-09-07T00:00:00+00:00", old_id),
            )

        archived = self.s.get_inbox_result(old_id)
        archived_at = archived["archived_at"]
        self.assertTrue(archived_at)
        self.assertFalse(archived["is_active"])
        self.assertEqual(
            {
                (row["action_kind"], row["delivery_state"], row["receipt"])
                for row in archived["actions"]
            },
            {
                ("acknowledge", "succeeded", "ack:archive-old"),
                ("queue", "pending", ""),
            },
        )
        self.assertEqual(len(archived["evidence"]), 1)
        self.assertEqual(
            self.s._conn.execute(
                "SELECT COUNT(*) AS n FROM inbox_result_action_events WHERE action_id = ?",
                (action.id,),
            ).fetchone()["n"],
            2,
        )
        self.assertEqual(
            self.s._conn.execute(
                "SELECT COUNT(*) AS n FROM inbox_result_review_events WHERE result_id = ?",
                (old_id,),
            ).fetchone()["n"],
            2,
        )
        self.assertIsNone(self.s.get_inbox_result(active_id)["archived_at"])
        self.assertIsNone(self.s.get_inbox_result(off_topic_id)["archived_at"])

        self.assertEqual(
            {row["id"] for row in self.s.list_inbox_results(scope="current", review_state=None)},
            {active_id, off_topic_id},
        )
        self.assertEqual(
            {row["id"] for row in self.s.list_inbox_results(scope="archive", review_state=None)},
            {old_id},
        )
        self.assertEqual(
            (self.s.count_inbox_results()["all"], self.s.count_inbox_results()["archive"]),
            (2, 1),
        )
        self.assertTrue(self.s.is_active_inbox_result(active_id))
        self.assertTrue(self.s.is_active_inbox_result(off_topic_id))
        self.assertFalse(self.s.set_inbox_review_state(old_id, "dismissed"))
        self.assertTrue(
            self.s.transition_inbox_action(
                pending.id,
                state="succeeded",
                actor="operator",
                receipt="file:in-flight-project#receipt",
                mark_seen=True,
            )
        )
        settled_after_archive = self.s.get_inbox_result(old_id)
        self.assertEqual(settled_after_archive["archived_at"], archived_at)
        self.assertEqual(settled_after_archive["review_state"], "new")
        settled_action = next(
            row for row in settled_after_archive["actions"] if row["id"] == pending.id
        )
        self.assertEqual(
            (settled_action["delivery_state"], settled_action["receipt"]),
            ("succeeded", "file:in-flight-project#receipt"),
        )
        self.assertEqual(
            self.s._conn.execute(
                "SELECT COUNT(*) AS n FROM inbox_result_review_events WHERE result_id = ?",
                (old_id,),
            ).fetchone()["n"],
            2,
        )
        self.assertFalse(
            self.s.transition_inbox_action(
                pending.id,
                state="succeeded",
                actor="operator",
                receipt="forged:replacement",
            )
        )
        with self.assertRaises(PermissionError):
            self.s.request_inbox_action(old_id, "track")

        later_evidence = self._item("archive-later-evidence")
        repeated = self._record(later_evidence, [old_draft])
        self.assertEqual(repeated["result_ids"], [old_id])
        after_replay = self.s.get_inbox_result(old_id)
        self.assertEqual(after_replay["archived_at"], archived_at)
        self.assertFalse(after_replay["is_active"])
        self.assertEqual(len(after_replay["evidence"]), 2)


class InboxResultActionTransitions(unittest.TestCase):
    """Explicit actions are compare-and-set with a receipt or an error — never a silent success."""

    def setUp(self):
        self.s = ItemStore(":memory:")
        self.primary = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="a",
            title="Primary",
            url="https://a",
        )
        self.supporting = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="b",
            title="Supporting",
            url="https://b",
        )
        for item in (self.primary, self.supporting):
            self.s.upsert_item(item)
        self.result_id = self.s.record_item_analysis(
            self.primary.id,
            "brief",
            [_draft()],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]

    def tearDown(self):
        self.s.close()

    def _actions(self):
        return self.s._conn.execute(
            "SELECT * FROM inbox_result_actions ORDER BY id"
        ).fetchall()

    def _events(self, action_id):
        return [
            tuple(r)
            for r in self.s._conn.execute(
                "SELECT event_kind, from_state, to_state FROM inbox_result_action_events "
                "WHERE action_id = ? ORDER BY id",
                (action_id,),
            )
        ]

    def test_requesting_twice_reuses_the_pending_action(self):
        first = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        again = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        self.assertEqual((first.id, first.delivery_state), (again.id, "pending"))
        self.assertEqual(len(self._actions()), 1)
        self.assertEqual(self._events(first.id), [("requested", "", "pending")])

    def test_a_different_destination_is_a_different_action(self):
        one = self.s.request_inbox_action(self.result_id, "queue", destination="postcard")
        two = self.s.request_inbox_action(
            self.result_id, "queue", destination="inspector"
        )
        self.assertNotEqual(one.id, two.id)
        self.assertNotEqual(one.idempotency_key, two.idempotency_key)
        self.assertEqual(len(self._actions()), 2)

    def test_unknown_result_and_unknown_action_kind_are_refused(self):
        with self.assertRaises(KeyError):
            self.s.request_inbox_action("ghost", "keep")
        with self.assertRaises(ValueError):
            self.s.request_inbox_action(self.result_id, "detonate")
        self.assertEqual(self._actions(), [])

    def test_reference_result_cannot_create_a_durable_action(self):
        self.s._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (self.result_id,),
        )
        self.s._conn.commit()

        with self.assertRaises(PermissionError):
            self.s.request_inbox_action(self.result_id, "keep")
        self.assertEqual(self._actions(), [])

    def test_a_terminal_state_needs_its_receipt_or_error(self):
        action = self.s.request_inbox_action(self.result_id, "acknowledge")
        for kwargs in (
            {"state": "succeeded"},
            {"state": "succeeded", "receipt": "   "},
            {"state": "failed"},
            {"state": "pending", "receipt": "r"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self.s.transition_inbox_action(
                        action.id, actor="operator", **kwargs
                    )
        self.assertEqual(self._actions()[0]["delivery_state"], "pending")

    def test_compare_and_set_accepts_only_the_identical_terminal_transition(self):
        for action_kind in (
            "send_candidate",
            "track",
            "acknowledge",
            "install",
            "uninstall",
        ):
            with self.subTest(action_kind=action_kind):
                action = self.s.request_inbox_action(
                    self.result_id,
                    action_kind,
                    destination=action_kind,
                )
                self.assertTrue(
                    self.s.transition_inbox_action(
                        action.id,
                        state="succeeded",
                        actor="first",
                        receipt=f"{action_kind}:1",
                    )
                )
                self.assertTrue(
                    self.s.transition_inbox_action(
                        action.id,
                        state="succeeded",
                        actor="duplicate",
                        receipt=f"{action_kind}:1",
                    )
                )
                self.assertFalse(
                    self.s.transition_inbox_action(
                        action.id,
                        state="succeeded",
                        actor="conflict",
                        receipt=f"{action_kind}:2",
                    )
                )
                self.assertFalse(
                    self.s.transition_inbox_action(
                        action.id,
                        state="failed",
                        actor="conflict",
                        error="late failure",
                    )
                )
                self.assertFalse(
                    self.s.transition_inbox_action(
                        action.id,
                        expected_state="succeeded",
                        state="failed",
                        actor="conflict",
                        error="terminal overwrite",
                    )
                )
                row = next(row for row in self._actions() if row["id"] == action.id)
                self.assertEqual(
                    (row["delivery_state"], row["receipt"], row["error"]),
                    ("succeeded", f"{action_kind}:1", ""),
                )
                self.assertEqual(
                    self._events(action.id),
                    [
                        ("requested", "", "pending"),
                        ("transitioned", "pending", "succeeded"),
                    ],
                )
        self.assertFalse(
            self.s.transition_inbox_action(
                9999, state="succeeded", actor="operator", receipt="ack:3"
            )
        )

    def test_failed_duplicate_requires_the_identical_error_and_receipt(self):
        action = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        self.assertTrue(
            self.s.transition_inbox_action(
                action.id,
                state="failed",
                actor="first",
                receipt="partial",
                error="disk full",
            )
        )
        self.assertTrue(
            self.s.transition_inbox_action(
                action.id,
                state="failed",
                actor="duplicate",
                receipt="partial",
                error="disk full",
            )
        )
        self.assertFalse(
            self.s.transition_inbox_action(
                action.id,
                state="failed",
                actor="conflict",
                receipt="",
                error="disk full",
            )
        )
        self.assertFalse(
            self.s.transition_inbox_action(
                action.id,
                state="failed",
                actor="conflict",
                receipt="partial",
                error="timeout",
            )
        )
        row = self._actions()[0]
        self.assertEqual(
            (row["delivery_state"], row["receipt"], row["error"]),
            ("failed", "partial", "disk full"),
        )
        self.assertEqual(
            self._events(action.id),
            [("requested", "", "pending"), ("transitioned", "pending", "failed")],
        )

    def test_a_failed_action_keeps_its_error_and_can_be_retried(self):
        action = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        self.assertTrue(
            self.s.transition_inbox_action(
                action.id, state="failed", actor="operator", error="OSError: disk full"
            )
        )
        failed = self._actions()[0]
        self.assertEqual(
            (failed["delivery_state"], failed["error"]),
            ("failed", "OSError: disk full"),
        )
        retried = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        self.assertEqual(retried.id, action.id)
        self.assertEqual(
            (retried.delivery_state, retried.error, retried.receipt),
            ("pending", "", ""),
        )
        self.assertEqual(len(self._actions()), 1)
        self.assertEqual(self._events(action.id)[-1], ("retried", "failed", "pending"))

    def test_a_succeeded_action_marks_an_unread_result_seen(self):
        action = self.s.request_inbox_action(self.result_id, "acknowledge")
        self.s.transition_inbox_action(
            action.id,
            state="succeeded",
            actor="operator",
            receipt="ack:1",
            mark_seen=True,
        )
        self.assertEqual(
            self.s.get_inbox_result(self.result_id)["review_state"], "seen"
        )
        self.assertEqual(self.s.count_inbox_results()["all"], 0)

    def test_operator_replay_marks_auto_filed_seen_without_rewriting_receipt(self):
        action = self.s.request_inbox_action(
            self.result_id, "send_candidate", destination="server:wireline"
        )
        self.s.transition_inbox_action(
            action.id, state="succeeded", actor="classifier", receipt="file:todo#marker"
        )
        before = dict(self._actions()[0])
        events = self._events(action.id)
        for _ in range(2):
            self.assertTrue(self.s.transition_inbox_action(
                action.id, state="succeeded", actor="operator",
                receipt="file:todo#marker", mark_seen=True,
            ))
        self.assertEqual(dict(self._actions()[0]), before)
        self.assertEqual(self._events(action.id), events)
        self.assertEqual(self.s.get_inbox_result(self.result_id)["review_state"], "seen")
        reviews = self.s._conn.execute(
            "SELECT actor, from_state, to_state FROM inbox_result_review_events "
            "WHERE result_id = ?", (self.result_id,),
        ).fetchall()
        self.assertEqual([tuple(row) for row in reviews], [("operator", "new", "seen")])

    def test_a_succeeded_action_never_resurrects_a_dismissed_result(self):
        self.s.set_inbox_review_state(self.result_id, "dismissed", reason="no")
        action = self.s.request_inbox_action(self.result_id, "acknowledge")
        self.s.transition_inbox_action(
            action.id,
            state="succeeded",
            actor="operator",
            receipt="ack:1",
            mark_seen=True,
        )
        self.assertEqual(
            self.s.get_inbox_result(self.result_id)["review_state"], "dismissed"
        )

    def test_a_failed_action_leaves_the_result_unread(self):
        action = self.s.request_inbox_action(
            self.result_id, "queue", destination="postcard"
        )
        self.s.transition_inbox_action(
            action.id, state="failed", actor="operator", error="boom", mark_seen=True
        )
        self.assertEqual(self.s.get_inbox_result(self.result_id)["review_state"], "new")

    def test_keep_stamps_only_the_primary_source(self):
        self.s.record_item_analysis(
            self.supporting.id,
            "brief",
            [_draft()],
            brief_kind="brief",
            source_intent="generic_feed",
        )
        action = self.s.request_inbox_action(self.result_id, "keep")
        self.assertTrue(self.s.complete_inbox_keep(action.id))
        kept = {r["item"].id: r for r in self.s.list_reference()}
        self.assertEqual(set(kept), {self.primary.id})
        self.assertEqual(kept[self.primary.id]["reference_note"], "")
        row = self._actions()[0]
        self.assertEqual(
            (row["delivery_state"], row["receipt"]),
            ("succeeded", f"item:{self.primary.id}"),
        )
        self.assertEqual(
            self.s.get_inbox_result(self.result_id)["review_state"], "seen"
        )
        self.assertTrue(
            self.s.complete_inbox_keep(action.id)
        )  # identical completion is idempotent
        self.s._conn.execute(
            "UPDATE inbox_result_actions SET receipt = ? WHERE id = ?",
            ("item:conflict", action.id),
        )
        self.assertFalse(self.s.complete_inbox_keep(action.id))
        self.assertEqual(self._actions()[0]["receipt"], "item:conflict")

    def test_keep_never_clobbers_an_operator_note(self):
        self.s.mark_reference(self.primary.id, note="my own reason")
        action = self.s.request_inbox_action(self.result_id, "keep")
        self.assertTrue(self.s.complete_inbox_keep(action.id))
        kept = {r["item"].id: r for r in self.s.list_reference()}
        self.assertEqual(kept[self.primary.id]["reference_note"], "my own reason")

    def test_keep_stores_an_entered_note_on_the_primary_source(self):
        self.s.mark_reference(self.primary.id, note="my own reason")
        action = self.s.request_inbox_action(self.result_id, "keep")
        self.assertTrue(self.s.complete_inbox_keep(action.id, note="  sharper reason "))
        kept = {r["item"].id: r for r in self.s.list_reference()}
        self.assertEqual(set(kept), {self.primary.id})
        self.assertEqual(kept[self.primary.id]["reference_note"], "sharper reason")
        # an already-settled Keep still takes a newly entered note, but a blank one changes nothing
        self.assertTrue(self.s.complete_inbox_keep(action.id, note="later reason"))
        self.assertTrue(self.s.complete_inbox_keep(action.id))
        kept = {r["item"].id: r for r in self.s.list_reference()}
        self.assertEqual(kept[self.primary.id]["reference_note"], "later reason")
        self.assertEqual(len(self._actions()), 1)

    def test_keep_refuses_an_action_of_another_kind(self):
        action = self.s.request_inbox_action(self.result_id, "acknowledge")
        self.assertFalse(self.s.complete_inbox_keep(action.id))
        self.assertEqual(self._actions()[0]["delivery_state"], "pending")

    def test_review_state_changes_are_validated_and_journalled(self):
        with self.assertRaises(ValueError):
            self.s.set_inbox_review_state(self.result_id, "archived")
        self.assertFalse(self.s.set_inbox_review_state("ghost", "seen"))
        self.assertTrue(
            self.s.set_inbox_review_state(self.result_id, "dismissed", reason="noise")
        )
        self.assertTrue(
            self.s.set_inbox_review_state(self.result_id, "dismissed")
        )  # no-op
        self.assertEqual(
            self.s.get_inbox_result(self.result_id)["dismiss_reason"], "noise"
        )
        events = [
            tuple(r)
            for r in self.s._conn.execute(
                "SELECT from_state, to_state, reason FROM inbox_result_review_events "
                "WHERE result_id = ? ORDER BY id",
                (self.result_id,),
            )
        ]
        self.assertEqual(events, [("new", "dismissed", "noise")])