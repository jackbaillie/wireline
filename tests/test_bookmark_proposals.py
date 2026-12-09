"""Bookmark actions are manual, source-idempotent and independent of editorial transport."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import inbox_analysis, triage
from intel.bookmark_proposals import DEFERRED_REASON, admit_groups
from intel.focus import FocusRegistry
from intel.brief_engine import BriefResult
from intel.schema import InboxResultDraft, IntelItem, utcnow
from intel.store import ItemStore


class BookmarkProposalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = ItemStore(Path(directory.name) / "intel.sqlite3")
        self.addCleanup(self.store.close)
        self.bookmarks = []

    def item(self, name, *, kind="x_bookmark", root=None):
        item = IntelItem(source="test", source_kind=kind, native_id=name,
                         title=name, url=f"https://example.test/{name}")
        if root is not None:
            item.enrichment["thread"] = {"root_id": root}
        self.store.upsert_item(item)
        self.bookmarks.append({"id": item.id, "url": item.url,
                               "saved_text": "A reusable method.", "brief": "Stored read."})
        return item

    def group(self, *items, project="", kind="try", **overrides):
        return {"source_ids": [item.id for item in items], "featured": False,
                "title": "A bounded experiment", "summary": "A concrete saved workflow.",
                "likely_intent": "Try this in my setup.",
                "action": {"kind": kind, "proposal": "Evaluate the workflow on a real task.",
                           "project": project}, **overrides}

    def admit(self, *groups):
        return admit_groups(self.store, list(groups), self.bookmarks)

    def draft(self, name="Workflow suggestion"):
        return InboxResultDraft(
            category="project_change", domain="general", subject_identity=name,
            title=name, body="Evaluate the concrete workflow.", importance="high",
            decision_question="Should we try this workflow?",
            admission_reason="A concrete improvement to current work.",
            route_mode="auto_candidate", suggested_destination="wireline",
        )

    def test_every_action_kind_admits_manual_active_evidence_without_delivery(self):
        groups = [self.group(self.item(kind), kind=kind,
                             project="wireline" if kind == "implement" else "")
                  for kind in ("implement", "try", "investigate")]
        receipts = self.admit(*groups)
        self.assertEqual([r["status"] for r in receipts], ["admitted"] * 3)
        for group, receipt in zip(groups, receipts):
            card = self.store.get_inbox_result(receipt["result_id"])
            assert card is not None
            self.assertEqual(card["route_mode"], "manual")
            self.assertEqual(card["suggested_destination"], group["action"]["project"])
            self.assertEqual(card["review_state"], "new")
            self.assertIsNone(card["archived_at"])
            self.assertTrue(card["show_me"])
            self.assertEqual(card["actions"], [])
            self.assertEqual([e["item_id"] for e in card["evidence"]], group["source_ids"])
            self.assertIn("manual", receipt["marker"].lower())
            self.assertNotIn(receipt["result_id"], receipt["marker"])
            self.assertIn(group["summary"], card["body"])
            self.assertIn(f"Inferred save intent: {group['likely_intent']}", card["body"])
            self.assertEqual(
                card["decision_question"],
                f"Should we {group['action']['kind']} {group['title']}?",
            )
            [proposal] = self.store.bookmark_action_cards(
                group["action"]["kind"], group["action"]["project"],
            )
            self.assertEqual(proposal["proposal"], group["action"]["proposal"])
        self.assertEqual(self.store.list_automatic_project_routes(), [])

    def test_reference_and_unclear_groups_write_nothing(self):
        item = self.item("reference")
        with mock.patch.object(self.store, "start_focus_review_run") as start:
            self.assertEqual(self.admit(self.group(item, action=None),
                                       self.group(item, action={"kind": "reference"})), [])
        start.assert_not_called()

    def test_title_order_and_action_changes_do_not_refresh_existing_card(self):
        first, second = self.item("one"), self.item("two")
        original = self.admit(self.group(first, second))[0]
        before = self.store.get_inbox_result(original["result_id"])
        rerun = self.admit(self.group(second, first, title="Renamed", kind="implement"))[0]
        self.assertEqual(rerun["status"], "existing")
        self.assertEqual(rerun["result_id"], original["result_id"])
        self.assertEqual(self.store.get_inbox_result(original["result_id"]), before)

    def test_dismissed_and_archived_cards_are_reported_without_reopening(self):
        for state in ("dismissed", "archived"):
            with self.subTest(state=state):
                item = self.item(state)
                receipt = self.admit(self.group(item))[0]
                result_id = receipt["result_id"]
                self.store.set_inbox_review_state(result_id, "dismissed", actor="operator",
                                                 reason="Not for me")
                if state == "archived":
                    with self.store._tx() as conn:
                        conn.execute("UPDATE inbox_results SET archived_at=? WHERE id=?",
                                     (utcnow().isoformat(), result_id))
                before = self.store.get_inbox_result(result_id)
                repeated = self.admit(self.group(item, title="Different grouping"))[0]
                self.assertEqual(repeated["status"], "existing")
                self.assertIn(state, repeated["marker"])
                self.assertIn("not reopened", repeated["marker"])
                self.assertEqual(self.store.get_inbox_result(result_id), before)

    def test_regrouped_sources_reuse_multiple_cards(self):
        first, second = self.item("one"), self.item("two")
        originals = self.admit(self.group(first), self.group(second))
        receipt = self.admit(self.group(first, second))[0]
        self.assertEqual(receipt["status"], "existing")
        self.assertEqual(set(receipt["result_ids"]), {r["result_id"] for r in originals})
        self.assertEqual(self.store._conn.execute("SELECT COUNT(*) FROM inbox_results").fetchone()[0], 2)

    def test_regrouping_only_admits_novel_sources_preserving_dismissal(self):
        old, new = self.item("old"), self.item("new")
        previous = self.admit(self.group(old))[0]["result_id"]
        self.store.set_inbox_review_state(previous, "dismissed", actor="operator")
        before = self.store.get_inbox_result(previous)
        receipt = self.admit(self.group(old, new))[0]
        self.assertEqual(receipt["source_ids"], [old.id, new.id])
        self.assertEqual(receipt["status"], "admitted")
        self.assertIn("dismissed", receipt["marker"])
        self.assertIn("manual", receipt["marker"].lower())
        self.assertEqual(self.store.get_inbox_result(previous), before)
        card = self.store.get_inbox_result(receipt["result_id"])
        assert card is not None
        self.assertEqual([e["item_id"] for e in card["evidence"]], [new.id])
        self.assertEqual(self.admit(self.group(new, old))[0]["status"], "existing")

    def test_historical_auto_card_is_reused_without_route_conversion(self):
        item = self.item("historical")
        recorded = self.store.record_item_analysis(
            item.id, "Historical read.", [self.draft()], brief_kind="save",
            source_intent="saved_by_operator",
        )
        result_id = recorded["result_ids"][0]
        before = self.store.get_inbox_result(result_id)
        receipt = self.admit(self.group(item))[0]
        self.assertEqual(receipt["result_id"], result_id)
        self.assertEqual(receipt["status"], "existing")
        self.assertIn("automatic", receipt["marker"])
        self.assertNotIn("manual", receipt["marker"].lower())
        self.assertNotIn(result_id, receipt["marker"])
        self.assertEqual(self.store.get_inbox_result(result_id), before)

    def test_next_day_reply_same_action_reuses_open_dismissed_and_archived_cards(self):
        for state in ("new", "dismissed", "archived"):
            with self.subTest(state=state):
                root = self.item(f"root-{state}")
                result_id = self.admit(self.group(root))[0]["result_id"]
                if state != "new":
                    self.store.set_inbox_review_state(result_id, "dismissed", actor="operator")
                if state == "archived":
                    with self.store._tx() as conn:
                        conn.execute("UPDATE inbox_results SET archived_at=? WHERE id=?",
                                     (utcnow().isoformat(), result_id))
                before = self.store.get_inbox_result(result_id)
                reply = self.item(f"reply-{state}", root=root.native_id)
                group = self.group(reply, title="Another saved reply")
                group["action"]["proposal"] = "  EVALUATE the workflow on a real task.  "
                receipt = self.admit(group)[0]
                self.assertEqual(receipt["status"], "existing")
                self.assertEqual(receipt["result_id"], result_id)
                self.assertEqual(receipt["source_ids"], [reply.id])
                self.assertEqual(self.store.get_inbox_result(result_id), before)
                if state != "new":
                    self.assertIn(state, receipt["marker"])
                    self.assertIn("not reopened", receipt["marker"])

    def test_different_idea_in_same_thread_is_not_merged(self):
        root = self.item("root")
        first = self.admit(self.group(root))[0]
        reply = self.item("reply", root=root.native_id)
        group = self.group(reply)
        group["action"]["proposal"] = "Evaluate a different workflow for unrelated tasks."
        second = self.admit(group)[0]
        self.assertEqual(second["status"], "admitted")
        self.assertNotEqual(second["result_id"], first["result_id"])

    def test_failure_returns_receipt_and_continues_other_actions(self):
        first, second = self.item("bad"), self.item("good")
        original = self.store.admit_focus_proposal
        calls = 0

        def admit(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("write refused")
            return original(*args, **kwargs)

        with mock.patch.object(self.store, "admit_focus_proposal", side_effect=admit):
            receipts = self.admit(self.group(first), self.group(second))
        self.assertEqual([r["status"] for r in receipts], ["failed", "admitted"])
        self.assertIn("failed", receipts[0]["marker"])
        self.assertNotIn("manual", receipts[0]["marker"].lower())
        self.assertNotIn("result_id", receipts[0])
        retry = self.admit(self.group(first))[0]
        self.assertEqual(retry["status"], "admitted")

    def test_missing_evidence_fails_instead_of_creating_orphan_card(self):
        group = {**self.group(), "source_ids": ["missing"]}
        receipt = self.admit(group)[0]
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(self.store._conn.execute("SELECT COUNT(*) FROM inbox_results").fetchone()[0], 0)

    def test_reader_staging_retains_brief_and_verdict_but_defers_bookmark_card(self):
        item = self.item("reader")
        verdict = json.dumps({"verdict": "proposal", "project": "wireline"})
        result = BriefResult(ok=True, brief="Full stored read.", results=[self.draft()],
                             focus_lead="Try the workflow.", item_verdict=verdict)
        inbox_analysis.stage_story_analysis(
            self.store, inbox_analysis.StoryCall(item), result, batch_id="reader", rank=0,
        )
        pending = self.store.list_pending_item_analyses()[0]
        self.assertEqual(pending["drafts"], [])
        self.assertEqual(pending["brief_md"], "Full stored read.")
        self.assertEqual(pending["item_verdict"], verdict)
        recorded = self.store.materialize_pending_item_analysis(item.id)
        assert recorded is not None
        self.assertEqual(recorded["result_ids"], [])
        self.assertEqual(recorded["no_result_reason"], DEFERRED_REASON)

    def test_pending_pre_cutover_bookmark_drafts_defer_but_other_sources_do_not(self):
        for kind in ("x_bookmark", "rss"):
            item = self.item(kind, kind=kind)
            self.store.stage_item_analysis(
                item.id, kind, 0, "Stored read.", [self.draft(kind)], brief_kind="save",
                source_intent="saved_by_operator" if kind == "x_bookmark" else "curated_feed",
            )
            recorded = self.store.materialize_pending_item_analysis(item.id)
            assert recorded is not None
            self.assertEqual(bool(recorded["result_ids"]), kind != "x_bookmark")

    def test_batch_defers_bookmark_and_mixed_proposals_but_keeps_security_urgent(self):
        # Route eligibility reads the operator's project map (configs/projects.json, gitignored);
        # pin it so the auto-candidate route does not depend on a local file.
        projects = mock.patch("intel.brief_engine.load_project_map",
                              return_value={"wireline": "This pipeline"})
        projects.start()
        self.addCleanup(projects.stop)
        saved, ambient = self.item("saved"), self.item("ambient", kind="rss")
        inputs = [{"id": item.id, "is_save": item == saved, "entry": {}}
                  for item in (saved, ambient)]

        def proposal(identity, ids):
            return {"identity_key": identity, "kind": "try", "title": identity,
                    "what_it_is": "Workflow.", "proposal": "Try the workflow.",
                    "decision_question": "Try it?", "project": "wireline", "focus_area": "",
                    "source_item_ids": ids, "source_urls": [], "evidence": "Saved source.",
                    "evidence_status": "claimed", "needs_operator": False, "show_me": False}

        parsed = {"items": [], "warnings": [], "general": None,
                  "proposals": [proposal("bookmark", [saved.id]),
                                proposal("mixed", [saved.id, ambient.id]),
                                proposal("ambient", [ambient.id])],
                  "urgent": [{"group": "security", "item_ids": [saved.id], "home": "security",
                              "text": "Active exploitation affects the operator's stack.",
                              "urls": [saved.url]}]}
        push = mock.Mock()
        with mock.patch.object(triage, "select_inputs", return_value=(inputs, [], [])), \
             mock.patch.object(triage, "triage_context", return_value={"open_proposals": []}), \
             mock.patch.object(triage, "build_payload", return_value="Test input"), \
             mock.patch.object(triage, "parse_triage_response", return_value=parsed), \
             mock.patch.object(triage, "_write_save_verdicts"), \
             mock.patch.object(triage.topic_push, "triage_general_live", return_value=False):
            result = triage.run_triage(
                self.store, FocusRegistry(()), {"wireline": "Intelligence pipeline"},
                call=mock.Mock(return_value=(True, "test reply", "")), push=push,
                log=lambda *_: None,
            )
        self.assertEqual(result["status"], "ok", result["error"])
        self.assertEqual([p["title"] for p in result["proposals"]], ["ambient"])
        self.assertEqual(result["proposals"][0]["route_mode"], "auto_candidate")
        push.assert_called_once()
        self.assertEqual(push.call_args.args[0], "urgent")
        self.assertEqual(len(result["urgent"]), 1)
        self.assertEqual(self.store.bookmark_proposal_cards([saved.id]), [])


if __name__ == "__main__":
    unittest.main()
