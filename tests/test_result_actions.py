"""Filesystem and SQLite contracts for durable Inbox result actions."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import project_delivery, result_actions
from intel.schema import InboxResultDraft, IntelItem
from intel.project_delivery import ProjectDeliveryError, ProjectTarget
from intel.store import ItemStore


ACTIVE_PROJECTS_MAP = Path(__file__).parent / "fixtures" / "projects_active.json"
# The intro and heading a missing docs/WIRELINE.md is created with.
CREATED_LIST = (
    "# Wireline list\n\nEntries are delivered by Wireline for review; "
    "the repo\u2019s own work lives in docs/TODO.md.\n\n## Inbox\n"
)


def _draft(
    *,
    category: str = "tool",
    domain: str = "finance",
    route_mode: str = "manual",
    destination: str = "",
    subject: str | None = None,
) -> InboxResultDraft:
    return InboxResultDraft(
        category=category,
        domain=domain,
        subject_identity=subject or f"subject-{category}",
        title=f"Result {category}",
        body="Review this result before doing any project work.",
        decision_question=(
            f"Should we adopt {subject or 'subject-' + category} for agent work?"
        ),
        admission_reason=(
            "The source presents a concrete change that could alter the current agent workflow."
        ),
        result_kind="new",
        route_mode=route_mode,
        suggested_destination=destination,
        claim_status="unverified",
        claim_text="The source makes a concrete claim.",
    )


class ResultActionServiceTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)})
        env.start()
        self.addCleanup(env.stop)
        self.store = ItemStore(":memory:")
        self.root = Path(tempfile.mkdtemp())
        self.primary = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="primary",
            title="Primary source",
            url="https://example.test/primary",
        )
        self.supporting = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="supporting",
            title="Supporting source",
            url="https://example.test/supporting",
        )
        for item in (self.primary, self.supporting):
            self.store.upsert_item(item)
        self.result_id = self.store.record_item_analysis(
            self.primary.id,
            "brief",
            [_draft()],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        self.store.record_item_analysis(
            self.supporting.id,
            "brief",
            [_draft()],
            brief_kind="brief",
            source_intent="generic_feed",
        )

    def tearDown(self):
        self.store.close()

    def actions(self) -> list[dict]:
        return list(self.store.get_inbox_result(self.result_id)["actions"])

    def project_target(self, name: str, *, root: Path | None = None) -> ProjectTarget:
        projects = root or self.root / "projects"
        repo = projects / name
        repo.mkdir(parents=True, exist_ok=True)
        (repo / ".git").mkdir(exist_ok=True)
        return ProjectTarget(
            key=f"{project_delivery.LOCAL_HOST}:{name}",
            name=name,
            host=project_delivery.LOCAL_HOST,
            root=projects,
        )

    def routable_result(
        self, destination: str, *, subject: str = "Routable candidate",
        importance: str | None = None,
    ) -> str:
        """Record a card the classifier routes automatically to ``destination``."""
        draft = _draft(category="method", route_mode="auto_candidate",
                       destination=destination, subject=subject)
        if importance:
            draft.importance = importance
        self.result_id = self.store.record_item_analysis(
            self.primary.id, subject, [draft], brief_kind="brief", source_intent="curated_feed",
        )["result_ids"][0]
        return self.result_id

    def test_project_candidate_is_written_once_with_a_real_receipt(self):
        target = self.project_target("wireline")
        self.routable_result("wireline")
        project = target.root / target.name
        todo = project / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        original = "# TODO\n\n## High\n\n- [ ] Existing operator item\n"
        todo.write_text(original, encoding="utf-8")

        first = result_actions.send_project_candidate(
            self.store,
            self.result_id,
            target=target,
        )
        second = result_actions.send_project_candidate(
            self.store,
            self.result_id,
            target=target,
        )

        self.assertTrue(first.ok)
        self.assertEqual((second.ok, second.action_id), (True, first.action_id))
        text = todo.read_text(encoding="utf-8")
        self.assertIn("Existing operator item", text)
        self.assertEqual(text.count(f"inbox-result:{self.result_id}"), 1)
        self.assertTrue(first.receipt.startswith(f"file:server:{todo.resolve()}#"))
        action = self.actions()[0]
        self.assertEqual(action["delivery_state"], "succeeded")
        self.assertEqual(action["receipt"], first.receipt)
        self.assertEqual(
            self.store.get_inbox_result(self.result_id)["review_state"], "new"
        )

    def test_operator_send_puts_the_card_and_its_notes_in_the_repo_todo(self):
        target = self.project_target("wireline")
        todo = target.root / target.name / "docs" / "TODO.md"
        todo.parent.mkdir(parents=True)
        todo.write_text("# TODO\n\n- [ ] Existing operator item\n", encoding="utf-8")
        marker = f"<!-- wireline-todo:{self.result_id} -->"

        first = result_actions.send_project_todo(
            self.store, self.result_id, target=target,
            note="  try it on the\n  staging box first ", today="2026-11-09",
        )
        again = result_actions.send_project_todo(
            self.store, self.result_id, target=target, note="then prod", today="2026-11-10",
        )
        repeat = result_actions.send_project_todo(
            self.store, self.result_id, target=target, note="then prod", today="2026-11-10",
        )

        self.assertEqual((first.ok, first.message), (True, "Added to wireline's to-do"))
        self.assertEqual((again.ok, again.message), (True, "Added to wireline's to-do"))
        self.assertEqual((repeat.ok, repeat.message), (True, "Already in wireline's to-do"))
        self.assertEqual({again.action_id, repeat.action_id}, {first.action_id})
        self.assertEqual(
            first.receipt, f"server:wireline/docs/TODO.md#wireline-todo:{self.result_id}"
        )
        text = todo.read_text("utf-8")
        self.assertTrue(text.startswith(
            "# TODO\n\n- [ ] Existing operator item\n\n## From Wireline\n\n- [ ] **Result tool** — "
        ))
        self.assertEqual(text.count(marker), 1)
        self.assertTrue(text.endswith(
            "  Operator note 2026-11-09: try it on the staging box first\n"
            "  Operator note 2026-11-10: then prod\n"
        ))
        self.assertFalse((todo.parent / "WIRELINE.md").exists())
        [action] = self.actions()
        self.assertEqual(
            (action["action_kind"], action["destination"], action["delivery_state"],
             action["receipt"]),
            ("send_candidate", "todo:server:wireline", "succeeded", first.receipt),
        )
        self.assertEqual(
            self.store.get_inbox_result(self.result_id)["review_state"], "seen"
        )

    def test_sent_candidate_is_filed_under_the_cards_importance(self):
        target = self.project_target("wireline")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        low_id = self.routable_result(
            "wireline", subject="Low importance candidate", importance="low"
        )
        medium_id = self.routable_result("wireline", subject="Medium importance candidate")

        for result_id in (low_id, medium_id):
            outcome = result_actions.send_project_candidate(self.store, result_id, target=target)
            self.assertTrue(outcome.ok, outcome.message)

        text = todo.read_text("utf-8")
        medium, low_section = text.split("### Medium\n", 1)[1].split("### Low\n", 1)
        self.assertIn(f"inbox-result:{medium_id}", medium)
        self.assertIn(f"inbox-result:{low_id}", low_section)
        self.assertLess(text.index("### Medium"), text.index("### Low"))

    def automatic_candidate(self):
        target = self.project_target("orchard")
        draft = _draft(
            category="learning",
            domain="security",
            subject="Automatic security review candidate",
            route_mode="auto_candidate",
            destination="orchard",
        )
        draft.importance = "high"
        self.result_id = self.store.record_item_analysis(
            self.primary.id,
            "automatic candidate",
            [draft],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        delivered = result_actions.send_project_candidate(
            self.store, self.result_id, target=target
        )
        self.assertTrue(delivered.ok, delivered.message)
        return target, delivered

    def test_operator_send_of_an_auto_filed_card_moves_its_entry_to_the_repo_todo(self):
        target, delivered = self.automatic_candidate()
        wireline_list = target.root / target.name / "docs" / "WIRELINE.md"
        self.assertEqual(
            self.store.get_inbox_result(self.result_id)["review_state"], "new"
        )
        self.assertEqual(result_actions.list_status(self.store.get_inbox_result(self.result_id)),
                         "Already in: orchard queue")

        sent = result_actions.send_project_todo(
            self.store, self.result_id, target=target, targets=(target,),
            note="hunt this first", today="2026-11-09",
        )

        self.assertEqual((sent.ok, sent.message), (True, "Moved from orchard's queue to its to-do"))
        self.assertEqual(result_actions.list_status(self.store.get_inbox_result(self.result_id)),
                         "Already in: orchard to-do")
        todo = (target.root / target.name / "docs" / "TODO.md").read_text("utf-8")
        self.assertEqual(todo.count(f"<!-- wireline-todo:{self.result_id} -->"), 1)
        self.assertIn("  Operator note 2026-11-09: hunt this first\n", todo)
        listed = wireline_list.read_text("utf-8")
        self.assertEqual(listed.count(f"inbox-result:{self.result_id}"), 1)
        done = listed.split("## Done", 1)[1]
        self.assertIn(f"inbox-result:{self.result_id}", done)
        self.assertIn("moved to docs/TODO.md", done)
        actions = {a["destination"]: a for a in self.actions()}
        self.assertEqual(set(actions), {"server:orchard", "todo:server:orchard"})
        self.assertEqual(
            (actions["server:orchard"]["receipt"], actions["server:orchard"]["withdrawn_at"]),
            (delivered.receipt, None),
        )
        self.assertEqual(
            self.store.get_inbox_result(self.result_id)["review_state"], "seen"
        )

    def test_refreshed_automatic_card_rewrites_its_note_and_stays_auto_filed(self):
        from datetime import datetime, timezone

        from intel import inbox_analysis

        target = self.project_target("orchard")
        draft = _draft(category="learning", domain="security",
                       subject="Automatic security review candidate",
                       route_mode="auto_candidate", destination="orchard")
        self.result_id = self.store.record_item_analysis(
            self.primary.id, "automatic candidate", [draft],
            brief_kind="brief", source_intent="curated_feed")["result_ids"][0]
        delivered = result_actions.send_project_candidate(
            self.store, self.result_id, target=target, actor="classifier")
        self.assertTrue(delivered.ok, delivered.message)
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        marker = f"  <!-- inbox-result:{self.result_id} -->\n"
        # A reviewer ticked and reviewed the note before the card was refreshed.
        todo.write_text(
            todo.read_text("utf-8").replace("- [ ] **", "- [x] **")
            .replace(marker, marker + "  Review 2026-10-20: keep — fits the hunt queue\n"),
            encoding="utf-8",
        )
        refreshed = _draft(category="learning", domain="security",
                           subject="Automatic security review candidate",
                           route_mode="auto_candidate", destination="orchard")
        refreshed.body = "Two more sources add the reproduction steps."
        with self.store._tx() as conn:
            self.assertTrue(self.store._refresh_inbox_result(
                conn, self.result_id, refreshed, primary_item_id=None, reason="refresh",
                now=datetime.now(timezone.utc).isoformat()))
        self.assertEqual(self.actions()[0]["superseded"], 1)

        delivered_count, failed = inbox_analysis._deliver_automatic_routes(
            self.store, [target], send=result_actions.send_project_candidate, log=lambda _m: None)

        self.assertEqual((delivered_count, failed), (1, 0))
        text = todo.read_text("utf-8")
        self.assertEqual(text.count(f"inbox-result:{self.result_id}"), 1)
        self.assertIn("Two more sources add the reproduction steps.", text)
        self.assertNotIn("Review this result before doing any project work.", text)
        self.assertIn("- [x] **", text)
        self.assertIn("Review 2026-10-20: keep — fits the hunt queue", text)
        self.assertNotIn("Requested: operator", text)
        action = self.actions()[0]
        self.assertEqual((action["id"], action["superseded"], action["delivery_state"]),
                         (delivered.action_id, 0, "succeeded"))
        self.assertEqual(self.store.get_inbox_result(self.result_id)["review_state"], "new")
        # Nothing left to refresh: a second delivery pass is a no-op.
        self.assertEqual(self.store.list_refreshed_automatic_routes(), [])

    def test_retargeted_automatic_card_does_not_refresh_the_previous_destination(self):
        from datetime import datetime, timezone

        from intel import inbox_analysis

        old_target = self.project_target("orchard")
        current_target = self.project_target("wireline")
        draft = _draft(category="learning", domain="security",
                       subject="Retargeted automatic candidate",
                       route_mode="auto_candidate", destination=old_target.name)
        self.result_id = self.store.record_item_analysis(
            self.primary.id, "automatic candidate", [draft],
            brief_kind="brief", source_intent="curated_feed")["result_ids"][0]
        old = result_actions.send_project_candidate(
            self.store, self.result_id, target=old_target, actor="classifier")
        self.assertTrue(old.ok, old.message)
        draft.suggested_destination = current_target.name
        with self.store._tx() as conn:
            self.assertTrue(self.store._refresh_inbox_result(
                conn, self.result_id, draft, primary_item_id=None, reason="retarget",
                now=datetime.now(timezone.utc).isoformat()))
        current = result_actions.send_project_candidate(
            self.store, self.result_id, target=current_target, actor="classifier")
        self.assertTrue(current.ok, current.message)
        notes = {target.key: (target.root / target.name / "docs" / "WIRELINE.md").read_bytes()
                 for target in (old_target, current_target)}
        for state in ("succeeded", "failed"):
            with self.subTest(stale_delivery_state=state):
                if state == "failed":
                    self.store.transition_inbox_action(
                        old.action_id, state="failed", actor="classifier", error="refresh failed")
                before = self.actions()
                self.assertEqual(self.store.list_refreshed_automatic_routes(), [])
                send = mock.Mock(wraps=result_actions.send_project_candidate)
                self.assertEqual(inbox_analysis._deliver_automatic_routes(
                    self.store, [old_target, current_target], send=send, log=lambda _m: None),
                    (0, 0))
                send.assert_not_called()
                self.assertEqual(self.actions(), before)
                for target in (old_target, current_target):
                    self.assertEqual(
                        (target.root / target.name / "docs" / "WIRELINE.md").read_bytes(),
                        notes[target.key])
        refused = result_actions.send_project_candidate(
            self.store, self.result_id, target=current_target,
            actor="classifier", refresh_automatic=True)
        self.assertFalse(refused.ok)
        self.assertEqual(refused.message, "No superseded automatic note to refresh")

    def test_automatic_refresh_uses_the_selected_actions_exact_host(self):
        from datetime import datetime, timezone

        from intel import inbox_analysis

        target = self.project_target("orchard")
        other_host = ProjectTarget(
            key="workstation:orchard", name="orchard", host="workstation", root=target.root)
        draft = _draft(category="learning", domain="security",
                       subject="Host-qualified automatic refresh",
                       route_mode="auto_candidate", destination=target.name)
        self.result_id = self.store.record_item_analysis(
            self.primary.id, "automatic candidate", [draft],
            brief_kind="brief", source_intent="curated_feed")["result_ids"][0]
        delivered = result_actions.send_project_candidate(
            self.store, self.result_id, target=target, actor="classifier")
        self.assertTrue(delivered.ok, delivered.message)
        with self.store._tx() as conn:
            self.assertTrue(self.store._refresh_inbox_result(
                conn, self.result_id, draft, primary_item_id=None, reason="refresh",
                now=datetime.now(timezone.utc).isoformat()))
        self.assertEqual(self.store.list_refreshed_automatic_routes(), [{
            "result_id": self.result_id, "suggested_destination": target.name,
            "action_id": delivered.action_id}])
        send = mock.Mock(wraps=result_actions.send_project_candidate)
        # A same-name target on another host must not receive the old host's refresh.
        self.assertEqual(inbox_analysis._deliver_automatic_routes(
            self.store, [other_host], send=send, log=lambda _m: None), (0, 0))
        send.assert_not_called()
        # A failed same-destination refresh remains retryable, using its original host.
        self.store.transition_inbox_action(
            delivered.action_id, state="failed", actor="classifier", error="refresh failed")
        self.assertEqual(self.store.list_refreshed_automatic_routes()[0]["action_id"],
                         delivered.action_id)
        # Exact action destination still resolves when the bare name is ambiguous.
        self.assertEqual(inbox_analysis._deliver_automatic_routes(
            self.store, [other_host, target], send=send, log=lambda _m: None), (1, 0))
        self.assertEqual(send.call_args.kwargs["target"], target)
        self.assertEqual(self.store.list_refreshed_automatic_routes(), [])

    def test_a_todo_entry_counts_as_delivered_and_is_never_withdrawn(self):
        target = self.project_target("orchard")
        draft = _draft(category="learning", domain="security", subject="To-do candidate",
                       route_mode="auto_candidate", destination="orchard")
        self.result_id = self.store.record_item_analysis(
            self.primary.id, "to-do candidate", [draft],
            brief_kind="brief", source_intent="curated_feed")["result_ids"][0]
        self.assertEqual([r["result_id"] for r in self.store.list_automatic_project_routes()],
                         [self.result_id])
        sent = result_actions.send_project_todo(self.store, self.result_id, target=target)
        self.assertTrue(sent.ok, sent.message)
        self.assertEqual(sent.receipt, f"server:orchard/docs/TODO.md#wireline-todo:{self.result_id}")
        todo = (target.root / "orchard" / "docs" / "TODO.md").read_text("utf-8")
        self.assertTrue(todo.startswith("## From Wireline\n\n- [ ] **Result learning** — "))
        self.assertFalse((target.root / "orchard" / "docs" / "WIRELINE.md").exists())
        # Reopened, the router still sees it delivered; nothing withdraws a to-do entry.
        self.assertTrue(self.store.set_inbox_review_state(self.result_id, "new"))
        self.assertEqual(self.store.list_automatic_project_routes(), [])
        result = self.store.get_inbox_result(self.result_id)
        self.assertTrue(result_actions.in_todo(result, "orchard"))
        self.assertEqual(result_actions.withdrawable_deliveries(result), [])
        self.assertEqual(result_actions.withdraw_result_deliveries(
            self.store, self.result_id, targets=[target]), [])

    def test_dismiss_withdraws_the_entry_with_its_reviews_and_nothing_refiles_it(self):
        from datetime import datetime, timezone

        from intel import inbox_analysis

        target, delivered = self.automatic_candidate()
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        marker = f"  <!-- inbox-result:{self.result_id} -->\n"
        filed = todo.read_text("utf-8")
        self.assertTrue(filed.startswith(CREATED_LIST + "\n### High\n\n- [ ] **"))
        tail = "\n- [ ] Operator follow-up\n\n## Operator-owned\n\nKeep  these bytes.\n"
        remaining = CREATED_LIST + "\n### High\n" + tail
        todo.write_text(
            filed.replace(marker, marker + "  Review 2026-10-31: keep — fits the hunt queue\n")
            + tail,
            encoding="utf-8",
        )
        self.assertTrue(self.store.set_inbox_review_state(self.result_id, "dismissed"))

        outcomes = result_actions.withdraw_result_deliveries(
            self.store, self.result_id, targets=[target]
        )

        self.assertEqual(
            [(o.ok, o.action_id, o.message) for o in outcomes],
            [(True, delivered.action_id, "Withdrew the entry from server:orchard")],
        )
        self.assertEqual(todo.read_text("utf-8"), remaining)
        action = self.actions()[0]
        self.assertIsNotNone(action["withdrawn_at"])
        self.assertEqual(
            (action["delivery_state"], action["receipt"], action["withdraw_error"]),
            ("succeeded", delivered.receipt, ""),
        )
        self.assertEqual(
            result_actions.withdraw_result_deliveries(self.store, self.result_id, targets=[target]),
            [],
        )

        # Restore, a later card refresh and every automatic path leave it withdrawn.
        self.assertTrue(self.store.set_inbox_review_state(self.result_id, "new"))
        self.assertFalse(self.store.get_inbox_result(self.result_id)["auto_filed"])
        refreshed = _draft(category="learning", domain="security",
                           subject="Automatic security review candidate",
                           route_mode="auto_candidate", destination="orchard")
        refreshed.body = "Two more sources add the reproduction steps."
        with self.store._tx() as conn:
            self.assertTrue(self.store._refresh_inbox_result(
                conn, self.result_id, refreshed, primary_item_id=None, reason="refresh",
                now=datetime.now(timezone.utc).isoformat()))
        self.assertEqual(self.actions()[0]["superseded"], 0)
        self.assertEqual(self.store.list_automatic_project_routes(), [])
        self.assertEqual(self.store.list_refreshed_automatic_routes(), [])
        self.assertEqual(
            inbox_analysis._deliver_automatic_routes(
                self.store, [target], send=result_actions.send_project_candidate,
                log=lambda _m: None),
            (0, 0),
        )
        for kwargs in ({}, {"refresh_automatic": True}):
            refused = result_actions.send_project_candidate(
                self.store, self.result_id, target=target, **kwargs
            )
            self.assertFalse(refused.ok)
            self.assertEqual(refused.message, "Withdrawn entry is not re-filed automatically")
        self.assertEqual(todo.read_text("utf-8"), remaining)

    def test_sending_to_another_project_withdraws_the_original_entry(self):
        orchard, automatic = self.automatic_candidate()
        wireline = self.project_target("wireline")
        orchard_list = orchard.root / "orchard" / "docs" / "WIRELINE.md"
        wireline_docs = wireline.root / "wireline" / "docs"

        sent = result_actions.send_project_todo(
            self.store, self.result_id, target=wireline, targets=(orchard, wireline),
        )

        self.assertEqual((sent.ok, sent.message), (True, "Added to wireline's to-do"))
        self.assertEqual(orchard_list.read_text("utf-8"), CREATED_LIST)
        self.assertEqual(
            (wireline_docs / "TODO.md").read_text("utf-8")
            .count(f"<!-- wireline-todo:{self.result_id} -->"),
            1,
        )
        self.assertFalse((wireline_docs / "WIRELINE.md").exists())
        by_destination = {a["destination"]: a for a in self.actions()}
        self.assertEqual(by_destination["server:orchard"]["id"], automatic.action_id)
        self.assertIsNotNone(by_destination["server:orchard"]["withdrawn_at"])
        self.assertIsNone(by_destination["todo:server:wireline"]["withdrawn_at"])
        result = self.store.get_inbox_result(self.result_id)
        self.assertFalse(result["auto_filed"])

    def test_ticked_missing_and_unreachable_entries_report_their_own_outcome(self):
        from datetime import datetime, timezone

        orchard, _delivered = self.automatic_candidate()
        wireline = self.project_target("wireline")
        tremor = self.project_target("tremor")
        # The classifier retargeted the card twice; each destination still holds its entry.
        for target in (wireline, tremor):
            draft = _draft(category="learning", domain="security",
                           subject="Automatic security review candidate",
                           route_mode="auto_candidate", destination=target.name)
            with self.store._tx() as conn:
                self.assertTrue(self.store._refresh_inbox_result(
                    conn, self.result_id, draft, primary_item_id=None, reason="retarget",
                    now=datetime.now(timezone.utc).isoformat()))
            sent = result_actions.send_project_candidate(
                self.store, self.result_id, target=target
            )
            self.assertTrue(sent.ok, sent.message)
        orchard_todo = orchard.root / "orchard" / "docs" / "WIRELINE.md"
        orchard_todo.write_text(
            orchard_todo.read_text("utf-8").replace("- [ ] **", "- [x] **"), encoding="utf-8"
        )
        ticked = orchard_todo.read_bytes()
        (wireline.root / "wireline" / "docs" / "WIRELINE.md").write_text(
            "# TODO\n\n## Inbox\n", encoding="utf-8"
        )

        outcomes = {
            o.action_id: o
            for o in result_actions.withdraw_result_deliveries(
                self.store, self.result_id, targets=[orchard, wireline]
            )
        }

        actions = {a["destination"]: a for a in self.actions()}
        kept = outcomes[actions["server:orchard"]["id"]]
        self.assertEqual((kept.ok, kept.message), (True, "Kept the ticked entry in server:orchard"))
        self.assertEqual(orchard_todo.read_bytes(), ticked)
        self.assertIsNone(actions["server:orchard"]["withdrawn_at"])
        gone = outcomes[actions["server:wireline"]["id"]]
        self.assertEqual((gone.ok, gone.message), (True, "The entry in server:wireline was already gone"))
        self.assertIsNotNone(actions["server:wireline"]["withdrawn_at"])
        failed = outcomes[actions["server:tremor"]["id"]]
        self.assertFalse(failed.ok)
        self.assertIn("unavailable", failed.message)
        self.assertIsNone(actions["server:tremor"]["withdrawn_at"])
        self.assertIn("Withdrawal failed: ProjectDeliveryError", actions["server:tremor"]["withdraw_error"])
        self.assertIn(f"inbox-result:{self.result_id}",
                      (tremor.root / "tremor" / "docs" / "WIRELINE.md").read_text("utf-8"))

        retry = result_actions.withdraw_result_deliveries(
            self.store, self.result_id, targets=[orchard, tremor]
        )
        self.assertEqual(sorted(o.message for o in retry), [
            "Kept the ticked entry in server:orchard",
            "Withdrew the entry from server:tremor",
        ])
        tremor_action = {a["destination"]: a for a in self.actions()}["server:tremor"]
        self.assertIsNotNone(tremor_action["withdrawn_at"])
        self.assertEqual(tremor_action["withdraw_error"], "")

    def test_candidate_entry_title_stays_on_its_first_line(self):
        entry = result_actions._candidate_entry({
            "title": "X**\n\n## Done\n\n- [ ] **Fake",
            "body": "Body", "evidence": [], "importance": "medium",
        }, "")
        self.assertEqual(entry.splitlines()[0], "- [ ] **X** ## Done - [ ] **Fake** — Body")

    def test_reserved_action_markers_in_stored_text_are_escaped(self):
        fake_result = {
            "title": "Copied <!-- inbox-result:victim --> title",
            "body": "Body with <!-- library-subject:deadbeef --> and <!-- wireline-todo:victim --> marker",
            "evidence": [
                {"source_url": "https://example.test/<!-- inbox-result:victim -->"}
            ],
            "decision_question": "Should we keep <!-- inbox-result:victim -->?",
            "importance": "medium",
            "domain": "ai",
            "missing_details": [],
        }

        candidate = result_actions._candidate_entry(fake_result, "feed: rss")
        item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="marker-copy",
            title=fake_result["title"],
            summary=fake_result["body"],
            url="https://example.test/marker-copy",
        )
        self.store.upsert_item(item)
        target = self.project_target("wireline")
        sent = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=item.id, target=target,
        )
        self.assertTrue(sent.ok, sent.message)
        library = (target.root / target.name / "docs" / "TODO.md").read_text("utf-8")

        for rendered in (candidate, library):
            self.assertNotIn("<!-- inbox-result:victim -->", rendered)
            self.assertNotIn("<!-- library-subject:deadbeef -->", rendered)
            self.assertNotIn("<!-- wireline-todo:victim -->", rendered)
            self.assertIn("&lt;!--", rendered)

    def test_retry_after_crash_window_sees_marker_and_only_settles_receipt(self):
        target = self.project_target("wireline")
        self.routable_result("wireline")
        project = target.root / target.name
        todo = project / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        marker = f"<!-- inbox-result:{self.result_id} -->"
        todo.write_text(
            f"# TODO\n\n## Inbox\n\n- [ ] Existing candidate\n  {marker}\n",
            encoding="utf-8",
        )
        pending = self.store.request_inbox_action(
            self.result_id, "send_candidate", destination=target.key,
            actor="classifier",
        )

        outcome = result_actions.send_project_candidate(
            self.store,
            self.result_id,
            target=target,
        )

        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.action_id, pending.id)
        self.assertEqual(todo.read_text(encoding="utf-8").count(marker), 1)
        self.assertEqual(self.actions()[0]["delivery_state"], "succeeded")

    def test_failed_file_write_is_receipted_as_error_and_can_retry(self):
        target = self.project_target("wireline")
        self.routable_result("wireline")
        project = target.root / target.name
        (project / "docs").write_text("not a directory", encoding="utf-8")

        failed = result_actions.send_project_candidate(
            self.store,
            self.result_id,
            target=target,
        )
        self.assertFalse(failed.ok)
        action = self.actions()[0]
        self.assertEqual(action["delivery_state"], "failed")
        self.assertIn("Error", action["error"])
        (project / "docs").unlink()
        (project / "docs").mkdir()

        retried = result_actions.send_project_candidate(
            self.store,
            self.result_id,
            target=target,
        )
        self.assertTrue(retried.ok)
        self.assertEqual(retried.action_id, failed.action_id)
        self.assertEqual(self.actions()[0]["delivery_state"], "succeeded")

    def test_project_destination_rejects_traversal_and_symlink(self):
        projects = self.root / "projects"
        real = self.root / "outside"
        real.mkdir(parents=True)
        projects.mkdir()
        (projects / "linked").symlink_to(real, target_is_directory=True)

        for destination in ("..", ".", "../outside", str(real), "linked"):
            target = ProjectTarget(
                key=f"server:{destination}",
                name=destination,
                host="server",
                root=projects,
            )
            outcome = result_actions.send_project_todo(
                self.store,
                self.result_id,
                target=target,
            )
            self.assertFalse(outcome.ok, destination)
        self.assertFalse((real / "docs").exists())

    def test_keep_marks_only_primary_source_and_is_idempotent(self):
        first = result_actions.keep_result(self.store, self.result_id)
        second = result_actions.keep_result(self.store, self.result_id)

        self.assertTrue(first.ok)
        self.assertEqual(second.action_id, first.action_id)
        kept = {row["item"].id for row in self.store.list_reference()}
        self.assertEqual(kept, {self.primary.id})
        self.assertEqual(self.actions()[0]["receipt"], f"item:{self.primary.id}")

    def test_keep_note_is_written_when_entered_and_preserved_when_omitted(self):
        self.store.mark_reference(self.primary.id, note="operator reason")
        plain = result_actions.keep_result(self.store, self.result_id)
        self.assertTrue(plain.ok)
        notes = {r["item"].id: r["reference_note"] for r in self.store.list_reference()}
        self.assertEqual(notes, {self.primary.id: "operator reason"})

        noted = result_actions.keep_result(
            self.store, self.result_id, note="reusable reentrancy pattern"
        )
        self.assertTrue(noted.ok)
        self.assertEqual(noted.action_id, plain.action_id)
        self.assertIn("saved the reference note", noted.message)
        notes = {r["item"].id: r["reference_note"] for r in self.store.list_reference()}
        self.assertEqual(notes, {self.primary.id: "reusable reentrancy pattern"})

    def refresh_card(self) -> IntelItem:
        """A distinct new source reopens the settled card with a new decision."""
        fresh = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="fresh",
            title="Fresh source",
            url="https://example.test/fresh",
        )
        self.store.upsert_item(fresh)
        draft = _draft()
        draft.title = "Refreshed result"
        draft.body = "The new release changes the decision."
        self.store.record_item_analysis(
            fresh.id, "fresh brief", [draft], brief_kind="brief", source_intent="curated_feed"
        )
        result = self.store.get_inbox_result(self.result_id)
        self.assertEqual(result["review_state"], "new")
        self.assertEqual(result["evidence"][0]["item_id"], fresh.id)
        return fresh

    def test_keep_after_a_refresh_keeps_the_new_primary_source_once(self):
        first = result_actions.keep_result(self.store, self.result_id)
        fresh = self.refresh_card()
        second = result_actions.keep_result(self.store, self.result_id)
        retry = result_actions.keep_result(self.store, self.result_id)

        self.assertTrue(second.ok, second.message)
        self.assertTrue(retry.ok, retry.message)
        self.assertEqual({second.action_id, retry.action_id}, {first.action_id})
        self.assertEqual(
            (first.receipt, second.receipt, retry.receipt),
            (f"item:{self.primary.id}", f"item:{fresh.id}", f"item:{fresh.id}"),
        )
        kept = {row["item"].id for row in self.store.list_reference()}
        self.assertEqual(kept, {self.primary.id, fresh.id})
        # The earlier receipt stays in the action history; the plain retry adds nothing.
        receipts = [
            row["receipt"]
            for row in self.store._conn.execute(
                "SELECT receipt FROM inbox_result_action_events "
                "WHERE action_id = ? AND receipt != '' ORDER BY id",
                (first.action_id,),
            )
        ]
        self.assertEqual(
            receipts,
            [f"item:{self.primary.id}", f"item:{self.primary.id}", f"item:{fresh.id}"],
        )

    def test_a_failed_refreshed_send_still_delivers_the_new_decision_on_retry(self):
        from datetime import datetime, timezone

        target = self.project_target("wireline")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        self.routable_result("wireline", subject="Refreshable candidate")
        first = result_actions.send_project_candidate(self.store, self.result_id, target=target)
        self.assertTrue(first.ok, first.message)
        refreshed = _draft(category="method", route_mode="auto_candidate",
                           destination="wireline", subject="Refreshable candidate")
        refreshed.title = "Refreshed result"
        refreshed.body = "The new release changes the decision."
        with self.store._tx() as conn:
            self.assertTrue(self.store._refresh_inbox_result(
                conn, self.result_id, refreshed, primary_item_id=None, reason="refresh",
                now=datetime.now(timezone.utc).isoformat()))
        with mock.patch.object(
            result_actions, "append_project_todo", side_effect=ProjectDeliveryError("offline")
        ):
            failed = result_actions.send_project_candidate(
                self.store, self.result_id, target=target, refresh_automatic=True
            )
        self.assertFalse(failed.ok)
        # The superseded flag survives the failed attempt, so the next pass retries it.
        self.assertEqual(
            [r["result_id"] for r in self.store.list_refreshed_automatic_routes()],
            [self.result_id],
        )
        retried = result_actions.send_project_candidate(
            self.store, self.result_id, target=target, refresh_automatic=True
        )

        self.assertTrue(retried.ok, retried.message)
        self.assertEqual(retried.action_id, first.action_id)
        text = todo.read_text("utf-8")
        self.assertEqual(text.count(f"inbox-result:{self.result_id}"), 1)
        self.assertIn("Refreshed result", text)
        self.assertIn("The new release changes the decision.", text)
        self.assertNotIn("Review this result before doing any project work.", text)
        self.assertEqual(self.store.list_refreshed_automatic_routes(), [])

    def test_automatic_route_requires_mode_matching_target_and_active_project(self):
        orchard_target = self.project_target("orchard")
        mismatched_target = self.project_target("inspector")
        postcard_target = self.project_target("postcard")
        automatic_id = self.store.record_item_analysis(
            self.primary.id,
            "updated brief",
            [
                _draft(
                    category="learning",
                    route_mode="auto_candidate",
                    destination="orchard",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]

        wrong_project = result_actions.send_project_candidate(
            self.store,
            automatic_id,
            target=mismatched_target,
        )
        retired_project = result_actions.send_project_candidate(
            self.store,
            automatic_id,
            target=postcard_target,
        )
        accepted = result_actions.send_project_candidate(
            self.store,
            automatic_id,
            target=orchard_target,
        )

        self.assertFalse(wrong_project.ok)
        self.assertFalse(retired_project.ok)
        self.assertTrue(accepted.ok)
        result = self.store.get_inbox_result(automatic_id)
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(result["actions"][0]["action_kind"], "send_candidate")
        self.assertEqual(result["actions"][0]["destination"], "server:orchard")

        historical_item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="historical-postcard-auto",
            title="Historical Postcard automatic route",
            url="https://example.test/historical-postcard-auto",
        )
        self.store.upsert_item(historical_item)
        historical_id = self.store.record_item_analysis(
            historical_item.id,
            "historical brief",
            [
                _draft(
                    category="learning",
                    route_mode="auto_candidate",
                    destination="postcard",
                    subject="historical-postcard-learning",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        before = self.store.get_inbox_result(historical_id)
        refused = result_actions.send_project_candidate(
            self.store,
            historical_id,
            target=postcard_target,
        )
        after = self.store.get_inbox_result(historical_id)
        self.assertFalse(refused.ok)
        self.assertEqual(after["actions"], [])
        self.assertEqual(after["review_state"], before["review_state"])
        self.assertEqual(after["suggested_destination"], "postcard")

        dismissed_item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="dismissed-auto",
            title="Dismissed automatic route",
            url="https://example.test/dismissed-auto",
        )
        self.store.upsert_item(dismissed_item)
        dismissed_id = self.store.record_item_analysis(
            dismissed_item.id,
            "brief",
            [
                _draft(
                    category="learning",
                    route_mode="auto_candidate",
                    destination="orchard",
                    subject="dismissed-learning",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        self.store.set_inbox_review_state(
            dismissed_id, "dismissed", reason="not useful"
        )
        outcome = result_actions.send_project_candidate(
            self.store,
            dismissed_id,
            target=orchard_target,
        )
        self.assertFalse(outcome.ok)
        self.assertEqual(self.store.get_inbox_result(dismissed_id)["actions"], [])

    def test_any_active_project_accepts_an_automatic_note_for_any_category(self):
        target = self.project_target("market-desk")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        todo.write_text("# TODO\n", encoding="utf-8")
        result_id = self.store.record_item_analysis(
            self.primary.id,
            "analytics brief",
            [
                _draft(
                    category="tool",
                    domain="finance",
                    route_mode="auto_candidate",
                    destination="market-desk",
                    subject="Produce price dataset tool",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]

        outcome = result_actions.send_project_candidate(
            self.store, result_id, target=target
        )

        self.assertTrue(outcome.ok, outcome.message)
        text = todo.read_text("utf-8")
        self.assertIn(f"<!-- inbox-result:{result_id} -->", text)
        self.assertNotIn("Requested: operator", text)
        self.assertNotIn("  Note:", text)
        self.assertEqual(self.store.get_inbox_result(result_id)["review_state"], "new")

    def test_dormant_project_refuses_automatic_write(self):
        studio = self.project_target("studio")
        todo = studio.root / studio.name / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        original = "# TODO\n"
        todo.write_text(original, encoding="utf-8")
        result_id = self.store.record_item_analysis(
            self.primary.id,
            "content brief",
            [
                _draft(
                    category="tool",
                    domain="finance",
                    route_mode="auto_candidate",
                    destination="studio",
                    subject="AI voice production tool",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]

        refused = result_actions.send_project_candidate(
            self.store,
            result_id,
            target=studio,
        )

        self.assertFalse(refused.ok)
        self.assertEqual(todo.read_text(encoding="utf-8"), original)
        self.assertEqual(self.store.get_inbox_result(result_id)["actions"], [])

    @mock.patch.object(project_delivery, "LOCAL_HOST", "workstation")
    def test_cross_domain_automatic_send_files_once_and_skips_archived_results(self):
        target = self.project_target("homelab")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        todo.write_text("# TODO\n", encoding="utf-8")
        item = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="ops-bookmark",
            title="Saved ops tip",
            url="https://example.test/ops-bookmark",
        )
        self.store.upsert_item(item)
        [routed_id, archived_id] = self.store.record_item_analysis(
            item.id,
            "save brief",
            [
                _draft(
                    category="method",
                    domain="infrastructure",
                    route_mode="auto_candidate",
                    destination="homelab",
                    subject="Backup restore drill",
                ),
                _draft(
                    category="tool",
                    domain="infrastructure",
                    route_mode="auto_candidate",
                    destination="homelab",
                    subject="Archived ops tool",
                ),
            ],
            brief_kind="save",
            source_intent="saved_by_operator",
        )["result_ids"]
        self.store._conn.execute(
            "UPDATE inbox_results SET archived_at = ? WHERE id = ?",
            ("2026-09-06T00:00:00+00:00", archived_id),
        )
        self.store._conn.commit()

        archived = result_actions.send_project_candidate(
            self.store, archived_id, target=target
        )
        routed = result_actions.send_project_candidate(
            self.store, routed_id, target=target
        )

        self.assertFalse(archived.ok)
        self.assertTrue(routed.ok, routed.message)
        text = todo.read_text("utf-8")
        self.assertEqual(text.count(f"<!-- inbox-result:{routed_id} -->"), 1)
        self.assertIn("  Source: bookmarked on X\n", text)
        self.assertNotIn(archived_id, text)
        self.assertNotIn("Requested: operator", text)
        self.assertEqual(self.store.get_inbox_result(archived_id)["actions"], [])
        self.assertEqual(len(self.store.get_inbox_result(routed_id)["actions"]), 1)
        self.assertEqual(
            self.store.get_inbox_result(routed_id)["review_state"], "new"
        )

    def test_delivered_note_names_save_or_feed_source(self):
        target = self.project_target("wireline")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        todo.write_text("# TODO\n", encoding="utf-8")
        cases = (
            ("x-bookmark", "x_bookmark", {}, "bookmarked on X"),
            ("youtube", "youtube_save", {}, "saved to a YouTube playlist"),
            (
                "x-list:1000000000000000001",
                "x_list",
                {"list_id": "1000000000000000001", "list_label": "research"},
                "feed: x_list (research)",
            ),
            ("x-list:1000000000000000002", "x_list", {}, "feed: x_list (1000000000000000002)"),
            ("rss", "rss", {}, "feed: rss"),
        )
        for source, kind, provenance, expected in cases:
            with self.subTest(kind=kind, expected=expected):
                item = IntelItem(
                    source=source,
                    source_kind=kind,
                    native_id=f"provenance-{expected}",
                    title=f"{kind} source",
                    url=f"https://example.test/{kind}",
                    provenance=dict(provenance),
                )
                self.store.upsert_item(item)
                saved = kind in {"x_bookmark", "youtube_save"}
                result_id = self.store.record_item_analysis(
                    item.id,
                    "brief",
                    [
                        _draft(
                            category="method",
                            route_mode="auto_candidate",
                            destination="wireline",
                            subject=f"Provenance case {expected}",
                        )
                    ],
                    brief_kind="save" if saved else "brief",
                    source_intent="saved_by_operator" if saved else "curated_feed",
                )["result_ids"][0]

                outcome = result_actions.send_project_candidate(
                    self.store, result_id, target=target
                )

                self.assertTrue(outcome.ok, outcome.message)
                entry = todo.read_text("utf-8").split(
                    f"<!-- inbox-result:{result_id} -->"
                )[0].rsplit("- [ ] ", 1)[1]
                self.assertIn(f"\n  Source: {expected}\n", entry)

    def test_save_outranks_feed_primary_in_provenance(self):
        bookmark = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="supporting-bookmark",
            title="Saved post",
            url="https://example.test/bookmark",
        )
        self.store.upsert_item(bookmark)
        result = {
            "evidence": [
                {"source_kind": "rss", "item_id": self.primary.id},
                {"source_kind": "x_bookmark", "item_id": bookmark.id},
            ]
        }
        self.assertEqual(
            result_actions._provenance(self.store, result), "bookmarked on X"
        )

    def test_archived_and_reference_results_reject_every_action_before_side_effects(self):
        target = self.project_target("wireline")
        todo = target.root / target.name / "docs" / "WIRELINE.md"
        todo.parent.mkdir(parents=True)
        todo.write_text("# TODO\n", encoding="utf-8")

        off_topic_item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="off-topic-actions",
            title="Generic coding tool",
            url="https://example.test/off-topic-actions",
        )
        self.store.upsert_item(off_topic_item)
        off_topic_id = self.store.record_item_analysis(
            off_topic_item.id,
            "brief",
            [_draft(domain="ai", subject="Generic coding tool")],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        self.store._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (off_topic_id,),
        )
        self.store._conn.execute(
            "UPDATE inbox_results SET archived_at = ? WHERE id = ?",
            ("2026-09-06T00:00:00+00:00", self.result_id),
        )
        self.store._conn.commit()

        for refused_id in (off_topic_id, self.result_id):
            with self.subTest(refused_id=refused_id):
                outcomes = [
                    result_actions.send_project_todo(
                        self.store, refused_id, target=target
                    ),
                    result_actions.keep_result(self.store, refused_id),
                    result_actions.acknowledge_result(self.store, refused_id),
                ]
                self.assertTrue(all(not outcome.ok for outcome in outcomes))
                self.assertTrue(
                    all(outcome.message == "Result is not in the Active Inbox" for outcome in outcomes)
                )
                self.assertEqual(
                    self.store.get_inbox_result(refused_id)["actions"], []
                )

        self.assertEqual(todo.read_text(encoding="utf-8"), "# TODO\n")
        self.assertFalse((todo.parent / "TODO.md").exists())
        self.assertEqual(self.store.list_reference(), [])

    def test_succeeded_library_keep_reapplies_reference_without_mutating_ledger(
        self,
    ):
        first = result_actions.keep_library_item(
            self.store,
            item_id=self.primary.id,
            note="initial reason",
        )
        self.assertTrue(first.ok)
        self.assertTrue(self.store.unmark_reference(self.primary.id))

        repeated = result_actions.keep_library_item(
            self.store,
            item_id=self.primary.id,
            note="updated operator reason",
        )

        self.assertTrue(repeated.ok)
        self.assertEqual(repeated.action_id, first.action_id)
        [reference] = self.store.list_reference()
        self.assertEqual(reference["item"].id, self.primary.id)
        self.assertEqual(reference["reference_note"], "updated operator reason")
        actions = self.store.list_library_actions_for_subjects(
            [("item", self.primary.id)]
        )[("item", self.primary.id)]
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["delivery_state"], "succeeded")
        self.assertEqual(actions[0]["receipt"], f"reference:{self.primary.id}")
        self.assertEqual(
            self.library_event_kinds(first.action_id), ["requested", "transitioned"]
        )

    def test_succeeded_library_keep_reports_missing_item_without_rewriting_receipt(
        self,
    ):
        first = result_actions.keep_library_item(
            self.store,
            item_id=self.primary.id,
        )
        self.assertTrue(first.ok)

        with mock.patch.object(self.store, "mark_reference", return_value=False):
            refused = result_actions.keep_library_item(
                self.store,
                item_id=self.primary.id,
            )

        self.assertFalse(refused.ok)
        self.assertEqual(refused.action_id, first.action_id)
        self.assertIn("Unknown Library item", refused.message)
        [action] = self.store.list_library_actions_for_subjects(
            [("item", self.primary.id)]
        )[("item", self.primary.id)]
        self.assertEqual(action["delivery_state"], "succeeded")
        self.assertEqual(action["receipt"], first.receipt)
        self.assertEqual(
            self.library_event_kinds(first.action_id), ["requested", "transitioned"]
        )

    def library_event_kinds(self, action_id: int) -> list[str]:
        return [
            row["event_kind"]
            for row in self.store._conn.execute(
                "SELECT event_kind FROM library_action_events WHERE action_id = ? ORDER BY id",
                (action_id,),
            )
        ]

    def library_todo(self, target: ProjectTarget) -> str:
        return (target.root / target.name / "docs" / "TODO.md").read_text("utf-8")

    @mock.patch.object(project_delivery, "LOCAL_HOST", "workstation")
    def test_library_send_notes_append_to_one_todo_entry_and_preserve_reference(self):
        target = self.project_target("homelab")
        self.store.mark_reference(self.primary.id, note="Keep this reference note")
        before = self.store.get_inbox_result(self.result_id)
        sent = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=self.primary.id,
            target=target, note="Capture this idea", today="2026-11-09",
        )
        self.assertTrue(sent.ok, sent.message)
        text = self.library_todo(target)
        self.assertIn("**Primary source**", text)
        self.assertIn("(https://example.test/primary)", text)
        for note, expected in (
            ("Updated request", "Added to homelab's to-do"),
            ("Updated request", "Already in homelab's to-do"),
            ("", "Already in homelab's to-do"),
        ):
            retried = result_actions.send_library_project_todo(
                self.store, subject_kind="item", subject_id=self.primary.id,
                target=target, note=note, today="2026-11-10",
            )
            self.assertEqual((retried.ok, retried.message), (True, expected))
            self.assertEqual(retried.action_id, sent.action_id)
            self.assertEqual(retried.receipt, sent.receipt)
        text = self.library_todo(target)
        self.assertEqual(text.count("wireline-todo:library:"), 1)
        self.assertTrue(text.endswith(
            " -->\n  Operator note 2026-11-09: Capture this idea\n"
            "  Operator note 2026-11-10: Updated request\n"
        ))
        [action] = self.store.list_library_actions_for_subjects(
            [("item", self.primary.id)]
        )[("item", self.primary.id)]
        self.assertEqual(action["delivery_state"], "succeeded")
        self.assertEqual(self.store.get_inbox_result(self.result_id), before)
        self.assertEqual(self.store.list_reference()[0]["reference_note"], "Keep this reference note")

    def test_library_send_note_is_bounded_and_cannot_inject_marker_lines(self):
        target = self.project_target("wireline")
        note = (
            "First line\n- [ ] **Injected** <!-- wireline-todo:library:fake -->\n"
            "<!-- library-subject:fake -->\n" + "n" * 600
        )
        outcome = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=self.primary.id,
            target=target, note=note, today="2026-11-09",
        )
        self.assertTrue(outcome.ok, outcome.message)
        text = self.library_todo(target)
        prefix = "  Operator note 2026-11-09: "
        [stored_note] = [
            line.removeprefix(prefix) for line in text.splitlines() if line.startswith(prefix)
        ]
        self.assertEqual(len(stored_note), 500)
        self.assertTrue(stored_note.startswith("First line - [ ] **Injected** "))
        self.assertEqual([line for line in text.splitlines() if line.startswith("- [")],
                         [text.splitlines()[2]])
        self.assertNotIn("<!-- library-subject:fake -->", text)

    def test_library_send_retry_after_an_unsettled_receipt_does_not_duplicate_the_entry(self):
        target = self.project_target("wireline")
        with mock.patch.object(self.store, "transition_library_action", return_value=False):
            interrupted = result_actions.send_library_project_todo(
                self.store, subject_kind="item", subject_id=self.primary.id,
                target=target, note="Initial request", today="2026-11-09",
            )
        self.assertFalse(interrupted.ok)
        self.assertEqual(interrupted.message, "To-do entry was written but receipt did not settle")
        recovered = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=self.primary.id,
            target=target, note="Initial request", today="2026-11-09",
        )
        self.assertEqual((recovered.ok, recovered.message), (True, "Already in wireline's to-do"))
        self.assertEqual(recovered.action_id, interrupted.action_id)
        text = self.library_todo(target)
        self.assertEqual(text.count("wireline-todo:library:"), 1)
        self.assertEqual(text.count("  Operator note 2026-11-09: Initial request"), 1)
        [action] = self.store.list_library_actions_for_subjects(
            [("item", self.primary.id)]
        )[("item", self.primary.id)]
        self.assertEqual((action["delivery_state"], action["receipt"]),
                         ("succeeded", recovered.receipt))

    def test_library_send_failed_write_is_recorded_as_failed_and_can_retry(self):
        target = self.project_target("wireline")
        docs = target.root / target.name / "docs"
        docs.write_text("not a directory", encoding="utf-8")
        failed = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=self.primary.id, target=target,
        )
        self.assertFalse(failed.ok)
        self.assertTrue(failed.message.startswith("Could not write server:wireline/docs/TODO.md: "))
        [action] = self.store.list_library_actions_for_subjects(
            [("item", self.primary.id)]
        )[("item", self.primary.id)]
        self.assertEqual(action["delivery_state"], "failed")
        self.assertIn("Error", action["error"])
        docs.unlink()
        retried = result_actions.send_library_project_todo(
            self.store, subject_kind="item", subject_id=self.primary.id, target=target,
        )
        self.assertTrue(retried.ok, retried.message)
        self.assertEqual(retried.action_id, failed.action_id)
        self.assertEqual(self.library_todo(target).count("wireline-todo:library:"), 1)

    def test_library_action_refuses_a_missing_item(self):
        target = self.project_target("wireline")

        outcome = result_actions.send_library_project_todo(
            self.store,
            subject_kind="item",
            subject_id="missing-item",
            target=target,
        )

        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.action_id, 0)
        self.assertIn("Unknown Library item", outcome.message)
        self.assertFalse((target.root / target.name / "docs").exists())
        actions = self.store.list_library_actions_for_subjects([("item", "missing-item")])
        self.assertEqual(actions[("item", "missing-item")], [])

    def focus_card(self, identity: str, area: str, project: str = "wireline") -> str:
        """An automatic batch-triage card whose live Focus proposal sits in ``area``."""
        proposal_id, added = self.store.upsert_focus_proposal({
            "identity_key": identity, "kind": "Method", "title": f"Card {identity}",
            "what_it_is": "A method.", "proposal": "Try it.",
            "decision_question": f"Should {project} try the {identity} method?",
            "project": project, "evidence": "Claimed.", "evidence_status": "claimed",
            "source_item_ids": [self.primary.id],
        }, run_id=1, area=area, mode="live")
        return self.store.admit_focus_proposal(
            proposal_id, new_source_ids=added, route_mode="auto_candidate")

    @staticmethod
    def typed_registry():
        from intel.focus import FocusArea, FocusRegistry

        return FocusRegistry((
            FocusArea("seo", "SEO", "", ("Which pages rank?",), label="SEO"),
            FocusArea("saas-discovery", "SaaS discovery", "", ("What to build?",)),
        ))

    def test_routed_entries_lead_with_the_card_type_of_its_labelled_focus_area(self):
        target = self.project_target("wireline")
        typed = self.focus_card("typed", "seo")
        untyped = self.focus_card("untyped", "saas-discovery")
        docs = target.root / "wireline" / "docs"
        with mock.patch.object(result_actions, "load_focus_registry",
                               return_value=self.typed_registry()):
            for result_id in (typed, untyped):
                outcome = result_actions.send_project_candidate(self.store, result_id, target=target)
                self.assertTrue(outcome.ok, outcome.message)
            filed = (docs / "WIRELINE.md").read_text("utf-8")
            sent = result_actions.send_project_todo(self.store, typed, target=target)
        self.assertIn("- [ ] **SEO · Card typed** — ", filed)
        self.assertIn("- [ ] **Card untyped** — ", filed)
        self.assertTrue(sent.ok, sent.message)
        self.assertIn("- [ ] **SEO · Card typed** — ", (docs / "TODO.md").read_text("utf-8"))

    def test_reroute_moves_only_an_unreviewed_automatic_candidate(self):
        result_id = self.focus_card("moved", "saas-discovery", project="foundry")
        self.assertTrue(self.store.reroute_result(
            result_id, destination="garden", focus_area="seo"))
        card = self.store.get_inbox_result(result_id)
        self.assertEqual(card["suggested_destination"], "garden")
        self.assertEqual(self.store.result_focus_areas(result_id), ["seo"])

        self.assertTrue(self.store.set_inbox_review_state(result_id, "seen"))
        self.assertFalse(self.store.reroute_result(
            result_id, destination="foundry", focus_area="saas-discovery"))
        self.assertEqual(self.store.get_inbox_result(result_id)["suggested_destination"], "garden")
        self.assertEqual(self.store.result_focus_areas(result_id), ["seo"])

    def test_reroute_apply_auto_files_the_card_without_marking_it_read(self):
        from scripts.reroute_cards import _apply

        target = self.project_target("wireline")
        result_id = self.focus_card("rerouted-auto-filing", "saas-discovery", project="foundry")

        def strict_unfiled() -> set[str]:
            return {
                card["id"] for card in self.store.list_inbox_results(
                    auto_filed=False, show_me_in_queue=False,
                )
            }

        self.assertIn(result_id, strict_unfiled())
        self.assertEqual(self.store.get_inbox_result(result_id)["review_state"], "new")

        ok, message = _apply(
            self.store,
            {"result_id": result_id, "destination": "wireline", "focus_area": "seo"},
            targets=(target,),
        )

        self.assertTrue(ok, message)
        card = self.store.get_inbox_result(result_id)
        self.assertEqual(card["suggested_destination"], "wireline")
        self.assertEqual(self.store.result_focus_areas(result_id), ["seo"])
        self.assertTrue(card["auto_filed"])
        self.assertEqual(card["review_state"], "new")
        self.assertNotIn(result_id, strict_unfiled())
        self.assertIn(
            result_id,
            {row["id"] for row in self.store.list_inbox_results(auto_filed=True)},
        )
        filed = target.checkout / "docs" / "WIRELINE.md"
        self.assertIn(f"inbox-result:{result_id}", filed.read_text("utf-8"))
        self.assertFalse((target.checkout / "docs" / "TODO.md").exists())

    def test_a_retyped_card_is_reused_when_triage_meets_its_subject_again(self):
        result_id = self.focus_card("retyped", "saas-discovery", project="foundry")
        self.assertTrue(self.store.reroute_result(
            result_id, destination="garden", focus_area="seo"))
        # The next triage files the same subject under its new area and project.
        self.assertEqual(self.focus_card("retyped", "seo", project="garden"), result_id)
        self.assertEqual(self.store.get_inbox_result(result_id)["suggested_destination"], "garden")


def setUpModule():
    # These tests model the server as this host; never depend on the machine's hostname.
    # Assigned, not mock-patched: some tests call mock.patch.stopall().
    from intel import project_delivery

    unittest.addModuleCleanup(setattr, project_delivery, "LOCAL_HOST", project_delivery.LOCAL_HOST)
    project_delivery.LOCAL_HOST = "server"


if __name__ == "__main__":
    unittest.main()
