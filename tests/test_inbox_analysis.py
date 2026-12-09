"""Focused contracts for the live source analysis runner.

These tests defend the live path:
source selection, brief/result persistence, retry behavior, and the narrow automatic candidate rule.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from intel import brief_engine, inbox_analysis, selection
from intel.schema import InboxResultDraft, IntelItem
from intel.project_delivery import ProjectTarget
from intel.store import ItemStore

ACTIVE_PROJECTS_MAP = Path(__file__).parent / "fixtures" / "projects_active.json"


def _result_block(
    *,
    category: str = "tool",
    subject: str = "FooTool",
    title: str = "Evaluate FooTool",
    body: str = "FooTool may reduce repeated triage work.",
    decision_question: str = "Should we test FooTool for repeated triage work?",
    importance: str = "high",
    domain: str = "ai",
    destination: str = "",
    route_mode: str = "manual",
) -> str:
    payload = {
        "results": [
            {
                "category": category,
                "importance": importance,
                "result_kind": "new",
                "subject_identity": subject,
                "title": title,
                "body": body,
                "decision_question": decision_question,
                "admission_reason": "The source identifies a concrete workflow improvement to evaluate.",
                "claim_text": "The source claims FooTool reduces repeated triage work.",
                "claim_status": "unverified",
                "domain": domain,
                "suggested_destination": destination,
                "route_mode": route_mode,
            }
        ],
    }
    return "```json\n" + json.dumps(payload) + "\n```"


def _no_result_block(reason: str = "Useful context, but no distinct result.") -> str:
    return (
        "```json\n"
        + json.dumps(
            {"results": [], "no_result_reason": reason}
        )
        + "\n```"
    )




def _draft(
    subject: str,
    *,
    title: str,
    body: str = "A concrete result body.",
    result_kind: str = "new",
    route_mode: str = "manual",
    destination: str = "",
    domain: str = "ai",
) -> InboxResultDraft:
    return InboxResultDraft(
        category="tool",
        domain=domain,
        subject_identity=subject,
        title=title,
        body=body,
        decision_question=f"Should Wireline adopt {subject} for the agent workflow?",
        admission_reason="The source identifies a concrete workflow improvement to evaluate.",
        result_kind=result_kind,
        claim_status="unverified",
        claim_text=f"The source makes a concrete claim about {subject}.",
        route_mode=route_mode,
        suggested_destination=destination,
    )


def _mark_analysed(store: ItemStore, item_id: str) -> None:
    """Record a prior final analysis for ``item_id`` without a brief or result."""
    with store._tx() as conn:
        conn.execute(
            "INSERT INTO inbox_item_analyses (item_id, status, recorded_at) VALUES (?, ?, ?)",
            (item_id, "analysed", "2026-07-01T00:00:00+00:00"),
        )


def _run_for_url(by_url: dict[str, str]):
    """``oneshot`` stand-in whose model reply is selected by the source URL in the prompt."""

    def oneshot(prompt, **_kwargs):
        output = "A concise source brief."
        for url, block in by_url.items():
            if url in prompt:
                output += "\n\n" + block
                break
        return True, output, ""

    return oneshot


class AnalyseStoreTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"PROJECTS_MAP": str(ACTIVE_PROJECTS_MAP)})
        env.start()
        self.addCleanup(env.stop)
        self.store = ItemStore(":memory:")
        self.root = Path(tempfile.mkdtemp())
        self.save = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="saved",
            title="Saved FooTool note",
            url="https://example.test/saved",
            provenance={"topic_tag": "infosec-security"},
        )
        self.feed_item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="feed",
            title="FooTool launch",
            url="https://example.test/feed",
            provenance={"topic_tag": "finance"},
        )
        self.feed_item.scores = {"relevance_to_me": 8.0}
        self.cold = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="cold",
            title="Cold story",
            url="https://example.test/cold",
        )
        self.cold.scores = {"relevance_to_me": 1.0}
        for item in (self.save, self.feed_item, self.cold):
            self.store.upsert_item(item)

    def tearDown(self):
        self.store.close()

    def analyse(self, replies: dict[str, str], **kwargs):
        posts = []
        projects = kwargs.pop("projects", [])
        oneshot = kwargs.pop("oneshot", _run_for_url(replies))
        with mock.patch.dict(
            os.environ, {"X_WEBHOOK_BOOKMARKS_URL": "https://hook.test"}, clear=False
        ):
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=10,
                concurrency=1,
                floor=2.0,
                oneshot=oneshot,
                projects=projects,
                post=lambda hook, content="", *, embeds=None: posts.append(
                    (hook, content, embeds)
                ),
                log=lambda *_args: None,
                **kwargs,
            )
        return outcome, posts

    def analyse_completed(self, picks, completed):
        with mock.patch.object(
            inbox_analysis, "_select_brief_items", return_value=picks
        ), mock.patch.object(
            inbox_analysis, "_run_briefs", return_value=iter(completed)
        ):
            return inbox_analysis.analyse_store(
                self.store,
                cap=len(picks),
                concurrency=2,
                floor=2.0,
                projects=[],
                oneshot=mock.Mock(),
                post=mock.Mock(),
                log=lambda *_args: None,
            )

    def test_briefs_bind_the_brief_purpose(self):
        purposes = []

        def model(prompt, **kwargs):
            purposes.append(kwargs.get("purpose"))
            return False, "", "model unavailable"

        item = brief_engine.IntelItem(
            source="x-bookmark", source_kind="x_bookmark", native_id="p", title="T",
            url="https://example.test/p",
        )
        list(inbox_analysis._run_briefs(
            [inbox_analysis.StoryCall(item)], concurrency=1, oneshot=model,
            fetch=lambda *_a, **_k: None,
        ))
        self.assertEqual(purposes, ["brief"])

    def test_success_persists_bookmark_brief_but_defers_its_decisions(self):
        outcome, posts = self.analyse(
            {
                self.save.url: _result_block(
                    subject="FooTool saved",
                    title="Saved FooTool result",
                    importance="high",
                ),
                self.feed_item.url: _no_result_block(
                    "Useful feed context without a high-impact operator decision."
                ),
            }
        )

        self.assertEqual(outcome["analysed"], 2)
        self.assertEqual(outcome["results_created"], 0)
        self.assertEqual(outcome["evidence_attached"], 0)
        self.assertEqual(outcome["no_result"], 2)
        self.assertEqual(outcome["failed"], 0)
        results = self.store.list_inbox_results(scope="all", review_state="new")
        self.assertEqual(results, [])
        kinds = {
            row["item_id"]: row["kind"] for row in self.store.list_briefs(limit=10)
        }
        self.assertEqual(kinds[self.save.id], "save")
        self.assertEqual(kinds[self.feed_item.id], "brief")
        self.assertEqual([row[0] for row in posts], ["https://hook.test"])
        ledger = self.store.inbox_analysis_state()
        self.assertEqual(set(ledger), {self.save.id, self.feed_item.id})
        self.assertEqual(ledger[self.save.id]["result_ids"], [])
        self.assertNotIn(self.cold.id, ledger)


    def test_save_filing_reports_outcome(self):
        filing = inbox_analysis.filings.Filing(
            name="Foo analytics",
            category="AI & agents",
            type="Tool",
            what_it_is="A dashboard for tracking coding-agent task latency.",
            why_it_matters="It may improve market monitoring.",
            how_to_capitalise="Compare its alerts with current venue signals.",
            investigation_notes="The author claims five venues are covered.",
            confidence="Claimed",
            flag=True,
            flag_reason="A time-sensitive venue alert is live.",
        )
        result = inbox_analysis.BriefResult(
            ok=True,
            brief="Filed save brief.",
            no_result_reason="Research only; no operator decision.",
            filing=filing,
        )
        filing_outcome = inbox_analysis.filings.FilingOutcome(ok=True, telegram_sent=True)
        log = mock.Mock()

        with mock.patch.object(
            inbox_analysis, "_select_brief_items", return_value=[self.save]
        ), mock.patch.object(
            inbox_analysis, "_run_briefs", return_value=iter([(self.save, result)])
        ), mock.patch.object(
            inbox_analysis.filings,
            "file_save",
            return_value=filing_outcome,
        ) as file_save:
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=1,
                concurrency=1,
                floor=2.0,
                projects=[],
                oneshot=mock.Mock(),
                post=mock.Mock(),
                log=log,
            )

        file_save.assert_called_once_with(
            self.store,
            self.save,
            filing,
            log=log,
        )
        self.assertEqual(outcome["filed"], 1)
        self.assertEqual(outcome["filed_failed"], 0)
        self.assertEqual(outcome["flagged"], 1)
        self.assertEqual(outcome["filing_missing"], 0)

    def test_unsent_alert_counts_as_a_failed_filing_notification(self):
        filing = inbox_analysis.filings.Filing(
            name="Existing dataset",
            category="Business & finance",
            type="Strategy",
            what_it_is="Existing research.",
            why_it_matters="Tracked research question.",
            how_to_capitalise="Compare coverage.",
            investigation_notes="No new evidence.",
            confidence="Observed",
            flag=True,
            flag_reason="",
        )
        result = inbox_analysis.BriefResult(
            ok=True,
            brief="Reused filing.",
            no_result_reason="Already known.",
            filing=filing,
        )
        receipt = inbox_analysis.filings.FilingOutcome(
            ok=True,
            telegram_sent=False,
            notification_error="Telegram notification was attempted but not confirmed",
        )
        log = mock.Mock()
        with mock.patch.object(
            inbox_analysis, "_select_brief_items", return_value=[self.save]
        ), mock.patch.object(
            inbox_analysis, "_run_briefs", return_value=iter([(self.save, result)])
        ), mock.patch.object(
            inbox_analysis.filings, "file_save", return_value=receipt
        ):
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=1,
                concurrency=1,
                projects=[],
                post=mock.Mock(),
                log=log,
            )

        self.assertEqual(outcome["filed"], 1)
        self.assertEqual(outcome["flagged"], 0)
        self.assertEqual(outcome["filed_failed"], 1)
        log.assert_any_call(
            f"[inbox] filing notification failed for {self.save.id}: "
            "Telegram notification was attempted but not confirmed"
        )

    def test_deliberate_security_save_with_null_filing_is_retained_locally(self):
        result = inbox_analysis.BriefResult(
            ok=True,
            brief="Saved security reference retained.",
            no_result_reason="Pure security material is outside the filing databases.",
            filing_disposition="not_applicable",
        )
        with mock.patch.object(
            inbox_analysis, "_select_brief_items", return_value=[self.save]
        ), mock.patch.object(
            inbox_analysis, "_run_briefs", return_value=iter([(self.save, result)])
        ), mock.patch.object(
            inbox_analysis.filings, "file_save"
        ) as file_save:
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=1,
                concurrency=1,
                projects=[],
                post=mock.Mock(),
                log=lambda *_args: None,
            )

        file_save.assert_not_called()
        self.assertEqual(outcome["filing_missing"], 0)
        self.assertEqual(outcome["analysed"], 1)
        self.assertEqual(
            self.store.get_brief(self.save.id),
            "Saved security reference retained.",
        )
        self.assertEqual(
            self.store.get_item(self.save.id).enrichment["filing"],
            {"disposition": "not_applicable"},
        )

    def test_completed_brief_is_persisted_while_slower_future_is_blocked(self):
        slow = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="slow",
            title="Slow source",
            url="https://example.test/slow",
        )
        fast_save = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="fast-save",
            title="Fast saved source",
            url="https://example.test/fast-save",
        )
        db_path = self.root / "completion-order.sqlite"
        setup_store = ItemStore(db_path)
        try:
            setup_store.upsert_item(slow)
            setup_store.upsert_item(fast_save)
        finally:
            setup_store.close()

        slow_started = threading.Event()
        release_slow = threading.Event()
        slow_finished = threading.Event()
        fast_finished = threading.Event()
        fast_staged = threading.Event()
        outcomes = []
        posts = []
        errors = []

        def oneshot(prompt, **_kwargs):
            if slow.url in prompt:
                slow_started.set()
                if not release_slow.wait(timeout=5):
                    raise AssertionError("the test did not release the slow model call")
                slow_finished.set()
                return True, (
                    "Slow source brief.\n\n"
                    + _result_block(
                        subject="Slow result",
                        title="Slow result",
                    )
                ), ""
            if fast_save.url in prompt:
                if not slow_started.wait(timeout=5):
                    raise AssertionError("the slow model call did not start")
                fast_finished.set()
                return True, (
                    "Fast saved source brief.\n\n"
                    + _result_block(
                        subject="Fast saved result",
                        title="Fast saved result",
                    )
                ), ""
            raise AssertionError("unexpected model prompt")

        def analyse():
            store = ItemStore(db_path)
            stage_item_analysis = store.stage_item_analysis

            def stage(item_id, batch_id, pick_rank, brief, results, **kwargs):
                stage_item_analysis(
                    item_id,
                    batch_id,
                    pick_rank,
                    brief,
                    results,
                    **kwargs,
                )
                if item_id == fast_save.id:
                    fast_staged.set()

            try:
                with mock.patch.object(
                    inbox_analysis,
                    "_select_brief_items",
                    return_value=[slow, fast_save],
                ), mock.patch.object(
                    store,
                    "stage_item_analysis",
                    side_effect=stage,
                ), mock.patch.dict(
                    os.environ,
                    {"X_WEBHOOK_BOOKMARKS_URL": "https://hook.test"},
                    clear=False,
                ):
                    outcomes.append(
                        inbox_analysis.analyse_store(
                            store,
                            cap=2,
                            concurrency=2,
                            floor=2.0,
                            projects=[],
                            oneshot=oneshot,
                            post=lambda hook, content="", *, embeds=None: posts.append(
                                (hook, content, embeds)
                            ),
                            log=lambda *_args: None,
                        )
                    )
            except BaseException as exc:
                errors.append(exc)
            finally:
                store.close()

        worker = threading.Thread(target=analyse, daemon=True)
        worker.start()
        try:
            self.assertTrue(
                fast_finished.wait(timeout=5),
                "the fast model call did not finish",
            )
            self.assertTrue(
                fast_staged.wait(timeout=5),
                "the completed brief and outcome were not staged while the slow call was blocked",
            )
            self.assertFalse(slow_finished.is_set())
            observer = ItemStore(db_path)
            try:
                self.assertEqual(
                    observer.get_brief(fast_save.id),
                    "Fast saved source brief.",
                )
                self.assertIsNone(observer.get_brief(slow.id))
                [pending] = observer.list_pending_item_analyses()
                self.assertEqual(
                    (
                        pending["item_id"],
                        pending["pick_rank"],
                        pending["brief_md"],
                        pending["drafts"],
                    ),
                    (
                        fast_save.id,
                        1,
                        "Fast saved source brief.",
                        [],
                    ),
                )
                self.assertEqual(
                    observer.inbox_analysis_state()[fast_save.id]["status"],
                    "pending",
                )
                self.assertEqual(
                    observer.list_inbox_results(scope="current", review_state=None),
                    [],
                )
            finally:
                observer.close()
        finally:
            release_slow.set()
            worker.join(timeout=5)

        self.assertFalse(worker.is_alive(), "analysis worker did not finish")
        if errors:
            raise errors[0]
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0]["analysed"], 2)
        self.assertEqual(outcomes[0]["results_created"], 1)
        self.assertEqual(outcomes[0]["failed"], 0)
        self.assertEqual(
            [(item.id, brief) for item, brief in outcomes[0]["briefed_saves"]],
            [(fast_save.id, "Fast saved source brief.")],
        )
        self.assertEqual([post[0] for post in posts], ["https://hook.test"])

        final_store = ItemStore(db_path)

        try:
            self.assertEqual(final_store.get_brief(slow.id), "Slow source brief.")
            results = final_store.list_inbox_results(
                scope="all",
                review_state="new",
            )
            self.assertEqual(
                {row["subject_identity"] for row in results},
                {"Slow result"},
            )
            self.assertEqual(final_store.list_pending_item_analyses(), [])
            self.assertEqual(
                set(final_store.inbox_analysis_state()),
                {slow.id, fast_save.id},
            )
        finally:
            final_store.close()

    def test_duplicate_decisions_materialize_in_pick_order_not_completion_order(self):
        first = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="ordered-first",
            title="First source",
            url="https://example.test/ordered-first",
        )
        second = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="ordered-second",
            title="Second source",
            url="https://example.test/ordered-second",
        )
        self.store.upsert_many([first, second])
        first_result = inbox_analysis.BriefResult(
            ok=True,
            brief="First brief.",
            results=[
                _draft(
                    "Shared ordered tool",
                    title="First-picked title",
                    body="First-picked body.",
                )
            ],
        )
        second_result = inbox_analysis.BriefResult(
            ok=True,
            brief="Second brief.",
            results=[
                _draft(
                    "Shared ordered tool",
                    title="Later-completed title",
                    body="Later-completed body.",
                    route_mode="auto_candidate",
                    destination="postcard",
                )
            ],
        )

        outcome = self.analyse_completed(
            [first, second],
            [(second, second_result), (first, first_result)],
        )

        self.assertEqual(
            (outcome["results_created"], outcome["evidence_attached"]),
            (1, 1),
        )
        [row] = self.store.list_inbox_results(
            scope="all", review_state=None, limit=10
        )
        self.assertEqual(
            (
                row["title"],
                row["body"],
                row["route_mode"],
                row["suggested_destination"],
            ),
            ("First-picked title", "First-picked body.", "manual", ""),
        )
        self.assertEqual(
            [
                (evidence["item_id"], evidence["evidence_role"])
                for evidence in row["evidence"]
            ],
            [(first.id, "primary"), (second.id, "supporting")],
        )

    def test_new_then_update_materializes_against_historical_base_in_pick_order(self):
        historical_item = IntelItem(
            source="archive",
            source_kind="rss",
            native_id="historical-order-base",
            title="Historical base",
            url="https://example.test/historical-order-base",
        )
        fresh = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="historical-order-new",
            title="Fresh evidence",
            url="https://example.test/historical-order-new",
        )
        update = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="historical-order-update",
            title="Update evidence",
            url="https://example.test/historical-order-update",
        )
        self.store.upsert_many([historical_item, fresh, update])
        historical_id = self.store.record_item_analysis(
            historical_item.id,
            "Historical brief.",
            [_draft("Historical ordered tool", title="Historical title")],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        fresh_result = inbox_analysis.BriefResult(
            ok=True,
            brief="Fresh brief.",
            results=[
                _draft(
                    "Historical ordered tool",
                    title="Fresh evidence title",
                    result_kind="new",
                )
            ],
        )
        update_result = inbox_analysis.BriefResult(
            ok=True,
            brief="Update brief.",
            results=[
                _draft(
                    "Historical ordered tool",
                    title="Update child title",
                    result_kind="update",
                )
            ],
        )

        outcome = self.analyse_completed(
            [fresh, update],
            [(update, update_result), (fresh, fresh_result)],
        )

        self.assertEqual(
            (
                outcome["results_created"],
                outcome["evidence_attached"],
                outcome["updates"],
            ),
            (1, 1, 1),
        )
        historical = self.store.get_inbox_result(historical_id)
        self.assertEqual(
            [
                (evidence["item_id"], evidence["evidence_role"])
                for evidence in historical["evidence"]
            ],
            [(historical_item.id, "primary"), (fresh.id, "supporting")],
        )
        children = [
            row
            for row in self.store.list_inbox_results(
                scope="all", review_state=None, limit=20
            )
            if row["updates_result_id"] == historical_id
        ]
        self.assertEqual(len(children), 1)
        self.assertEqual(children[0]["title"], "Update child title")
        self.assertEqual(
            [
                (evidence["item_id"], evidence["evidence_role"])
                for evidence in children[0]["evidence"]
            ],
            [(update.id, "primary")],
        )

    def test_pending_success_recovers_before_quiet_selection_without_a_model_call(self):
        self.store.stage_item_analysis(
            self.feed_item.id,
            "2026-08-20T00:00:00+00:00:seed",
            0,
            "Recovered brief.",
            [_draft("Recovered market tool", title="Recovered title", domain="finance")],
            brief_kind="brief",
            source_intent="curated_feed",
        )
        model = mock.Mock(side_effect=AssertionError("the model must not run"))

        def quiet_selection(_store, _items, state, **_kwargs):
            self.assertEqual(self.store.list_pending_item_analyses(), [])
            self.assertEqual(state[self.feed_item.id]["status"], "analysed")
            [recovered] = self.store.list_inbox_results(
                scope="current", review_state=None, limit=10
            )
            self.assertEqual(recovered["title"], "Recovered title")
            return []

        with mock.patch.object(
            inbox_analysis, "_select_brief_items", side_effect=quiet_selection
        ), mock.patch.object(inbox_analysis, "_run_briefs") as run_briefs:
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=10,
                concurrency=2,
                floor=2.0,
                projects=[],
                oneshot=model,
                post=mock.Mock(),
                log=lambda *_args: None,
            )

        model.assert_not_called()
        run_briefs.assert_not_called()
        self.assertEqual(
            (outcome["analysed"], outcome["results_created"], outcome["failed"]),
            (1, 1, 0),
        )
        self.assertEqual(self.store.list_pending_item_analyses(), [])
        self.assertEqual(
            self.store.inbox_analysis_state()[self.feed_item.id]["status"],
            "analysed",
        )
        [row] = self.store.list_inbox_results(
            scope="current", review_state=None, limit=10
        )
        self.assertEqual(row["title"], "Recovered title")

    def test_pending_generic_result_replay_is_current_and_auto_routes(self):
        self.store.stage_item_analysis(
            self.feed_item.id,
            "2026-08-20T00:00:00+00:00:generic",
            0,
            "Recovered generic brief.",
            [
                _draft(
                    "Recovered AI tool",
                    title="Recovered AI tool decision",
                    route_mode="auto_candidate",
                    destination="wireline",
                    domain="ai",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )
        target = ProjectTarget(
            key="server:wireline",
            name="wireline",
            host="server",
            root=self.root,
        )
        with mock.patch.object(
            inbox_analysis, "_select_brief_items", return_value=[]
        ), mock.patch(
            "intel.result_actions.send_project_candidate",
            return_value=mock.Mock(ok=True, message="sent to server:wireline"),
        ) as send:
            outcome = inbox_analysis.analyse_store(
                self.store,
                projects=["wireline"],
                project_targets=[target],
                post=mock.Mock(),
                log=lambda *_args: None,
            )

        self.assertEqual(outcome["analysed"], 1)
        self.assertEqual(outcome["automatic_candidates"], 1)
        send.assert_called_once()
        self.assertEqual(send.call_args.kwargs["target"].key, "server:wireline")
        [result] = self.store.list_inbox_results(
            scope="current", review_state=None, limit=10
        )
        self.assertEqual(result["title"], "Recovered AI tool decision")
        self.assertTrue(result["is_active"])

    def test_bookmark_proposal_does_not_attach_to_same_subject_ambient_card(self):
        outcome, _posts = self.analyse(
            {
                self.save.url: _result_block(),
                self.feed_item.url: _result_block(),
            }
        )

        self.assertEqual(outcome["results_created"], 1)
        self.assertEqual(outcome["evidence_attached"], 0)
        results = self.store.list_inbox_results(scope="all", review_state="new")
        self.assertEqual(len(results), 1)
        self.assertEqual(
            {row["item_id"] for row in results[0]["evidence"]},
            {self.feed_item.id},
        )

    def test_no_result_still_persists_brief_and_keeps_deliberate_save(self):
        outcome, posts = self.analyse(
            {
                self.save.url: _no_result_block(),
                self.feed_item.url: _no_result_block(),
            }
        )

        self.assertEqual(outcome["analysed"], 2)
        self.assertEqual(outcome["no_result"], 2)
        self.assertEqual(outcome["results_created"], 0)
        self.assertEqual(self.store.list_inbox_results(scope="current"), [])
        self.assertIsNotNone(self.store.get_brief(self.save.id))
        references = {row["item"].id: row for row in self.store.list_reference()}
        self.assertIn(self.save.id, references)
        self.assertEqual(
            references[self.save.id]["reference_note"],
            "analysed save with no separate Inbox result",
        )
        self.assertNotIn(self.feed_item.id, references)
        self.assertEqual(len(posts), 1)

    def test_useful_nondecision_keeps_brief_as_a_no_result(self):
        fake_model = mock.Mock(
            side_effect=_run_for_url(
                {
                    self.save.url: _no_result_block(
                        "Useful model capability update retained in the source brief."
                    )
                }
            )
        )
        with mock.patch.dict(os.environ, {"SELECTION_ENABLED": "0"}, clear=False):
            outcome, _posts = self.analyse(
                {},
                kinds=("x_bookmark",),
                oneshot=fake_model,
            )
        self.assertEqual(fake_model.call_count, 1)
        self.assertEqual(
            (
                outcome["analysed"],
                outcome["results_created"],
                outcome["no_result"],
                outcome["failed"],
            ),
            (1, 0, 1, 0),
        )
        self.assertIsNotNone(self.store.get_brief(self.save.id))
        self.assertEqual(self.store.list_inbox_results(scope="all"), [])
        ledger = self.store.inbox_analysis_state()[self.save.id]
        self.assertEqual(ledger["result_ids"], [])
        self.assertEqual(
            ledger["no_result_reason"],
            "Useful model capability update retained in the source brief.",
        )

    def test_security_result_enters_active_inbox_and_auto_routes(self):
        """Current Decisions are visible across domains; project routing stays independent."""
        target = ProjectTarget(
            key="workstation:orchard",
            name="orchard",
            host="workstation",
            root=self.root,
            ssh_target="workstation",
        )
        with mock.patch(
            "intel.result_actions.send_project_candidate",
            return_value=mock.Mock(ok=True, message="sent to workstation:orchard"),
        ) as send:
            outcome, _posts = self.analyse(
                {
                    self.save.url: _no_result_block(),
                    self.feed_item.url: _result_block(
                        category="learning",
                        subject="Cloud review check",
                        title="Review cloud check",
                        domain="security",
                        destination="orchard",
                        route_mode="auto_candidate",
                    ),
                },
                projects=["orchard"],
                project_targets=[target],
            )

        self.assertEqual(outcome["automatic_candidates"], 1)
        send.assert_called_once()
        self.assertEqual(send.call_args.kwargs["target"].key, "workstation:orchard")
        [result] = self.store.list_inbox_results(
            scope="current", review_state=None, limit=100
        )
        self.assertEqual(result["domain"], "security")
        self.assertTrue(result["is_active"])

    def test_automatic_candidate_for_another_active_project_is_sent(self):
        target = ProjectTarget(
            key="server:market-desk",
            name="market-desk",
            host="server",
            root=self.root,
        )
        with mock.patch(
            "intel.result_actions.send_project_candidate",
            return_value=mock.Mock(ok=True, message="sent"),
        ) as send:
            outcome, _posts = self.analyse(
                {
                    self.save.url: _no_result_block(),
                    self.feed_item.url: _result_block(
                        category="tool",
                        subject="Produce price dataset",
                        title="Adopt the produce price dataset",
                        domain="finance",
                        destination="market-desk",
                        route_mode="auto_candidate",
                    ),
                },
                projects=["market-desk"],
                project_targets=[target],
            )

        self.assertEqual(outcome["automatic_candidates"], 1)
        send.assert_called_once()
        self.assertEqual(
            send.call_args.kwargs["target"].key, "server:market-desk"
        )

    def test_dormant_project_candidate_stays_manual_and_is_not_sent(self):
        target = ProjectTarget(
            key="workstation:studio",
            name="studio",
            host="workstation",
            root=self.root,
            ssh_target="workstation",
        )
        with mock.patch("intel.result_actions.send_project_candidate") as send:
            outcome, _posts = self.analyse(
                {
                    self.save.url: _no_result_block(),
                    self.feed_item.url: _result_block(
                        category="tool",
                        subject="AI video production tool",
                        title="Adopt the AI video production tool",
                        domain="finance",
                        destination="studio",
                        route_mode="auto_candidate",
                    ),
                },
                projects=["studio"],
                project_targets=[target],
            )
        self.assertEqual(outcome["automatic_candidates"], 0)
        send.assert_not_called()
        result = next(
            row
            for row in self.store.list_inbox_results(
                scope="all", review_state=None, limit=100
            )
            if row["subject_identity"] == "AI video production tool"
        )
        self.assertEqual(result["route_mode"], "manual")
        self.assertEqual(result["suggested_destination"], "studio")

    def test_historical_postcard_automatic_result_is_left_unchanged(self):
        historical = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="historical-postcard-route",
            title="Historical Postcard route",
            url="https://example.test/historical-postcard-route",
        )
        self.store.upsert_item(historical)
        result_id = self.store.record_item_analysis(
            historical.id,
            "Historical brief",
            [
                InboxResultDraft(
                    category="learning",
                    domain="ai",
                    subject_identity="historical-postcard",
                    title="Historical Postcard candidate",
                    body="Historical candidate body.",
                    decision_question="Should this historical candidate be reviewed?",
                    result_kind="new",
                    route_mode="auto_candidate",
                    suggested_destination="postcard",
                    claim_status="unverified",
                    claim_text="Historical claim.",
                    admission_reason="The historical candidate is a concrete security-learning option.",
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )["result_ids"][0]
        before = self.store.get_inbox_result(result_id)

        send = mock.Mock()
        delivered, failed = inbox_analysis._deliver_automatic_routes(
            self.store,
            [],
            send=send,
            log=lambda *_args: None,
        )

        self.assertEqual((delivered, failed), (0, 0))
        send.assert_not_called()
        after = self.store.get_inbox_result(result_id)
        self.assertEqual(after["actions"], [])
        self.assertEqual(after["review_state"], before["review_state"])
        self.assertEqual(after["suggested_destination"], "postcard")

    def test_missing_discovered_target_fails_automatic_delivery_closed(self):
        with mock.patch("intel.result_actions.send_project_candidate") as send:
            outcome, _posts = self.analyse(
                {
                    self.save.url: _no_result_block(),
                    self.feed_item.url: _result_block(
                        category="learning",
                        subject="Retry policy",
                        title="Review retry policy",
                        domain="finance",
                        destination="orchard",
                        route_mode="auto_candidate",
                    ),
                },
                projects=["orchard"],
                project_targets=[],
            )

        self.assertEqual(outcome["automatic_candidates"], 0)
        self.assertEqual(outcome["automatic_failures"], 1)
        send.assert_not_called()

        result = next(
            row
            for row in self.store.list_inbox_results(
                scope="all", review_state=None, limit=100
            )
            if row["subject_identity"] == "Retry policy"
        )
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(result["actions"][0]["delivery_state"], "failed")
        self.assertEqual(result["actions"][0]["destination"], "unresolved:orchard")

    def test_failed_automatic_delivery_retries_when_no_new_briefs_are_due(self):
        projects_root = self.root / "automatic-retry-projects"
        repo = projects_root / "wireline"
        (repo / ".git").mkdir(parents=True)
        (repo / "docs").mkdir()
        (repo / "docs" / "WIRELINE.md").write_text("# TODO\n", encoding="utf-8")
        target = ProjectTarget(
            key="server:wireline",
            name="wireline",
            host="server",
            root=projects_root,
        )
        replies = {
            self.save.url: _no_result_block(),
            self.feed_item.url: _result_block(
                category="method",
                subject="Retryable Wireline route",
                title="Review retryable Wireline route",
                domain="finance",
                destination="wireline",
                route_mode="auto_candidate",
            ),
        }

        with mock.patch(
            "intel.result_actions.append_project_todo",
            side_effect=OSError("temporary write failure"),
        ):
            failed, _posts = self.analyse(
                replies,
                projects=["wireline"],
                project_targets=[target],
            )
        failed_result = next(
            row
            for row in self.store.list_inbox_results(
                scope="current", review_state="new", limit=100
            )
            if row["subject_identity"] == "Retryable Wireline route"
        )
        self.assertEqual(failed_result["review_state"], "new")
        self.assertEqual(failed_result["actions"][0]["delivery_state"], "failed")
        # A destination that leaves the active project map stops being eligible.
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": "/nonexistent/projects.json"}):
            suppressed, _posts = self.analyse(
                {},
                projects=["wireline"],
                project_targets=[target],
            )
        recovered, _posts = self.analyse(
            {},
            projects=["wireline"],
            project_targets=[target],
        )

        self.assertEqual(failed["automatic_failures"], 1)
        self.assertEqual(suppressed["automatic_candidates"], 0)
        self.assertEqual(recovered["analysed"], 0)
        self.assertEqual(recovered["automatic_candidates"], 1)
        result = next(
            row
            for row in self.store.list_inbox_results(
                scope="all", review_state=None, limit=100
            )
            if row["subject_identity"] == "Retryable Wireline route"
        )
        self.assertEqual(result["review_state"], "new")
        self.assertEqual(result["actions"][0]["delivery_state"], "succeeded")
        self.assertIn(
            f"<!-- inbox-result:{result['id']} -->",
            (repo / "docs" / "WIRELINE.md").read_text(encoding="utf-8"),
        )

    def test_failed_model_call_is_not_ledgered_or_partially_persisted(self):
        def failed_oneshot(_prompt, **_kwargs):
            return False, "", "claude -p exit 1: usage limit reached"

        outcome = inbox_analysis.analyse_store(
            self.store,
            cap=10,
            concurrency=1,
            floor=2.0,
            oneshot=failed_oneshot,
            projects=[],
            post=lambda *_args, **_kwargs: None,
            log=lambda *_args: None,
        )

        self.assertEqual(outcome["analysed"], 0)
        self.assertEqual(outcome["failed"], 2)
        self.assertIn("usage limit reached", outcome["last_error"])
        self.assertEqual(self.store.inbox_analysis_state(), {})
        self.assertEqual(self.store.list_inbox_results(scope="current"), [])
        self.assertIsNone(self.store.get_brief(self.save.id))

    def test_malformed_output_writes_no_brief_or_ledger_and_retries(self):
        malformed = _result_block(decision_question="")

        outcome, _posts = self.analyse(
            {self.save.url: malformed},
            kinds=("x_bookmark",),
        )

        self.assertEqual(outcome["analysed"], 0)
        self.assertEqual(outcome["failed"], 1)
        self.assertIsNone(self.store.get_brief(self.save.id))
        self.assertNotIn(
            self.save.id,
            {row["item_id"] for row in self.store.list_briefs(limit=10)},
        )
        self.assertEqual(self.store.list_inbox_results(scope="current"), [])
        self.assertEqual(self.store.inbox_analysis_state(), {})

        retry, _posts = self.analyse(
            {self.save.url: _no_result_block()},
            kinds=("x_bookmark",),
        )
        self.assertEqual(retry["analysed"], 1)
        self.assertEqual(retry["failed"], 0)
        self.assertIn(self.save.id, self.store.inbox_analysis_state())

    def test_missing_project_map_is_deny_all_not_unvalidated_passthrough(self):
        replies = {
            self.save.url: _result_block(
                subject="Saved route",
                title="Saved route",
                destination="made-up-project",
            ),
            self.feed_item.url: _result_block(
                subject="Feed route",
                title="Feed route",
                destination="made-up-project",
            ),
        }
        with mock.patch.object(inbox_analysis, "list_projects", return_value=[]):
            outcome = inbox_analysis.analyse_store(
                self.store,
                cap=10,
                concurrency=1,
                floor=2.0,
                oneshot=_run_for_url(replies),
                post=lambda *_args, **_kwargs: None,
                log=lambda *_args: None,
            )

        self.assertEqual(outcome["analysed"], 2)
        rows = self.store.list_inbox_results(scope="all", review_state=None)
        self.assertEqual({row["suggested_destination"] for row in rows}, {""})

    def test_already_analysed_source_is_not_reprocessed(self):
        _mark_analysed(self.store, self.save.id)
        outcome, _posts = self.analyse({self.feed_item.url: _no_result_block()})
        self.assertEqual(outcome["analysed"], 1)
        self.assertIsNone(self.store.get_brief(self.save.id))


class SelectionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")

    def tearDown(self):
        self.store.close()

    def _ambient(self, name, topic="ai", *, age=1, kind="github", source="rss", score=7):
        item = IntelItem(
            source=source,
            source_kind=kind,
            native_id=name,
            title=name,
            url=f"https://example.test/{name}",
            first_seen_at=datetime.now(timezone.utc) - timedelta(hours=age),
            provenance={"topic_tag": topic},
            scores={"relevance_to_me": score},
        )
        self.store.upsert_item(item)
        return item

    def _select(self, cap=100):
        with mock.patch.object(inbox_analysis, "_learned_preferences", return_value=""):
            return inbox_analysis._select_brief_items(
                self.store, self.store.list_items(limit=4000), self.store.inbox_analysis_state(),
                cap=cap, floor=2.0, kinds=None, exclude_kinds=None,
                oneshot=mock.Mock(side_effect=AssertionError("unexpected model call")),
                log=lambda *_args: None,
            )

    def test_ambient_items_are_fresh_only_and_old_ones_feed_the_backlog(self):
        # Any topic tag (or none) is in scope; only first sight inside the window decides.
        fresh = [self._ambient(f"fresh-{n}", topic)
                 for n, topic in enumerate(("ai", " Finance ", "world-news", "other", ""))]
        old = [self._ambient(f"old-{n}", topic, age=25)
               for n, topic in enumerate(("ai", "security"))]
        old_rss = self._ambient("old-rss", "ai", age=25, kind="rss")
        old_weak = self._ambient("old-weak", "ai", age=25, score=5)
        self._ambient("old-junk", "ai", age=25, score=1)
        self._ambient("fresh-junk", "ai", score=1)
        save = self._ambient("save-old-unscored", "other", age=200, kind="x_bookmark", score=0)
        with mock.patch.dict(os.environ, {"SELECTION_WINDOW_HOURS": "24"}):
            candidates, saves, hours, aged_out = inbox_analysis._build_pool(
                self.store, {}, floor=2, fenced=[]
            )
        self.assertEqual({item.id for item in candidates}, {item.id for item in fresh})
        self.assertEqual([item.id for item in saves], [save.id])
        self.assertEqual(hours, 24)
        # Junk is junk at any age: the floor applies to the aged-out set too.
        self.assertEqual({item.id for item in aged_out},
                         {item.id for item in (*old, old_rss, old_weak)})
        with mock.patch.dict(os.environ, {
            "SELECTION_BACKLOG_SOURCES": "github",
            "SELECTION_BACKLOG_PER_RUN": "20",
            "SELECTION_BACKLOG_FLOOR": "6",
        }):
            # Only backlog lanes above the backlog floor drip back in.
            self.assertEqual(
                {item.id for item in inbox_analysis._backlog_drip(aged_out, set())},
                {item.id for item in old},
            )

    def test_scope_keeps_saves_and_items_first_seen_inside_the_window(self):
        fresh = self._ambient("fresh")
        missing = self._ambient("missing")
        missing.first_seen_at = None  # no usable stamp fails open, as in _within_window
        old = self._ambient("old", age=200)
        save = self._ambient("save", "other", age=200, kind="x_bookmark", score=0)
        blocked = self._ambient("disguised-save", source="sessions", kind="x_bookmark")
        items = [fresh, missing, old, save, blocked]
        self.assertEqual(
            {item.id for item in inbox_analysis._analysis_scope(items, window_hours=24)},
            {fresh.id, missing.id, save.id},
        )
        # No window: ambient items have no age limit.
        self.assertEqual(
            {item.id for item in inbox_analysis._analysis_scope(items, window_hours=0)},
            {fresh.id, missing.id, old.id, save.id},
        )

    def test_preview_and_real_selection_agree_across_all_modes(self):
        fresh = self._ambient("fresh-judge")
        automatic = self._ambient("fresh-auto", "founder", score=9)
        backlog = self._ambient("backlog-old", "finance", age=200)
        save = self._ambient("saved", "other", age=200, kind="x_bookmark", score=0)
        followed_save = self._ambient(
            "followed-save", "other", age=200, kind="x_bookmark", source="x-following:one"
        )
        backlog_best = self._ambient("backlog-best", age=200, score=10)
        self._ambient("old-rss", age=200, kind="rss", score=10)  # not a backlog lane
        self._ambient("following", source="x-following:one", score=10)
        self._ambient("low-score", score=1)
        self._ambient("disguised-save", source="sessions", kind="x_bookmark")
        self._ambient("disguised-feed", kind="claude-code")
        processed = self._ambient("already-analysed")
        _mark_analysed(self.store, processed.id)

        def choose(items, **_kwargs):
            return selection.SelectionResult(
                ok=True, picks=[(item, n, [], "Relevant evidence") for n, item in enumerate(items, 1)],
                shown=len(items), pool=len(items),
            )

        for enabled, tournament in (("0", "0"), ("1", "0"), ("1", "1")):
            with self.subTest(enabled=enabled, tournament=tournament), mock.patch.dict(os.environ, {
                "SELECTION_ENABLED": enabled, "SELECTION_TOURNAMENT": tournament,
                "SELECTION_WINDOW_HOURS": "24", "SELECTION_AUTO_BRIEF_FLOOR": "8",
                "SELECTION_BACKLOG_SOURCES": "github", "SELECTION_BACKLOG_PER_RUN": "20",
                "SELECTION_BACKLOG_FLOOR": "6", "INBOX_ANALYSIS_EXCLUDE_SOURCES": "x-following",
            }):
                before = self.store._conn.total_changes
                with (
                    mock.patch.object(inbox_analysis.selection, "run_selection",
                                      side_effect=AssertionError("preview called model")),
                    mock.patch.object(inbox_analysis.selection, "run_queue_judgement",
                                      side_effect=AssertionError("preview called model")),
                ):
                    preview = inbox_analysis.preview_brief_selection(self.store, cap=100)
                self.assertEqual(self.store._conn.total_changes, before)
                if preview["mode"] == "top_scored":
                    projected = preview["picks"]
                else:
                    projected = preview["saves"] + preview["model_candidates"]
                    if preview["mode"] == "queue":
                        projected += preview["auto_floor"] + preview["backlog"]
                with (
                    mock.patch.object(inbox_analysis.selection, "run_selection", side_effect=choose),
                    mock.patch.object(inbox_analysis.selection, "run_queue_judgement", side_effect=choose),
                ):
                    selected = self._select()
                expected = {fresh.id, automatic.id, save.id, followed_save.id}
                if preview["mode"] == "queue":
                    expected |= {backlog.id, backlog_best.id}
                self.assertEqual({item.id for item in projected}, expected)
                self.assertEqual({item.id for item in selected}, expected)

    def test_focus_mode_analyses_every_window_save_and_kept_reference(self):
        save = self._ambient("saved", "other", age=200, kind="x_bookmark", score=0)
        playlist = self._ambient("playlist", "other", kind="youtube_save", score=0)
        done = self._ambient("save-analysed", "other", kind="youtube_save")
        _mark_analysed(self.store, done.id)
        kept = self._ambient("kept-rss", "other", age=200, kind="rss", score=0)
        self.store.mark_reference(kept.id)
        kept_repo = self._ambient("kept-old-repo", "other", age=200,
                                  kind="github", source="github", score=0)
        kept_following = self._ambient("kept-following", "other", age=200,
                                       kind="x_following", source="x-following", score=0)
        self.store.mark_reference(kept_repo.id)
        self.store.mark_reference(kept_following.id)
        blocked_reference = self._ambient("disguised-kept", kind="miner")
        self.store.mark_reference(blocked_reference.id)
        self._ambient("disguised-extraction", source="sessions", kind="youtube_save")
        feed = self._ambient("feed-auto", "founder", score=9)
        self._ambient("feed-low", score=1)
        base_env = {
            "SELECTION_WINDOW_HOURS": "24", "SELECTION_AUTO_BRIEF_FLOOR": "8",
            "SELECTION_BACKLOG_PER_RUN": "0", "INBOX_ANALYSIS_EXCLUDE_SOURCES": "x-following",
        }

        def choose(items, **_kwargs):
            return selection.SelectionResult(
                ok=True, picks=[(item, n, [], "Relevant") for n, item in enumerate(items, 1)],
                shown=len(items), pool=len(items),
            )

        with mock.patch.dict(os.environ, {**base_env, "SOURCE_DECISIONS_ENABLED": "1",
                                          "SELECTION_ENABLED": "0"}):
            decision = self._select()
        self.assertEqual({item.id for item in decision}, {save.id, playlist.id, feed.id})

        extractions = {save.id, playlist.id, kept.id, kept_repo.id, kept_following.id}
        for enabled, tournament in (("0", "0"), ("1", "0"), ("1", "1")):
            with self.subTest(enabled=enabled, tournament=tournament), mock.patch.dict(os.environ, {
                **base_env, "SOURCE_DECISIONS_ENABLED": "0",
                "SELECTION_ENABLED": enabled, "SELECTION_TOURNAMENT": tournament,
            }):
                before = self.store._conn.total_changes
                preview = inbox_analysis.preview_brief_selection(self.store, cap=1)
                self.assertEqual(self.store._conn.total_changes, before)
                self.assertEqual({item.id for item in preview["extractions"]}, extractions)
                with (
                    mock.patch.object(inbox_analysis.selection, "run_selection", side_effect=choose),
                    mock.patch.object(inbox_analysis.selection, "run_queue_judgement",
                                      side_effect=choose),
                ):
                    selected = self._select(cap=1)
                ids = [item.id for item in selected]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(set(ids), extractions | {feed.id})
                picked_kept = next(item for item in selected if item.id == kept.id)
                self.assertTrue(brief_engine.wants_extraction(picked_kept))

    def test_feed_summaries_off_briefs_only_saves_and_kept_references(self):
        save = self._ambient("saved", "other", age=200, kind="x_bookmark", score=0)
        kept = self._ambient("kept", "other", age=5, kind="rss", score=0)
        self.store.mark_reference(kept.id)
        feed = self._ambient("feed", "founder", score=9)
        base_env = {"SELECTION_ENABLED": "1", "SELECTION_TOURNAMENT": "0",
                    "SELECTION_WINDOW_HOURS": "24", "SELECTION_AUTO_BRIEF_FLOOR": "8",
                    "SELECTION_BACKLOG_PER_RUN": "0", "INBOX_ANALYSIS_EXCLUDE_SOURCES": ""}

        def choose(items, **_kwargs):
            return selection.SelectionResult(
                ok=True, picks=[(item, n, [], "Relevant") for n, item in enumerate(items, 1)],
                shown=len(items), pool=len(items),
            )

        sources = {save.id, kept.id}
        for decisions in ("0", "1"):
            env = {**base_env, "SOURCE_DECISIONS_ENABLED": decisions}
            with self.subTest(decisions=decisions, feed_summaries="0"), mock.patch.dict(
                os.environ, {**env, "FEED_SUMMARIES_ENABLED": "0"}
            ), mock.patch.object(
                inbox_analysis.selection, "run_selection",
                side_effect=AssertionError("no selection call"),
            ):
                preview = inbox_analysis.preview_brief_selection(self.store, cap=10)
                self.assertEqual(preview["mode"], "extractions")
                self.assertEqual({item.id for item in preview["extractions"]}, sources)
                self.assertEqual({item.id for item in self._select()}, sources)
            # Unchanged with the knob on: the listwise selection still adds the feed item.
            with self.subTest(decisions=decisions, feed_summaries="1"), mock.patch.dict(
                os.environ, {**env, "FEED_SUMMARIES_ENABLED": "1"}
            ), mock.patch.object(
                inbox_analysis.selection, "run_selection", side_effect=choose,
            ) as run_selection:
                self.assertIn(feed.id, {item.id for item in self._select()})
                run_selection.assert_called_once()

    def _default_selection_env(self, **overrides):
        """Every selection knob unset (the shipped defaults) except ``overrides``."""
        env = mock.patch.dict(os.environ, overrides)
        env.start()
        self.addCleanup(env.stop)
        for key in [k for k in os.environ if k.startswith("SELECTION_") and k not in overrides]:
            del os.environ[key]
        for key in ("SOURCE_DECISIONS_ENABLED", "FEED_SUMMARIES_ENABLED"):
            os.environ.pop(key, None)
        projects = mock.patch.object(selection, "list_projects", return_value=[])
        projects.start()
        self.addCleanup(projects.stop)

    def _select_with(self, oneshot, cap=100):
        with mock.patch.object(inbox_analysis, "_learned_preferences", return_value=""):
            return inbox_analysis._select_brief_items(
                self.store, self.store.list_items(limit=4000), self.store.inbox_analysis_state(),
                cap=cap, floor=2.0, kinds=None, exclude_kinds=None, oneshot=oneshot,
                log=lambda *_args: None,
            )

    def test_default_env_judges_the_queue_and_reads_the_floor_without_a_model_call(self):
        self._default_selection_env()
        at_floor = self._ambient("at-floor", score=8)
        below = self._ambient("below-floor", score=7)

        def choose(items, **_kwargs):
            return selection.SelectionResult(
                ok=True, picks=[(item, n, [], "Relevant") for n, item in enumerate(items, 1)],
                shown=len(items), pool=len(items),
            )

        with mock.patch.object(inbox_analysis.selection, "run_selection",
                               side_effect=AssertionError("single pass in default mode")), \
                mock.patch.object(inbox_analysis.selection, "run_queue_judgement",
                                  side_effect=choose) as judge:
            selected = self._select()
        self.assertEqual([item.id for item in judge.call_args.args[0]], [below.id])
        self.assertEqual({item.id for item in selected}, {at_floor.id, below.id})

        # Alone at the floor, the item is read and the model is never called.
        _mark_analysed(self.store, below.id)
        _mark_analysed(self.store, at_floor.id)
        alone = self._ambient("at-floor-2", score=8)
        selected = self._select()   # its oneshot raises on any model call
        self.assertEqual([item.id for item in selected], [alone.id])
        self.assertEqual(selected[0].provenance["selection"]["admitted"], "auto-brief-floor")

    def test_tournament_zero_still_runs_the_single_pass(self):
        self._default_selection_env(SELECTION_TOURNAMENT="0")
        item = self._ambient("listed", score=7)
        outcome = selection.SelectionResult(ok=True, picks=[(item, 1, [], "Relevant")],
                                            shown=1, pool=1)
        with mock.patch.object(inbox_analysis.selection, "run_queue_judgement",
                               side_effect=AssertionError("queue judgement with TOURNAMENT=0")), \
                mock.patch.object(inbox_analysis.selection, "run_selection",
                                  return_value=outcome) as single:
            selected = self._select()
        single.assert_called_once()
        self.assertEqual([it.id for it in selected], [item.id])

    def test_default_env_falls_back_to_top_scored_when_every_batch_fails(self):
        self._default_selection_env(SELECTION_CHUNKS="2")
        best = self._ambient("best-below-floor", score=7)
        for n in range(3):
            self._ambient(f"weaker-{n}", score=5)
        calls = []

        def down(prompt, **_kwargs):
            calls.append(prompt)
            return False, "", "provider down"

        selected = self._select_with(down, cap=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual([item.id for item in selected], [best.id])

    def test_failed_selection_never_opens_the_archive_and_empty_is_a_verdict(self):
        fresh = self._ambient("fallback-fresh", score=5)
        # Old and outside every backlog lane (github): only an opened archive could pick it.
        self._ambient("fallback-old", age=200, score=7, kind="rss")
        save = self._ambient("fallback-save", "other", age=200, kind="x_bookmark", score=0)
        for tournament in ("0", "1"):
            for ok in (False, True):
                with self.subTest(tournament=tournament, ok=ok), mock.patch.dict(os.environ, {
                    "SELECTION_ENABLED": "1", "SELECTION_TOURNAMENT": tournament,
                    "SELECTION_WINDOW_HOURS": "24", "SELECTION_AUTO_BRIEF_FLOOR": "8",
                    "SELECTION_BACKLOG_SOURCES": "github", "INBOX_ANALYSIS_EXCLUDE_SOURCES": "",
                }), mock.patch.object(
                    inbox_analysis.selection, "run_selection",
                    return_value=selection.SelectionResult(ok=ok),
                ), mock.patch.object(
                    inbox_analysis.selection, "run_queue_judgement",
                    return_value=selection.SelectionResult(ok=ok),
                ):
                    selected = self._select()
                expected = {save.id} if ok else {save.id, fresh.id}
                self.assertEqual({item.id for item in selected}, expected)

    def test_without_window_every_ambient_item_is_a_candidate_and_saves_bypass_scope(self):
        def ambient(native_id, topic, score, **extra):
            item = IntelItem(
                source="example-feed", source_kind="rss", native_id=native_id,
                title=native_id, url=f"https://example.test/{native_id}",
                provenance={"topic_tag": topic}, **extra,
            )
            item.scores = {"relevance_to_me": score}
            return item

        tagged = ambient("tagged", " World_News ", 7.0)
        untagged = ambient("untagged", "", 8.0)
        listed = ambient("listed", "ai", 9.0, enrichment={"metadata": {"list_name": "ai-ml"}})
        junk = ambient("junk", "ai", 1.0)
        saved_security = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="saved-security",
            title="Saved audit technique",
            url="https://example.test/saved-security",
            provenance={"topic_tag": "security"},
        )
        for item in (tagged, untagged, listed, junk, saved_security):
            item.first_seen_at = datetime.now(timezone.utc) - timedelta(days=400)
            self.store.upsert_item(item)

        candidates, saves = inbox_analysis.build_candidate_pool(
            self.store, {}, floor=2.0, fenced=[], window_hours=0
        )

        # Highest relevance first; only the junk floor applies, never topic or age.
        self.assertEqual([item.id for item in candidates], [listed.id, untagged.id, tagged.id])
        self.assertEqual([item.id for item in saves], [saved_security.id])

    def test_selection_uses_exact_picks_and_records_why(self):
        first = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="first",
            title="First",
            url="https://example.test/first",
            provenance={"topic_tag": "finance"},
        )
        second = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="second",
            title="Second",
            url="https://example.test/second",
            provenance={"topic_tag": "finance"},
        )
        first.scores = {"relevance_to_me": 8.0}
        second.scores = {"relevance_to_me": 7.0}
        for item in (first, second):
            self.store.upsert_item(item)

        choice = selection.SelectionResult(
            ok=True,
            picks=[(second, 1, ["actionable"], "Closer operator fit")],
            shown=2,
            pool=2,
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SELECTION_ENABLED": "1",
                    "SELECTION_TOURNAMENT": "0",
                    "SELECTION_WINDOW_HOURS": "0",
                },
                clear=False,
            ),
            mock.patch.object(
                inbox_analysis.selection, "run_selection", return_value=choice
            ),
        ):
            picked = inbox_analysis._select_brief_items(
                self.store,
                self.store.list_items(limit=10),
                {},
                cap=1,
                floor=2.0,
                kinds=None,
                exclude_kinds=None,
                oneshot=lambda *_args, **_kwargs: None,
                log=lambda *_args: None,
            )

        self.assertEqual([item.id for item in picked], [second.id])
        stored = self.store.get_item(second.id)
        if stored is None:
            self.fail("selected item disappeared from the store")
        self.assertEqual(stored.provenance["selection"]["why"], "Closer operator fit")

    def test_top_scored_preview_is_exact_and_does_not_call_a_model(self):
        item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="top-scored-preview",
            title="Top-scored preview",
            url="https://example.test/top-scored-preview",
            provenance={"topic_tag": "finance"},
        )
        item.scores = {"relevance_to_me": 6.0}
        self.store.upsert_item(item)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SELECTION_ENABLED": "0",
                    "INBOX_ANALYSIS_EXCLUDE_SOURCES": "",
                },
                clear=False,
            ),
            mock.patch.object(
                inbox_analysis.selection,
                "run_selection",
                side_effect=AssertionError("preview called the model"),
            ),
            mock.patch.object(
                inbox_analysis.selection,
                "run_queue_judgement",
                side_effect=AssertionError("preview called the model"),
            ),
        ):
            preview = inbox_analysis.preview_brief_selection(
                self.store,
                cap=1,
                floor=2.0,
            )

        self.assertEqual(preview["mode"], "top_scored")
        self.assertTrue(preview["exact"])
        self.assertEqual(preview["final_count"], 1)
        self.assertEqual(len(preview["picks"]), 1)

    def test_queue_preview_separates_every_deterministic_slice_without_writes(self):
        old = datetime.now(timezone.utc) - timedelta(days=10)
        save = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="preview-save",
            title="Saved item",
            url="https://example.test/preview-save",
        )
        automatic = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="preview-auto",
            title="Automatic item",
            url="https://example.test/preview-auto",
            provenance={"topic_tag": "finance"},
        )
        judged = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="preview-judge",
            title="Judged item",
            url="https://example.test/preview-judge",
            provenance={"topic_tag": "finance"},
        )
        backlog = IntelItem(
            source="github",
            source_kind="github",
            native_id="preview-backlog",
            title="Backlog item",
            url="https://example.test/preview-backlog",
            first_seen_at=old,
            provenance={"topic_tag": "finance"},
        )
        automatic.scores = {"relevance_to_me": 9.0}
        judged.scores = {"relevance_to_me": 5.0}
        backlog.scores = {"relevance_to_me": 7.0}
        for item in (save, automatic, judged, backlog):
            self.store.upsert_item(item)
        changes_before = self.store._conn.total_changes

        with (
            mock.patch.dict(
                os.environ,
                {
                    "SELECTION_ENABLED": "1",
                    "SELECTION_TOURNAMENT": "1",
                    "SELECTION_WINDOW_HOURS": "24",
                    "SELECTION_AUTO_BRIEF_FLOOR": "8",
                    "SELECTION_BACKLOG_SOURCES": "github",
                    "SELECTION_BACKLOG_PER_RUN": "20",
                    "SELECTION_BACKLOG_FLOOR": "6",
                    "INBOX_ANALYSIS_EXCLUDE_SOURCES": "",
                },
                clear=False,
            ),
            mock.patch.object(
                inbox_analysis.selection,
                "run_queue_judgement",
                side_effect=AssertionError("preview called the model"),
            ),
        ):
            preview = inbox_analysis.preview_brief_selection(self.store, floor=2.0)

        self.assertEqual(preview["mode"], "queue")
        self.assertFalse(preview["exact"])
        self.assertIsNone(preview["final_count"])
        self.assertEqual([item.id for item in preview["saves"]], [save.id])
        self.assertEqual([item.id for item in preview["auto_floor"]], [automatic.id])
        self.assertEqual([item.id for item in preview["backlog"]], [backlog.id])
        self.assertEqual(
            [item.id for item in preview["model_candidates"]], [judged.id]
        )
        self.assertEqual(self.store._conn.total_changes, changes_before)
        for item in (automatic, judged, backlog):
            self.assertNotIn("selection", self.store.get_item(item.id).provenance)

    def test_listwise_preview_separates_saves_from_model_candidates(self):
        save = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="listwise-save",
            title="Saved item",
            url="https://example.test/listwise-save",
        )
        candidate = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="listwise-candidate",
            title="Candidate",
            url="https://example.test/listwise-candidate",
            provenance={"topic_tag": "finance"},
        )
        candidate.scores = {"relevance_to_me": 6.0}
        self.store.upsert_item(save)
        self.store.upsert_item(candidate)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "SELECTION_ENABLED": "1",
                    "SELECTION_TOURNAMENT": "0",
                    "SELECTION_WINDOW_HOURS": "0",
                    "INBOX_ANALYSIS_EXCLUDE_SOURCES": "",
                },
                clear=False,
            ),
            mock.patch.object(
                inbox_analysis.selection,
                "run_selection",
                side_effect=AssertionError("preview called the model"),
            ),
        ):
            preview = inbox_analysis.preview_brief_selection(self.store, floor=2.0)

        self.assertEqual(preview["mode"], "listwise")
        self.assertIsNone(preview["final_count"])
        self.assertEqual([item.id for item in preview["saves"]], [save.id])
        self.assertEqual(
            [item.id for item in preview["model_candidates"]], [candidate.id]
        )


class StageFocusAnalysisTests(unittest.TestCase):
    def test_staging_preserves_classified_empty_versus_unclassified(self):
        for kind in ("rss", "x_bookmark"):
            for areas, classified, expected in (
                (("price-data",), True, ("price-data",)),
                ((), True, ()),
                ((), False, None),
                (("price-data",), False, None),
            ):
                with self.subTest(kind=kind, areas=areas, classified=classified):
                    item = IntelItem(
                        source="test",
                        source_kind=kind,
                        native_id="focus",
                        title="Focus evidence",
                        url="https://example.test/focus",
                    )
                    result = inbox_analysis.BriefResult(
                        ok=True,
                        brief="Source evidence.",
                        no_result_reason="No operator decision.",
                        focus_areas=areas,
                        focus_classified=classified,
                    )
                    store = mock.Mock(spec=ItemStore)
                    inbox_analysis.stage_story_analysis(
                        store,
                        inbox_analysis.StoryCall(item),
                        result,
                        batch_id="focus-batch",
                        rank=2,
                    )
                    store.stage_item_analysis.assert_called_once_with(
                        item.id,
                        "focus-batch",
                        2,
                        result.brief,
                        result.results,
                        brief_kind="save" if kind == "x_bookmark" else "brief",
                        source_intent="saved_by_operator" if kind == "x_bookmark" else "curated_feed",
                        no_result_reason=result.no_result_reason,
                        focus_areas=expected,
                        focus_lead="",
                        item_verdict="",
                    )

    def test_summary_lead_survives_staging_reopen_materialization_and_story_fold(self):
        from intel import brief_engine

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intel.sqlite3"
            store = ItemStore(path)
            primary, member = (
                IntelItem(source="test", source_kind="x_bookmark", native_id=native,
                          title=native, url=f"https://example.test/{native}")
                for native in ("primary", "member")
            )
            for item in (primary, member):
                store.upsert_item(item)
            lead = "Try session retrospectives on coding corrections (agentic-coding)."
            payload = {"results": [{"invalid": "discard"}], "lead": lead,
                       "verdict": "ignore", "project": "Wireline", "show_me": "true",
                       "focus_areas": [], "filing": None, "tags": ["ai-agents"]}
            # A save is never "ignore"; the listed project keeps its canonical name.
            verdict = json.dumps({"verdict": "worth_knowing", "project": "wireline",
                                  "show_me": True, "lead": lead}, separators=(",", ":"))
            output = "Source evidence.\n```json\n" + json.dumps(payload) + "\n```"
            with mock.patch.dict(os.environ, {"SOURCE_DECISIONS_ENABLED": "0"}):
                result = brief_engine.run_brief(
                    primary, projects=["wireline"],
                    call=lambda *_args, **_kwargs: (True, output, ""),
                    prepare=lambda *args, **kwargs: brief_engine.PreparedPhotos(None, 0, 0, ""),
                )
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.item_verdict, verdict)
            inbox_analysis.stage_story_analysis(
                store, inbox_analysis.StoryCall(primary), result, batch_id="focus", rank=0,
            )
            self.assertEqual(store.list_pending_item_analyses()[0]["focus_lead"], lead)
            self.assertEqual(store.list_pending_item_analyses()[0]["item_verdict"], verdict)
            store.close()
            store = ItemStore(path)
            try:
                recorded = store.materialize_pending_item_analysis(primary.id)
                self.assertEqual(recorded["result_ids"], [])
                self.assertEqual(recorded["no_result_reason"], brief_engine.SUMMARY_NO_RESULT_REASON)
                store.fold_story_member(member.id, primary.id)
                rows = store._conn.execute(
                    "SELECT focus_lead, item_verdict FROM inbox_item_analyses ORDER BY item_id"
                ).fetchall()
                self.assertEqual([row["focus_lead"] for row in rows], [lead, lead])
                self.assertEqual([row["item_verdict"] for row in rows], [verdict, verdict])
                self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM inbox_results").fetchone()[0], 0)
            finally:
                store.close()

    def test_old_pending_payload_defaults_to_empty_lead(self):
        store = ItemStore(":memory:")
        try:
            item = IntelItem(source="test", source_kind="rss", native_id="old",
                             title="Old source", url="https://example.test/old")
            store.upsert_item(item)
            store.stage_item_analysis(
                item.id, "old", 0, "Old brief.", [], brief_kind="brief",
                source_intent="curated_feed", no_result_reason="Reference only.",
            )
            pending = store.list_pending_item_analyses()[0]
            payload = json.loads(pending["outcome_payload"])
            payload.pop("focus_lead")
            payload.pop("item_verdict")
            with store._tx() as conn:
                conn.execute("UPDATE pending_item_analyses SET outcome_payload = ?",
                             (json.dumps(payload),))
            self.assertEqual(store.list_pending_item_analyses()[0]["focus_lead"], "")
            self.assertEqual(store.list_pending_item_analyses()[0]["item_verdict"], "")
            store.materialize_pending_item_analysis(item.id)
            row = store._conn.execute(
                "SELECT focus_lead, item_verdict FROM inbox_item_analyses"
            ).fetchone()
            self.assertEqual(row["focus_lead"], "")
            self.assertEqual(row["item_verdict"], "")
        finally:
            store.close()

    def test_worker_fetches_ambient_page_into_the_prompt(self):
        item = IntelItem(source="rss", source_kind="rss", native_id="altk",
                         title="TrajectoryKit", url="https://example.test/trajectorykit",
                         text="Feed excerpt.")
        fetch = mock.Mock(return_value={"url": item.url, "title": "TrajectoryKit",
                                        "text": "TrajectoryKit mines agent trajectories into rules."})
        prompts = []

        def oneshot(prompt, **_kwargs):
            prompts.append(prompt)
            return True, 'Brief.\n```json\n{"results": [], "verdict": "proposal"}\n```', ""

        with mock.patch.dict(os.environ, {"SOURCE_DECISIONS_ENABLED": "0"}):
            results = list(inbox_analysis._run_briefs(
                [inbox_analysis.StoryCall(item)], concurrency=1, oneshot=oneshot,
                projects=[], fetch=fetch,
            ))
        fetch.assert_called_once_with(item.url, max_chars=brief_engine.AMBIENT_SOURCE_CHARS)
        self.assertIn("TrajectoryKit mines agent trajectories into rules.", prompts[0])
        self.assertTrue(results[0][1].ok, results[0][1].error)
        self.assertEqual(json.loads(results[0][1].item_verdict)["verdict"], "proposal")


def setUpModule():
    # These tests model the server as this host; never depend on the machine's hostname.
    # Assigned, not mock-patched: some tests call mock.patch.stopall().
    from intel import project_delivery

    unittest.addModuleCleanup(setattr, project_delivery, "LOCAL_HOST", project_delivery.LOCAL_HOST)
    project_delivery.LOCAL_HOST = "server"


if __name__ == "__main__":
    unittest.main()
