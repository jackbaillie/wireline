"""Focused offline tests for high-impact Decision delivery."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel.decision_push import format_decision_message, push_high_impact_decisions
from intel.telegram_delivery import TelegramConfig
from intel.schema import InboxResultDraft, IntelItem
from intel.store import ItemStore


class _Store:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def list_inbox_results(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.rows)


def _row(result_id="inbox:high", **overrides):
    row = {
        "id": result_id,
        "title": "Rotate the exposed signing key",
        "body": "The source documents active exposure of the current key.",
        "decision_question": "Should the project rotate the exposed signing key today?",
        "admission_reason": "The reported exposure creates an immediate security choice.",
        "category": "project_change",
        "subject_identity": "Project signing key",
        "importance": "high",
        "result_kind": "new",
        "suggested_destination": "wireline",
        "created_at": "2026-08-30T12:00:00+00:00",
        "evidence": [{"source_kind": "rss"}],
    }
    row.update(overrides)
    return row


class DecisionPushTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.state = self.root / "high_impact_decisions.json"
        self.config = TelegramConfig(bot_token="offline-token", chat_push="push-chat")

    def test_message_leads_with_question_and_links_first_available_evidence(self):
        row = _row(
            title="WIDGET <beta> release",
            decision_question="Upgrade WIDGET today?",
            body="The release ships at 14:00 UTC & migrations are live.",
            admission_reason="The old version loses support in 30 minutes.",
            suggested_destination="tools & platform",
            evidence=[
                {"source_url": "", "source_title": "Internal note"},
                {"source_url": 'https://example.com/release?a=1&pkg="WIDGET"',
                 "source_title": "Listing announcement"},
                {"source_url": "https://example.com/secondary",
                 "source_title": "Secondary coverage"},
            ],
        )
        message = format_decision_message(row)
        self.assertEqual(message.split("\n\n"), [
            "<b>DECISION</b>",
            "<b>Upgrade WIDGET today?</b>",
            "WIDGET &lt;beta&gt; release",
            "The release ships at 14:00 UTC &amp; migrations are live.",
            "<b>Why now:</b> The old version loses support in 30 minutes.",
            "<b>Project:</b> tools &amp; platform",
            '<a href="https://example.com/release?a=1&amp;pkg=&quot;WIDGET&quot;">↗</a>',
        ])

    def test_message_without_evidence_does_not_add_an_empty_link(self):
        self.assertNotIn("<a ", format_decision_message(_row(evidence=[])))

    def test_missing_telegram_config_is_a_clean_noop(self):
        store = _Store([_row()])
        result = push_high_impact_decisions(
            store,
            config=TelegramConfig(bot_token="offline-token", chat_push=""),
            state_path=self.state,
            sender=lambda *_args, **_kwargs: self.fail("sender must not run"),
        )
        self.assertEqual(result, {"seeded": 0, "sent": []})
        self.assertEqual(store.calls, [])
        self.assertFalse(self.state.exists())

    def test_first_run_seeds_backlog_then_new_success_sends_once(self):
        store = _Store(
            [
                _row(),
                _row("inbox:medium", importance="medium"),
            ]
        )
        attempts = []

        def sender(chat_id, text, *, bot_token):
            attempts.append((chat_id, text, bot_token))
            if len(attempts) == 1:
                raise OSError("offline failure")
            return 1

        seeded = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=sender,
        )
        self.assertEqual(seeded, {"seeded": 1, "sent": []})
        self.assertEqual(attempts, [])
        payload = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual(payload["seen_ids"], ["inbox:high"])
        self.assertEqual(set(payload), {"schema_version", "seen_ids", "attempting_ids"})

        store.rows.insert(0, _row("inbox:new-high", title="Block a dangerous deployment"))
        failed = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=sender,
        )
        self.assertEqual(failed, {"seeded": 0, "sent": []})
        self.assertEqual(
            json.loads(self.state.read_text(encoding="utf-8"))["seen_ids"],
            ["inbox:high"],
        )

        delivered = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=sender,
        )
        sent = delivered["sent"]
        self.assertEqual(delivered["seeded"], 0)
        self.assertEqual([record["id"] for record in sent], ["inbox:new-high"])
        self.assertEqual(len(attempts), 2)
        self.assertIn("Block a dangerous deployment", attempts[1][1])
        payload = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual(payload, {
            "schema_version": 2,
            "seen_ids": ["inbox:high", "inbox:new-high"],
            "attempting_ids": [],
        })
        self.assertEqual(sent[0]["decision_question"], _row()["decision_question"])
        self.assertNotIn("evidence", sent[0])

        repeated = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=sender,
        )
        self.assertEqual(repeated, {"seeded": 0, "sent": []})
        self.assertEqual(len(attempts), 2)
        self.assertEqual(
            store.calls[-1],
            {"scope": "current", "review_state": None, "limit": 1000},
        )

    def test_real_store_selector_includes_domains_but_excludes_inactive_results(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)

        def record(native_id, *, domain="finance"):
            item = IntelItem(
                source="rss",
                source_kind="rss",
                native_id=native_id,
                title=f"Source {native_id}",
                url=f"https://example.test/{native_id}",
            )
            store.upsert_item(item)
            return store.record_item_analysis(
                item.id,
                "brief",
                [
                    InboxResultDraft(
                        category="opportunity",
                        domain=domain,
                        importance="high",
                        subject_identity=native_id,
                        title=f"Decision {native_id}",
                        body="Evidence for a concrete project decision.",
                        decision_question=f"Should the project adopt {native_id} to reduce measured processing delays?",
                        admission_reason="Measured delays justify changing the project's processing workflow.",
                    )
                ],
                brief_kind="brief",
                source_intent="curated_feed",
            )["result_ids"][0]

        existing = record("existing-market")
        security = record("security-tool", domain="security")
        reference = record("reference-tool", domain="ai")
        archived = record("archived-market")
        store._conn.execute(
            "UPDATE inbox_results SET archived_at = ? WHERE id = ?",
            ("2026-09-06T00:00:00+00:00", archived),
        )
        store._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (reference,),
        )
        store._conn.commit()

        seeded = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=lambda *_args, **_kwargs: self.fail("initial run only seeds"),
        )
        self.assertEqual(seeded, {"seeded": 2, "sent": []})
        self.assertEqual(
            set(json.loads(self.state.read_text(encoding="utf-8"))["seen_ids"]),
            {existing, security},
        )
        self.assertTrue(store.is_active_inbox_result(security))
        self.assertFalse(store.is_active_inbox_result(reference))
        self.assertFalse(store.is_active_inbox_result(archived))

        muted_general = record("muted-general", domain="general")
        muted = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            send=False,
            sender=lambda *_args, **_kwargs: self.fail("muted push must not send"),
        )
        self.assertEqual(muted, {"seeded": 1, "sent": []})
        self.assertIn(muted_general, json.loads(self.state.read_text())["seen_ids"])

        new_market = record("new-market")
        attempts = []
        sent = push_high_impact_decisions(
            store,
            config=self.config,
            state_path=self.state,
            sender=lambda *_args, **_kwargs: attempts.append(new_market) or 1,
        )
        self.assertEqual(attempts, [new_market])
        self.assertEqual([row["id"] for row in sent["sent"]], [new_market])

    def test_muted_push_marks_new_decisions_seen_so_unmuting_never_replays_them(self):
        # A muted per-Decision push must not become a backlog blast the day the knob is turned
        # back on.
        store = _Store([_row()])
        sends = []

        def sender(chat_id, text, *, bot_token):
            sends.append(text)
            return 1

        def run(send):
            return push_high_impact_decisions(store, config=self.config, state_path=self.state,
                                              sender=sender, send=send)

        self.assertEqual(run(True), {"seeded": 1, "sent": []})            # first activation seeds
        store.rows.insert(0, _row("inbox:muted"))
        self.assertEqual(run(False), {"seeded": 1, "sent": []})
        self.assertEqual(run(False), {"seeded": 0, "sent": []})
        store.rows.insert(0, _row("inbox:after-unmute"))
        unmuted = run(True)
        self.assertEqual([row["id"] for row in unmuted["sent"]], ["inbox:after-unmute"])
        self.assertEqual(len(sends), 1)

    def test_uncertain_write_ahead_id_is_not_sent_again(self):
        self.state.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "seen_ids": [],
                    "attempting_ids": ["inbox:high"],
                }
            ),
            encoding="utf-8",
        )
        result = push_high_impact_decisions(
            _Store([_row()]),
            config=self.config,
            state_path=self.state,
            sender=lambda *_args, **_kwargs: self.fail(
                "uncertain prior attempt must fail closed"
            ),
        )
        self.assertEqual(result, {"seeded": 0, "sent": []})

    def test_ledger_from_an_older_schema_is_refused_not_rewritten(self):
        older = {"schema_version": 1, "seen_ids": [], "decisions": [], "attempting_ids": []}
        self.state.write_text(json.dumps(older), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid schema"):
            push_high_impact_decisions(
                _Store([_row()]), config=self.config, state_path=self.state,
                sender=lambda *_args, **_kwargs: self.fail("must not send"),
            )
        self.assertEqual(json.loads(self.state.read_text(encoding="utf-8")), older)


class DiscordDecisionPushTests(unittest.TestCase):
    """Telegram off and ``DIGEST_WEBHOOK_URL`` set: Decisions go to that webhook, same ledger."""

    WEBHOOK = "https://discord.invalid/webhook"

    def setUp(self):
        self.state = Path(tempfile.mkdtemp()) / "high_impact_decisions.json"
        env = mock.patch.dict(os.environ, {"DIGEST_WEBHOOK_URL": self.WEBHOOK}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        posts = mock.patch("intel.delivery.urllib.request.urlopen")
        self.urlopen = posts.start()
        self.addCleanup(posts.stop)

    def payloads(self):
        return [json.loads(c.args[0].data) for c in self.urlopen.call_args_list]

    def test_new_decision_posts_once_split_under_the_limit_without_mentions(self):
        store = _Store([_row()])
        self.assertEqual(push_high_impact_decisions(store, state_path=self.state),
                         {"seeded": 1, "sent": []})
        self.urlopen.assert_not_called()
        store.rows.insert(0, _row(
            "inbox:new", decision_question="Q @everyone " + "q" * 990, title="t" * 500,
            body="b" * 1400, admission_reason="r" * 700,
            evidence=[{"source_url": "https://example.com/release"}]))
        self.urlopen.side_effect = OSError("offline")
        self.assertEqual(push_high_impact_decisions(store, state_path=self.state)["sent"], [])
        self.assertNotIn("inbox:new", json.loads(self.state.read_text())["seen_ids"])

        self.urlopen.reset_mock(side_effect=True)
        sent = push_high_impact_decisions(store, state_path=self.state)["sent"]
        self.assertEqual([row["id"] for row in sent], ["inbox:new"])
        payloads = self.payloads()
        self.assertGreater(len(payloads), 1)
        self.assertTrue(payloads[0]["content"].startswith("**DECISION**\n**Q @everyone"))
        self.assertIn("[↗](https://example.com/release)", payloads[-1]["content"])
        for payload in payloads:
            self.assertLessEqual(len(payload["content"]), 2000)
            self.assertEqual(payload["allowed_mentions"], {"parse": []})

        self.urlopen.reset_mock()
        self.assertEqual(push_high_impact_decisions(store, state_path=self.state)["sent"], [])
        self.urlopen.assert_not_called()

    def test_telegram_push_chat_takes_decisions_even_with_a_webhook_set(self):
        store = _Store([])
        push_high_impact_decisions(store, state_path=self.state)
        store.rows.append(_row())
        sender = mock.Mock(return_value=[1])
        sent = push_high_impact_decisions(
            store, config=TelegramConfig(bot_token="offline-token", chat_push="push-chat"),
            state_path=self.state, sender=sender)
        self.assertEqual(len(sent["sent"]), 1)
        sender.assert_called_once()
        self.urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
