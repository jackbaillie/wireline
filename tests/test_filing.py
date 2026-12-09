"""Structured filings: validation, Library destinations, local persistence and the at-most-once
flag alert (offline; nothing is written outside the store and the alert ledger)."""

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from intel import filing as fl
from intel.schema import IntelItem
from intel.vocabulary import VOCABULARY

CATEGORY = "AI & agents"


def filing_object(**changes):
    values = {
        "name": "Phishing URL dataset", "category": CATEGORY, "type": "Strategy",
        "what_it_is": "A public dataset of labelled phishing URLs.",
        "why_it_matters": "Fits a tracked research question.",
        "how_to_capitalise": "Compare it with the existing sample.",
        "investigation_notes": "Poster claims full venue coverage.", "confidence": "Claimed",
        "flag": False, "flag_reason": "",
    }
    values.update(changes)
    return values


def filing(**changes):
    return fl.Filing(**filing_object(**changes))


def item(native_id="1", url="https://x.com/alice/status/1"):
    return IntelItem(source="x-bookmark", source_kind="x_bookmark", native_id=native_id,
                     title="saved post", url=url, author="alice",
                     published_at=datetime(2026, 9, 5, 18, 30, tzinfo=timezone.utc))


class FakeStore:
    def __init__(self):
        self.items, self.research = [], []

    def upsert_item(self, saved):
        self.items.append(saved)

    def upsert_research(self, saved):
        self.research.append(saved)


class ParseFilingTests(unittest.TestCase):
    def test_happy_path_canonical_enums_and_retired_extends_ignored(self):
        self.assertEqual(fl.parse_filing(filing_object()), filing())
        parsed = fl.parse_filing(filing_object(category=" ai & AGENTS ", type=" strategy ",
                                               confidence="claimed", extends="Old row"))
        self.assertEqual((parsed.category, parsed.type, parsed.confidence),
                         ("AI & agents", "Strategy", "Claimed"))

    def test_invalid_objects_have_specific_errors(self):
        cases = [
            (None, "filing must be an object"),
            (filing_object(name=" "), "filing.name must not be empty"),
            (filing_object(category="Other"), "filing.category must be one of"),
            (filing_object(flag="yes"), "filing.flag is required and must be a boolean"),
            ({k: v for k, v in filing_object().items() if k != "type"}, "filing.type is required"),
        ]
        for value, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                fl.parse_filing(value)

    def test_category_alone_determines_destination(self):
        self.assertEqual(fl.filing_destination("Security"), "security")
        for category in ("AI & agents", "Software & infra", "Science"):
            self.assertEqual(fl.filing_destination(category), "technology")
        for category in ("Business & finance", "Worth remembering"):
            self.assertEqual(fl.filing_destination(category), "saved")
        shelves = {shelf.slug for shelf in VOCABULARY.library_shelves}
        self.assertTrue(all(fl.filing_destination(c) in shelves for c in fl.FILING_CATEGORIES))
        with self.assertRaisesRegex(ValueError, "filing.category must be one of"):
            fl.filing_destination("Other")


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / "alerts.json"
        self.env = {"FILING_ALERTS_STATE": str(self.state), "TELEGRAM_ENABLED": "1",
                    "TELEGRAM_BOT_TOKEN": "test-token", "TELEGRAM_CHAT_ID_PUSH": "push-chat"}

    def test_unflagged_filing_is_stored_locally_without_alert_or_ledger(self):
        store, saved = FakeStore(), item()
        with patch.dict(os.environ, self.env, clear=True), patch.object(fl, "send_message") as send:
            outcome = fl.file_save(store, saved, filing(), now="2026-09-06T00:00:00Z")
        self.assertTrue(outcome.ok)
        send.assert_not_called()
        self.assertFalse(self.state.exists())
        stored = store.items[-1].enrichment["filing"]
        self.assertEqual((stored["destination"], stored["filed_at"], stored["name"]),
                         ("technology", "2026-09-06T00:00:00+00:00", "Phishing URL dataset"))

    def test_invalid_filing_is_rejected_before_any_write(self):
        store = FakeStore()
        outcome = fl.file_save(store, item(), filing(category="Other"))
        self.assertFalse(outcome.ok)
        self.assertIn("invalid filing", outcome.error)
        self.assertEqual(store.items, [])

    def test_flag_sends_once_and_notify_false_suppresses(self):
        with patch.dict(os.environ, self.env, clear=True), \
             patch.object(fl, "send_message", return_value=1) as send:
            first = fl.file_save(FakeStore(), item(), filing(flag=True, flag_reason="Window closes today"))
            second = fl.file_save(FakeStore(), item(), filing(flag=True, flag_reason="Window closes today"))
            fl.file_save(FakeStore(), item("2", "https://x.com/alice/status/2"),
                         filing(flag=True, flag_reason="Urgent"), notify=False)
        self.assertTrue(first.telegram_sent)
        self.assertFalse(second.telegram_sent)
        self.assertEqual(second.notification_error, "")
        send.assert_called_once()
        message = send.call_args.args[1]
        self.assertIn("<b>Flagged save</b>: Phishing URL dataset", message)
        self.assertIn("https://x.com/alice/status/1", message)

    def test_unsent_attempt_stays_loud_instead_of_retrying(self):
        saved, store = item("unsent"), FakeStore()
        with patch.dict(os.environ, self.env, clear=True), \
             patch.object(fl, "send_message", return_value=0) as send:
            first = fl.file_save(store, saved, filing(flag=True, flag_reason="Material"), log=lambda _: None)
            again = fl.file_save(store, saved, filing(flag=True, flag_reason="Material"), log=lambda _: None)
        self.assertTrue(first.ok)
        self.assertIn("no message was sent", first.notification_error)
        self.assertEqual(again.notification_error, first.notification_error)
        send.assert_called_once()
        receipt = json.loads(self.state.read_text(encoding="utf-8"))[saved.id]
        self.assertEqual(receipt["notification_error"], first.notification_error)
        self.assertEqual(saved.enrichment["filing"]["notification_error"], first.notification_error)

    def test_send_exception_and_missing_config_are_separate_failures(self):
        with patch.dict(os.environ, self.env, clear=True), \
             patch.object(fl, "send_message", side_effect=RuntimeError("delivery down")):
            failed = fl.file_save(FakeStore(), item("x"), filing(flag=True, flag_reason="M"), log=lambda _: None)
        self.assertTrue(failed.ok)
        self.assertIn("delivery down", failed.notification_error)
        with patch.dict(os.environ, {"FILING_ALERTS_STATE": str(self.state), "TELEGRAM_ENABLED": "1"}, clear=True), \
             patch.object(fl, "send_message") as send:
            missing = fl.file_save(FakeStore(), item("y"), filing(flag=True, flag_reason="M"), log=lambda _: None)
        self.assertIn("TELEGRAM_BOT_TOKEN", missing.notification_error)
        send.assert_not_called()
        with patch.dict(os.environ, {"FILING_ALERTS_STATE": str(self.state)}, clear=True), \
             patch.object(fl, "send_message") as send:
            disabled = fl.file_save(FakeStore(), item("z"), filing(flag=True, flag_reason="M"))
        self.assertEqual(disabled.notification_error, "")
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
