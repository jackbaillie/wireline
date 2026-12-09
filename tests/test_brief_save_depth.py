"""Focused prompt-contract tests for deliberate-save depth triage."""

import os
import unittest
from unittest import mock

from intel import brief_engine as hb
from intel.schema import IntelItem


def _item(kind: str, text: str = "saved material") -> IntelItem:
    return IntelItem(
        source="test",
        source_kind=kind,
        native_id=f"test:{kind}",
        title="Saved item",
        url="https://example.test/item",
        text=text,
    )


class SaveDepthPromptTests(unittest.TestCase):
    def test_every_save_kind_gets_triage_and_save_intent_instructions(self):
        for kind in hb.SAVE_KINDS:
            with self.subTest(kind=kind):
                with mock.patch.dict(os.environ, {}, clear=True):
                    body = hb.build_task_body(
                        _item(kind), projects=["wireline"], descriptions={}
                    )
                self.assertIn("SAVE DEPTH TRIAGE", body)
                self.assertIn("ONE-LINER is a NARROW escape hatch", body)
                self.assertIn("PLAINLY a joke/meme/trivial simple share", body)
                self.assertIn("FULL DEPTH is the DEFAULT", body)
                self.assertIn("When in doubt", body)
                self.assertIn("SAVE INTENT", body)
                self.assertIn("infer WHY the operator bookmarked this", body)
                self.assertIn("Likely save intent:", body)
                self.assertIn("Routing is normally manual:", body)
                self.assertIn('"suggested_destination":', body)

    def test_non_save_gets_neither_save_only_instruction(self):
        body = hb.build_task_body(_item("rss"), projects=["wireline"], descriptions={})
        self.assertNotIn("SAVE DEPTH TRIAGE", body)
        self.assertNotIn("SAVE INTENT", body)
        self.assertNotIn("Likely save intent:", body)

    def test_byte_clamp_preserves_both_instructions_and_json_tail(self):
        # The forced limit must sit above the mandatory instruction floor (~17.4KB since the
        # house-voice block landed) and far below the unclamped prompt (~107KB here), or the
        # clamp has nothing it is allowed to shrink. Live default is DEFAULT_PROMPT_MAX_BYTES.
        with mock.patch.dict(os.environ, {"BRIEF_PROMPT_MAX_BYTES": "24000"}):
            body = hb.build_task_body(
                _item("x_bookmark", "漢" * 30000),
                projects=["wireline"],
                descriptions={},
            )

        self.assertLessEqual(len(body.encode("utf-8")), 24000)
        self.assertIn("[TRUNCATED save content", body)
        self.assertIn("SAVE DEPTH TRIAGE", body)
        self.assertIn("SAVE INTENT", body)
        self.assertIn('"results"', body)
        self.assertTrue(body.rstrip().endswith("brief."))


if __name__ == "__main__":
    unittest.main()
