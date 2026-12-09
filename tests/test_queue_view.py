"""Tests for the read-only queue view used by ``scripts/intel_queue.py``."""

import json
import unittest

from intel import queue_view as qv
from intel.schema import InboxResultDraft, IntelItem
from intel.store import ItemStore


def _item(store, native_id, *, kind="rss", tag="", title=None, summary="", text=""):
    item = IntelItem(
        source="rss",
        source_kind=kind,
        native_id=native_id,
        title=title or f"T{native_id}",
        url=f"https://x/{native_id}",
        summary=summary,
        text=text,
    )
    if tag:
        item.provenance["topic_tag"] = tag
    store.upsert_item(item)
    return item


def _result(store, item, *, category, domain, subject, title, body, destination=""):
    outcome = store.record_item_analysis(
        item_id=item.id,
        brief_md=f"Brief for {title}",
        drafts=[
            InboxResultDraft(
                category=category,
                domain=domain,
                subject_identity=subject,
                title=title,
                body=body,
                decision_question=f"Should we adopt {subject} for the current workflow?",
                admission_reason=f"{subject} is a concrete workflow improvement worth reviewing.",
                suggested_destination=destination,
            )
        ],
        brief_kind="source",
        source_intent="curated_feed",
    )
    return outcome["result_ids"][0]


class QueryResults(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        model = _item(
            self.store, "a", tag="detection-engineering", title="Adopt the Sigma rule linter"
        )
        self.model_id = _result(
            self.store,
            model,
            category="project_change",
            domain="security",
            subject="adopt-sigma-rule-linter",
            title="Adopt the Sigma rule linter",
            body="Wire the linter into the detection-rules CI job.",
            destination="detection-rules",
        )
        injection = _item(
            self.store, "b", tag="agent-security", title="Review the injected MCP server"
        )
        self.injection_id = _result(
            self.store,
            injection,
            category="learning",
            domain="security",
            subject="mcp-protocol-injection-risk",
            title="Review the injected MCP server",
            body="A stored injection changes the risk of the current agent setup.",
        )

    def tearDown(self):
        self.store.close()

    def test_state_filter(self):
        self.store.set_inbox_review_state(self.model_id, "seen")
        rows = qv.query_results(self.store, review_state="seen")
        self.assertEqual([row.title for row in rows], ["Adopt the Sigma rule linter"])
        self.assertTrue(all(row.state == "seen" for row in rows))

    def test_tag_destination_category_and_domain(self):
        self.assertEqual(
            [row.title for row in qv.query_results(self.store, tag="detection-engineering")],
            ["Adopt the Sigma rule linter"],
        )
        self.assertEqual(
            [row.title for row in qv.query_results(self.store, destination="detection-rules")],
            ["Adopt the Sigma rule linter"],
        )
        self.assertEqual(
            [row.title for row in qv.query_results(self.store, category="learning")],
            ["Review the injected MCP server"],
        )
        self.assertEqual(
            {row.title for row in qv.query_results(self.store, domain="security")},
            {"Adopt the Sigma rule linter", "Review the injected MCP server"},
        )

    def test_contains_searches_result_body(self):
        rows = qv.query_results(self.store, contains="stored injection")
        self.assertEqual([row.title for row in rows], ["Review the injected MCP server"])
        self.assertEqual(qv.query_results(self.store, contains="not-present"), [])

    def test_since_and_limit(self):
        self.assertEqual(len(qv.query_results(self.store, since="2000-01-01")), 2)
        self.assertEqual(qv.query_results(self.store, since="2999-01-01"), [])
        self.assertEqual(len(qv.query_results(self.store, limit=1)), 1)

    def test_row_shape_uses_result_and_primary_evidence(self):
        row = qv.query_results(self.store, tag="detection-engineering")[0]
        self.assertEqual(row.kind, "result")
        self.assertEqual(row.item_id, self.model_id)
        self.assertEqual(row.tag, "detection-engineering")
        self.assertEqual(row.project, "detection-rules")
        self.assertEqual(row.category, "project_change")
        self.assertEqual(row.why, "Wire the linter into the detection-rules CI job.")
        self.assertEqual(row.url, "https://x/a")
        self.assertEqual(row.evidence, ["https://x/a"])


class QueryReference(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.kept = _item(
            self.store,
            "c",
            kind="x_bookmark",
            tag="prompt-injection",
            title="UGC Ask Studio",
            summary="stored injection via UGC",
        )
        self.other = _item(
            self.store, "d", kind="rss", tag="observability", title="Log retention costs"
        )
        self.store.mark_reference(self.kept.id, note="UGC injection pattern")
        self.store.mark_reference(self.other.id)

    def tearDown(self):
        self.store.close()

    def test_lists_and_filters_kept_items(self):
        self.assertEqual(
            {row.item_id for row in qv.query_reference(self.store)},
            {self.kept.id, self.other.id},
        )
        self.assertEqual(
            [
                row.item_id
                for row in qv.query_reference(self.store, tag="prompt-injection")
            ],
            [self.kept.id],
        )
        self.assertEqual(
            [row.item_id for row in qv.query_reference(self.store, kind="x_bookmark")],
            [self.kept.id],
        )

    def test_contains_and_note(self):
        rows = qv.query_reference(self.store, contains="ugc")
        self.assertEqual([row.item_id for row in rows], [self.kept.id])
        self.assertEqual(rows[0].why, "UGC injection pattern")
        self.assertEqual(rows[0].state, "reference")


class Rendering(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        item = _item(
            self.store, "a", tag="detection-engineering", title="Adopt the Sigma rule linter"
        )
        _result(
            self.store,
            item,
            category="project_change",
            domain="security",
            subject="adopt-sigma-rule-linter",
            title="Adopt the Sigma rule linter",
            body="Wire the linter into the detection-rules CI job.",
            destination="detection-rules",
        )

    def tearDown(self):
        self.store.close()

    def test_render_md(self):
        output = qv.render_md(qv.query_results(self.store))
        self.assertIn("### Adopt the Sigma rule linter", output)
        self.assertIn("`detection-engineering`", output)
        self.assertIn("[new]", output)
        self.assertIn("Wire the linter into the detection-rules CI job.", output)
        self.assertIn("- https://x/a", output)

    def test_render_md_empty(self):
        self.assertEqual(qv.render_md([]).strip(), "_No matching items._")

    def test_render_json(self):
        parsed = json.loads(qv.render_json(qv.query_results(self.store)))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["kind"], "result")
        self.assertEqual(parsed[0]["tag"], "detection-engineering")
        self.assertEqual(parsed[0]["project"], "detection-rules")
        self.assertEqual(parsed[0]["evidence"], ["https://x/a"])


if __name__ == "__main__":
    unittest.main()
