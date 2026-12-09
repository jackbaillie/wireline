"""Focus registry, area assignment, saves and durable classification regression tests."""

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from intel.focus import (
    assign_by_rules,
    describe,
    focus_notebook,
    focus_notebook_counts,
    item_focus_areas,
    load_focus_registry,
    parse_focus_areas,
)
from intel.schema import IntelItem
from intel.store import ItemStore


NOW = datetime(2026, 10, 17, 12, tzinfo=timezone.utc)


def registry_data():
    """Deliberately independent of the operator's gitignored focus registry."""
    return {
        "areas": [
            {
                "key": "detection-tuning",
                "title": "Detection rule tuning",
                "summary": "Find useful detection tuning methods.",
                "questions": ["Which methods cut false positives in detection rules?"],
                "match": {
                    "topic_tags": ["World_News"],
                    "save_tags": ["worth-remembering"],
                },
            },
            {
                "key": "ai-bug-finding",
                "title": "AI bug finding",
                "questions": ["Which AI techniques find real vulnerabilities?"],
                "match": {
                    "topic_tags": ["ai-security"],
                    "save_tags": ["ai-security"],
                    "title_terms": ["ai", "llm", "agent", "fuzzing", "audit",
                                    "benchmark", "static analysis", "code review",
                                    "symbolic execution", "bug finding"],
                },
            },
            {
                "key": "kestrel-deployments",
                "title": "Kestrel deployments",
                "questions": ["How are people deploying Kestrel?"],
                "match": {
                    "topic_tags": ["ai"],
                    "save_tags": ["ai"],
                    "domains": ["ai"],
                    "title_terms": ["kestrel"],
                },
            },
        ]
    }


def make_item(native_id, **overrides):
    fields = {
        "source": "rss",
        "source_kind": "rss",
        "native_id": native_id,
        "title": f"Source {native_id}",
        "url": f"https://example.test/{native_id}",
        "provenance": {"topic_tag": "world-news"},
    }
    fields.update(overrides)
    return IntelItem(**fields)


class FocusRegistryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "focus.json"

    def load(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return load_focus_registry(self.path)

    def test_missing_and_empty_registry(self):
        self.assertEqual(load_focus_registry(self.path).areas, ())
        self.assertEqual(self.load({"areas": []}).keys, ())

    def test_bad_slug_and_duplicate_are_errors(self):
        for slug in ("Bad-Slug", "two words", "bad_slug", "", "-leading"):
            with self.subTest(slug=slug):
                data = registry_data()
                data["areas"][0]["key"] = slug
                with self.assertRaisesRegex(ValueError, "lowercase slug"):
                    self.load(data)
        data = registry_data()
        data["areas"].append(data["areas"][0].copy())
        with self.assertRaisesRegex(ValueError, "duplicate area key"):
            self.load(data)

    def test_label_is_optional_and_short_single_line(self):
        data = registry_data()
        data["areas"][0]["label"] = " SEO "
        registry = self.load(data)
        self.assertEqual([area.label for area in registry.areas], ["SEO", "", ""])
        for bad in ("", "   ", "Thirteen chars", "X\nY", 7, None):
            with self.subTest(bad=bad):
                data["areas"][0]["label"] = bad
                with self.assertRaisesRegex(ValueError, "`label`"):
                    self.load(data)

    def test_rules_normalize_topic_and_use_explicit_save_tags(self):
        registry = self.load(registry_data())
        self.assertEqual(
            registry.areas[0].match.topic_tags, frozenset({"world-news"})
        )
        item = make_item("normalized", provenance={"topic_tag": " World__News "})
        self.assertEqual(assign_by_rules(item, registry), ("detection-tuning",))
        item.provenance = {}
        item.tags = ["worth-remembering"]
        self.assertEqual(assign_by_rules(item, registry), ())
        self.assertEqual(
            assign_by_rules(item, registry, save_tags=["WORTH-REMEMBERING"]),
            ("detection-tuning",),
        )

    def test_shipped_observability_area_matches_observability_only(self):
        example = Path(__file__).resolve().parents[1] / "configs/focus.example.json"
        registry = load_focus_registry(example)
        area = next(area for area in registry.areas if area.key == "observability")
        self.assertEqual(area.match.topic_tags, frozenset({"observability"}))
        linter = make_item(
            "rule-linter", title="Sigma rule linter",
            provenance={"topic_tag": "detection-engineering"},
        )
        self.assertNotIn("observability", assign_by_rules(linter, registry))

    def test_named_deployment_area_requires_its_title_term(self):
        registry = self.load(registry_data())
        for title, expected in (
            ("Deploy a generic agent service", ()),
            ("Kestrel deployment on a small server", ("kestrel-deployments",)),
            ("Deploy KESTREL with a private gateway", ("kestrel-deployments",)),
            ("Deploy KestrelLike services", ()),
        ):
            with self.subTest(title=title):
                item = make_item("agent", title=title, provenance={"topic_tag": "ai"})
                self.assertEqual(
                    assign_by_rules(item, registry, save_tags=["ai"], domain="ai"),
                    expected,
                )

    def test_domains_assign_only_the_areas_that_list_them(self):
        registry = self.load(registry_data())
        for domain in ("finance", "security", "general"):
            with self.subTest(domain=domain):
                self.assertEqual(assign_by_rules(None, registry, domain=domain), ())
        data = registry_data()
        data["areas"][0]["match"]["domains"] = ["security"]
        self.assertEqual(
            assign_by_rules(None, self.load(data), domain="security"), ("detection-tuning",)
        )

    def test_model_keys_are_known_normalized_and_unique(self):
        registry = self.load(registry_data())
        self.assertEqual(
            parse_focus_areas([" DETECTION-TUNING ", "unknown", "detection-tuning", None], registry),
            ("detection-tuning",),
        )
        self.assertEqual(parse_focus_areas("detection-tuning", registry), ())

    def test_title_terms_are_literal_and_validate(self):
        data = registry_data()
        data["areas"][0]["match"]["title_terms"] = [
            "Skerry", "Sigmaforge", "detection rule", "detection rules"
        ]
        registry = self.load(data)
        for title, matches in (
            ("Detection engineering hiring trends", False),
            ("Alert fatigue and triage", False),
            ("Skerry query performance", True),
            ("Sigmaforge release notes", True),
            ("Detection-rule coverage", True),
            ("Detection rules backlog", True),
            ("SkerryLike launch", False),
        ):
            with self.subTest(title=title):
                item = make_item("pm", title=title)
                self.assertEqual(bool(assign_by_rules(item, registry)), matches)
        for bad in ("ai", [""], [3]):
            data["areas"][0]["match"]["title_terms"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(data)


class FocusStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        path = self.directory / "focus.json"
        path.write_text(json.dumps(registry_data()), encoding="utf-8")
        self.registry = load_focus_registry(path)
        self.store = ItemStore(self.directory / "items.sqlite3")
        self.addCleanup(self.store.close)
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(os.environ, {"X_LIST_IDS": ""}).start()

    def ids(self, key, section, **kwargs):
        return [e.id for e in focus_notebook(self.store, self.registry, key, section, **kwargs).entries]

    def test_title_gate_agrees_across_saves_and_assignment(self):
        data = registry_data()
        data["areas"][1]["match"]["save_tags"] = ["security"]
        registry_path = self.directory / "gated.json"
        registry_path.write_text(json.dumps(data), encoding="utf-8")
        registry = load_focus_registry(registry_path)
        accepted = set()
        samples = (
            ("Vendor customer data breach", False),
            ("Malicious npm package found", False),
            ("Stolen chain funds recovered", False),
            ("CMS remote code execution CVE", False),
            ("Chain exploit drains tokens", False),
            ("AI-assisted vulnerability discovery", True),
            ("Static-analysis methodology", True),
            ("Fuzzing benchmark results", True),
        )
        for index, (title, expected) in enumerate(samples):
            item = make_item(
                f"title-gate-{index}", title=title, source_kind="x_bookmark",
                provenance={"topic_tag": "ai-security"},
            )
            self.store.upsert_item(item)
            self.store.set_item_tags(item.id, ["security"])
            self.store.record_item_analysis(
                item.id, "Source context", [], brief_kind="save",
                source_intent="curated_feed", no_result_reason="Reference only.",
            )
            with self.subTest(title=title):
                self.assertEqual(bool(item_focus_areas(self.store, item, registry)), expected)
                self.assertEqual(
                    bool(assign_by_rules(item, registry, save_tags=["security"])), expected
                )
            if expected:
                accepted.add(item.id)
        saves = focus_notebook(self.store, registry, "ai-bug-finding", "saves").entries
        self.assertEqual({entry.id for entry in saves}, accepted)

    def record(self, item, *, days=0, drafts=(), **kwargs):
        self.store.upsert_item(item)
        with mock.patch("intel.store.utcnow", return_value=NOW - timedelta(days=days)):
            return self.store.record_item_analysis(
                item.id,
                f"Brief for **{item.title}**.",
                drafts,
                brief_kind="brief",
                source_intent="curated_feed",
                no_result_reason="Useful context, but no separate decision." if not drafts else "",
                **kwargs,
            )

    def test_describe_opens_with_prose_not_markdown(self):
        brief = (
            "# Graph engineering\n\n```python\nprint('not prose')\n```\n\n---\n\n"
            "**Summary** — Jane Example's [article](https://example.test/a) explains "
            "`graph engineering`. Two related posts add claims. A third sentence is left out.\n\n"
            "### Later heading\n\nBody text."
        )
        self.assertEqual(
            describe(brief),
            "Jane Example's article explains graph engineering. Two related posts add claims.",
        )
        self.assertEqual(describe("## Only a heading\n\n- First point is prose.\n- Second."),
                         "First point is prose. Second.")
        long = describe("word " * 200)
        self.assertLessEqual(len(long), 300)
        self.assertTrue(long.endswith("…"))
        two = describe(("A" * 200) + ". " + ("B" * 150) + ".")
        self.assertEqual(two, ("A" * 200) + ".")
        self.assertEqual(describe(""), "")
        self.assertEqual(describe("# Heading\n\n```\ncode\n```"), "")

    def test_notebook_pages_searches_and_describes_every_save(self):
        for n in range(120):
            item = make_item(f"save-{n:03}", source_kind="x_bookmark", title=f"Saved detection note {n}")
            self.record(item, focus_areas=("detection-tuning",))
            with self.store._tx() as conn:
                conn.execute("UPDATE items SET first_seen_at=? WHERE id=?",
                             ((NOW - timedelta(days=n)).isoformat(), item.id))
                if n == 7:
                    conn.execute("UPDATE briefs SET brief_md=? WHERE item_id=?",
                                 ("## Setup\n\nA Skerry rule dataset by @alice.", item.id))
        raw = make_item("raw-save", source_kind="youtube_save", title="Unanalysed save",
                        text="A raw article about alert triage disputes.")
        self.store.upsert_item(raw)
        kept = make_item("kept-feed", title="Kept feed item")
        self.record(kept)
        self.store.keep(kept.id, "keep")
        unsorted = make_item("unsorted-save", source_kind="x_bookmark", provenance={"topic_tag": "x"})
        self.record(unsorted, focus_areas=())

        first = focus_notebook(self.store, self.registry, "detection-tuning", "saves")
        self.assertEqual((first.total, first.page, first.pages, len(first.entries)), (122, 1, 3, 50))
        third = focus_notebook(self.store, self.registry, "detection-tuning", "saves", page=3)
        self.assertEqual(len(third.entries), 22)
        past = focus_notebook(self.store, self.registry, "detection-tuning", "saves", page=99)
        self.assertEqual((past.page, [e.id for e in past.entries]), (3, [e.id for e in third.entries]))
        everything = [e.id for p in (1, 2, 3) for e in
                      focus_notebook(self.store, self.registry, "detection-tuning", "saves", page=p).entries]
        self.assertEqual(len(set(everything)), 122)
        self.assertNotIn(unsorted.id, everything)

        by_brief = focus_notebook(self.store, self.registry, "detection-tuning", "saves",
                                  query="DATASET  @Alice").entries
        self.assertEqual([e.title for e in by_brief], ["Saved detection note 7"])
        self.assertEqual(by_brief[0].description, "A Skerry rule dataset by @alice.")
        self.assertEqual(by_brief[0].origin, "X bookmark")
        self.assertEqual(self.ids("detection-tuning", "saves", query="unanalysed"), [raw.id])
        self.assertEqual(self.ids("detection-tuning", "saves", query="nonexistent"), [])

        entries = {e.id: e for e in first.entries}
        kept_entry = next(e for e in focus_notebook(
            self.store, self.registry, "detection-tuning", "saves", query="kept feed").entries)
        self.assertIn("kind=kept", kept_entry.link)
        self.assertEqual(kept_entry.origin, "Kept · RSS")
        raw_entry = entries[raw.id]
        self.assertEqual(raw_entry.description, "A raw article about alert triage disputes.")
        self.assertIn("kind=all", raw_entry.link)

        counts = focus_notebook_counts(self.store, self.registry)
        self.assertEqual(counts["saves"]["detection-tuning"], 122)
        self.assertEqual(counts["unsorted"], 1)

    def test_saved_story_is_one_row_with_its_member_count(self):
        primary = make_item("story-primary", source_kind="x_bookmark")
        self.record(primary, focus_areas=("detection-tuning",))
        for n in range(2):
            member = make_item(f"story-member-{n}", source_kind="x_bookmark")
            self.store.upsert_item(member)
            self.store.fold_story_member(member.id, primary.id)
        page = focus_notebook(self.store, self.registry, "detection-tuning", "saves")
        self.assertEqual([(e.id, e.story_members) for e in page.entries], [(primary.id, 2)])
        self.assertEqual(focus_notebook_counts(self.store, self.registry)["saves"]["detection-tuning"], 1)

    def test_staging_materialization_preserves_assignment_presence(self):
        for index, assignment in enumerate((None, [], ("detection-tuning",))):
            with self.subTest(assignment=assignment):
                item = make_item(f"staged-{index}")
                self.store.upsert_item(item)
                self.store.stage_item_analysis(
                    item.id,
                    "focus-batch",
                    index,
                    "Staged brief",
                    [],
                    brief_kind="brief",
                    source_intent="curated_feed",
                    no_result_reason="Context only.",
                    focus_areas=assignment,
                )
                self.assertIsNone(self.store.get_item_focus_areas(item.id))
                pending = self.store.list_pending_item_analyses()
                self.assertEqual(len(pending), 1)
                expected = None if assignment is None else list(assignment)
                self.assertEqual(pending[0]["focus_areas"], expected)
                payload = json.loads(pending[0]["outcome_payload"])
                self.assertEqual(payload["focus_classified"], assignment is not None)
                self.assertIsNotNone(self.store.materialize_pending_item_analysis(item.id))
                self.assertEqual(self.store.get_item_focus_areas(item.id), expected)
                self.assertEqual(
                    item_focus_areas(self.store, item, self.registry),
                    () if assignment == [] else ("detection-tuning",),
                )
                self.assertEqual(self.store.list_pending_item_analyses(), [])

    def test_story_fold_copies_assignment_and_presence(self):
        for index, assignment in enumerate((None, [], ("detection-tuning",))):
            with self.subTest(assignment=assignment):
                primary = make_item(f"primary-{index}", source_kind="x_bookmark")
                member = make_item(f"member-{index}", source_kind="x_bookmark")
                self.record(primary, focus_areas=assignment)
                self.store.upsert_item(member)
                self.store.fold_story_member(member.id, primary.id)
                self.assertEqual(
                    self.store.get_item_focus_areas(member.id),
                    None if assignment is None else list(assignment),
                )
                self.assertEqual(
                    item_focus_areas(self.store, member, self.registry),
                    () if assignment == [] else ("detection-tuning",),
                )
                self.assertEqual(self.store.story_folds()[member.id], primary.id)


if __name__ == "__main__":
    unittest.main()
