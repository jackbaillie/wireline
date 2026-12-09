"""Focused tests for the read-only intel MCP/query surface.

PYTHONPATH=src python3 -m unittest tests.test_intel_mcp
"""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from intel.mcp_server import (
    TOOL_SCHEMAS,
    IntelKnowledgeStore,
    StdioMCPServer,
    call_tool,
    read_resource,
)
from intel.library_sync import sync_wiki
from intel.schema import InboxResultDraft, IntelItem
from intel.store import ItemStore


class IntelMCPFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "intel.sqlite3"

        writer = ItemStore(self.db_path)
        saved = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id="demo-paper-cranes",
            title="Paper cranes sort library returns by color",
            url="https://social.example.test/example_author/status/demo-paper-cranes",
            author="@example_author",
            text=(
                "In the fictional library, the paper cranes stamp due dates "
                "on every returned storybook."
            ),
            summary="Example bookmark about paper cranes working at a library.",
            tags=["agents-workflows"],
            scores={"relevance_to_me": 9.0},
        )
        saved.provenance["topic_tag"] = "agents-workflows"
        saved.enrichment["linked_articles"] = [
            {
                "title": "Training paper cranes for the library desk",
                "url": "https://read.example.test/cranes-training",
                "summary": "An illustrated guide to paper-crane librarians.",
                "text": (
                    "Linked article body: The fictional cranes practice shelving picture books. "
                    "This example includes the article-only-vector phrase for MCP retrieval."
                ),
            }
        ]
        writer.upsert_item(saved)
        writer.record_item_analysis(
            item_id=saved.id,
            brief_md=(
                "Brief: brief-only-pipeline-term — let the paper cranes handle the return desk "
                "during the fictional library's Saturday shift."
            ),
            drafts=[
                InboxResultDraft(
                    category="method",
                    domain="finance",
                    importance="high",
                    subject_identity="demo-library-return-desk",
                    title="Assign paper cranes to the return desk",
                    body=(
                        "analysis-only-result-term: use paper cranes to process returns. "
                        "rationale-only-savings-term: this frees the cardboard owls to shelve books."
                    ),
                    decision_question=(
                        "Should Studio assign paper cranes to the return desk "
                        "(decision-only-routing-vector)?"
                    ),
                    admission_reason=(
                        "admission-only-review-vector: the example library needs a desk staffing decision."
                    ),
                    suggested_destination="studio",
                    route_mode="auto_candidate",
                )
            ],
            brief_kind="save",
            source_intent="saved_by_operator",
        )

        decoy = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="cache-note",
            title="Cache eviction tradeoffs",
            url="https://blog.example/cache",
            text="A caching note about an example eviction-policy gap.",
            scores={"relevance_to_me": 5.0},
        )
        writer.upsert_item(decoy)
        off_topic_result_id = writer.record_item_analysis(
            decoy.id,
            "Brief: generic infrastructure observation.",
            drafts=[
                InboxResultDraft(
                    category="method",
                    domain="ai",
                    importance="high",
                    subject_identity="generic-agent-infrastructure",
                    title="Adopt generic agent infrastructure",
                    body="A generic infrastructure note.",
                    decision_question="Should the coding workflow adopt this agent infrastructure?",
                    admission_reason="The source describes a concrete generic coding workflow choice.",
                )
            ],
            brief_kind="brief",
            source_intent="generic_feed",
        )["result_ids"][0]

        triple = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="triple-token-item",
            title="Union limit marker item tripletoken77",
            url="https://feeds.example/triple",
            text="An RSS item carrying the tripletoken77 union-limit marker for search_items tests.",
            scores={"relevance_to_me": 3.0},
        )
        writer.upsert_item(triple)
        writer.close()

        self.item_id = saved.id
        self.rss_item_id = triple.id
        self.off_topic_result_id = off_topic_result_id
        self.ro = IntelKnowledgeStore(self.db_path, read_only=True)
        self.addCleanup(self.ro.close)

    def test_search_bookmarks_finds_saved_item_from_title_and_text(self):
        cases = [
            ("sort library returns by color", "title"),
            ("stamp due dates", "item_text"),
        ]
        for query, reason_label in cases:
            with self.subTest(query=query):
                hits = self.ro.search_bookmarks(query, limit=5)
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0]["item_id"], self.item_id)
                self.assertEqual(hits[0]["source_kind"], "x_bookmark")
                self.assertTrue(
                    any(reason_label in why for why in hits[0]["why"]), hits[0]["why"]
                )

    def test_mcp_tools_call_wraps_list_results_as_structured_content_object(self):
        response = StdioMCPServer(self.ro)._dispatch(
            "tools/call",
            {
                "name": "search_bookmarks",
                "arguments": {"query": "sort library returns by color", "limit": 3},
            },
        )

        self.assertIsInstance(response["structuredContent"], dict)
        self.assertIn("result", response["structuredContent"])
        self.assertIsInstance(response["structuredContent"]["result"], list)
        self.assertEqual(
            response["structuredContent"]["result"][0]["item_id"], self.item_id
        )

    def test_mcp_tools_call_keeps_dict_results_as_structured_content_object(self):
        response = StdioMCPServer(self.ro)._dispatch(
            "tools/call",
            {
                "name": "get_item_text",
                "arguments": {"item_id": self.item_id, "max_chars": 500},
            },
        )

        self.assertIsInstance(response["structuredContent"], dict)
        self.assertEqual(response["structuredContent"]["item_id"], self.item_id)
        self.assertIn("content", response)

    def test_mcp_active_archive_and_recent_resource_share_cross_domain_membership(self):
        current = self.ro.list_inbox_results(scope="current")
        archive = self.ro.list_inbox_results(scope="archive")
        audit = self.ro.list_inbox_results(scope="all")
        recent = read_resource(self.ro, "intel://inbox/recent")

        self.assertEqual(len(current), 2)
        self.assertTrue(all(row["is_active"] for row in current))
        self.assertTrue(all(row["scope"] == "current" for row in current))
        self.assertIn(self.off_topic_result_id, {row["result_id"] for row in current})
        self.assertEqual(archive, [])
        self.assertEqual(
            {row["result_id"] for row in audit},
            {row["result_id"] for row in current},
        )
        self.assertEqual(
            [row["result_id"] for row in recent],
            [row["result_id"] for row in current],
        )

    def test_mcp_excludes_archived_and_reference_results_across_domains(self):
        writer = ItemStore(self.db_path)
        try:
            for assignments in (
                "archived_at = '2026-10-17T00:00:00+00:00'",
                "archived_at = NULL, inbox_admission = 'reference'",
            ):
                with self.subTest(assignments=assignments):
                    writer._conn.execute(
                        f"UPDATE inbox_results SET {assignments} WHERE id = ?",
                        (self.off_topic_result_id,),
                    )
                    writer._conn.commit()
                    self.assertNotIn(
                        self.off_topic_result_id,
                        {row["result_id"] for row in self.ro.list_inbox_results(scope="current")},
                    )
                    [row] = self.ro.list_inbox_results(scope="archive")
                    self.assertEqual(row["result_id"], self.off_topic_result_id)
                    self.assertFalse(row["is_active"])
        finally:
            writer.close()

    def test_inbox_result_tool_and_item_link_round_trip(self):
        rows = call_tool(
            self.ro,
            "list_inbox_results",
            {
                "scope": "current",
                "query": "analysis-only-result-term",
            },
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["scope"], "current")
        self.assertEqual(rows[0]["evidence_count"], 1)
        self.assertEqual(rows[0]["importance"], "high")
        self.assertEqual(
            rows[0]["decision_question"],
            "Should Studio assign paper cranes to the return desk "
            "(decision-only-routing-vector)?",
        )
        self.assertEqual(rows[0]["inbox_admission"], "decision")
        self.assertIn("admission-only-review-vector", rows[0]["admission_reason"])
        self.assertEqual(
            (rows[0]["suggested_destination"], rows[0]["route_mode"]),
            ("studio", "auto_candidate"),
        )
        admission_rows = self.ro.list_inbox_results(
            scope="current", query="admission-only-review-vector"
        )
        self.assertEqual(
            [row["result_id"] for row in admission_rows], [rows[0]["result_id"]]
        )

        item = self.ro.get_item(self.item_id)
        self.assertEqual(len(item["inbox_results"]), 1)
        self.assertEqual(item["inbox_results"][0]["result_id"], rows[0]["result_id"])
        self.assertEqual(item["inbox_results"][0]["importance"], "high")

    def test_reference_results_leave_current_list_but_item_history_stays_readable(
        self,
    ):
        [result] = self.ro.list_inbox_results(
            scope="current", query="analysis-only-result-term"
        )
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (result["result_id"],),
        )
        conn.commit()

        self.assertEqual(
            [row["result_id"] for row in self.ro.list_inbox_results(scope="current")],
            [self.off_topic_result_id],
        )
        self.assertEqual(
            {row["result_id"] for row in self.ro.list_inbox_results(scope="all")},
            {result["result_id"], self.off_topic_result_id},
        )
        item = self.ro.get_item(self.item_id)
        self.assertEqual(
            [
                (row["result_id"], row["inbox_admission"])
                for row in item["inbox_results"]
            ],
            [(result["result_id"], "reference")],
        )

    def test_search_items_matches_linked_article_body_text(self):
        hits = self.ro.search_items("article-only-vector", limit=5)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["item_id"], self.item_id)
        self.assertIn("article-only-vector", hits[0]["match_snippet"])
        self.assertTrue(
            any("linked_article_text" in why for why in hits[0]["why"]), hits[0]["why"]
        )

    def test_search_items_includes_briefs_and_inbox_results(self):
        cases = [
            ("brief-only-pipeline-term", "brief"),
            ("analysis-only-result-term", "inbox_result"),
            ("rationale-only-savings-term", "inbox_result"),
            ("decision-only-routing-vector", "inbox_result"),
            ("admission-only-review-vector", "inbox_result"),
        ]
        for query, reason_label in cases:
            with self.subTest(query=query):
                hits = self.ro.search_items(query, limit=5)
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0]["item_id"], self.item_id)
                self.assertTrue(
                    any(reason_label in why for why in hits[0]["why"]), hits[0]["why"]
                )

    def test_search_items_matches_reference_note_alone(self):
        self.assertEqual(self.ro.search_items("quokkazebra41", limit=5), [])
        writer = ItemStore(self.db_path)
        try:
            self.assertTrue(
                writer.mark_reference(self.item_id, note="quokkazebra41")
            )
        finally:
            writer.close()
        hits = self.ro.search_items("quokkazebra41", limit=5)
        self.assertEqual([hit["item_id"] for hit in hits], [self.item_id])
        self.assertTrue(
            any("reference_note" in why for why in hits[0]["why"]), hits[0]["why"]
        )

    def test_get_item_text_includes_linked_articles_and_respects_max_chars(self):
        full = self.ro.get_item_text(
            self.item_id, include_articles=True, max_chars=10_000
        )
        self.assertFalse(full["truncated"])
        self.assertIn("article-only-vector", full["text"])
        self.assertTrue(
            any(section["kind"] == "linked_article" for section in full["sections"])
        )
        self.assertEqual(full["chars_returned"], len(full["text"]))

        truncated = self.ro.get_item_text(
            self.item_id, include_articles=True, max_chars=120
        )
        self.assertTrue(truncated["truncated"])
        self.assertLessEqual(len(truncated["text"]), 120)
        self.assertEqual(truncated["chars_returned"], len(truncated["text"]))

    def test_read_only_query_store_rejects_writes_to_fixture(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.ro.conn.execute(
                "UPDATE items SET title = ? WHERE id = ?", ("mutated", self.item_id)
            )
        self.assertEqual(
            self.ro.get_item(self.item_id)["title"],
            "Paper cranes sort library returns by color",
        )

    def test_get_item_and_text_unknown_ids_still_raise_key_error(self):
        with self.assertRaises(KeyError):
            self.ro.get_item("missing:does-not-exist")
        with self.assertRaises(KeyError):
            self.ro.get_item_text("missing:does-not-exist")

    def test_list_recent_bookmarks_scoped_to_bookmarks(self):
        hits = self.ro.list_recent_bookmarks(limit=10)
        ids = [h.get("item_id") or h.get("id") for h in hits]
        self.assertIn(self.item_id, ids)
        self.assertNotIn(self.rss_item_id, ids)  # excluded by source_kind

    def test_get_item_and_text_still_resolve_a_normal_item(self):
        doc = self.ro.get_item(self.item_id)
        self.assertEqual(doc["item_id"], self.item_id)
        text = self.ro.get_item_text(self.item_id)
        self.assertIn("stamp due dates", text["text"])


class IntelMCPCollectionTests(unittest.TestCase):
    """The MCP read surface over thematic collections (shelves)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        db_path = Path(self.tmp.name) / "intel.sqlite3"

        writer = ItemStore(db_path)
        self.tool = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="collections-tool",
            title="A fuzzing harness generator",
            url="https://tools.example/fuzzgen",
            text="Generates fuzzing harnesses from headers.",
            summary="Harness generator.",
            scores={"relevance_to_me": 8.0},
        )
        self.study = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="collections-study",
            title="Postmortem: the 40-minute outage",
            url="https://eng.example/postmortem",
            text="What broke, in order, with numbers.",
            scores={"relevance_to_me": 7.0},
        )
        self.dropped = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="collections-dropped",
            title="Removed from the shelf",
            url="https://example.test/dropped",
            scores={"relevance_to_me": 7.0},
        )
        for item in (self.tool, self.study, self.dropped):
            writer.upsert_item(item)
        writer.assign_collection(self.tool.id, "ai", note="rule=topic-tag:ai")
        writer.assign_collection(self.study.id, "finance", note="rule=topic-tag:markets")
        writer.assign_collection(self.dropped.id, "ai")
        writer.remove_collection(self.dropped.id, "ai")
        writer.close()

        self.ro = IntelKnowledgeStore(db_path, read_only=True)
        self.addCleanup(self.ro.close)

    def test_list_collections_reports_slug_title_and_live_count(self):
        by_slug = {c["slug"]: c for c in self.ro.list_collections()}
        self.assertEqual(set(by_slug), {"ai", "finance"})
        self.assertEqual(by_slug["ai"]["count"], 1)  # the removed item is not counted
        self.assertEqual(by_slug["ai"]["title"], "AI")
        self.assertEqual(by_slug["finance"]["title"], "Finance")
        self.assertTrue(by_slug["finance"]["latest"])

    def test_list_collection_items_returns_members_with_their_note(self):
        hits = self.ro.list_collection_items("ai")
        self.assertEqual([h["item_id"] for h in hits], [self.tool.id])
        self.assertEqual(hits[0]["assigned_note"], "rule=topic-tag:ai")
        self.assertEqual(hits[0]["assigned_source"], "auto")
        self.assertEqual(hits[0]["title"], self.tool.title)

    def test_list_collection_items_of_an_empty_or_missing_shelf(self):
        self.assertEqual(self.ro.list_collection_items("unknown-live-slug"), [])
        self.assertEqual(self.ro.list_collection_items(""), [])

    def test_get_item_reports_the_shelves_an_item_sits_on(self):
        self.assertEqual(
            self.ro.get_item(self.study.id)["collections"], ["finance"]
        )
        self.assertEqual(self.ro.get_item(self.dropped.id)["collections"], [])

    def test_tools_are_reachable_through_call_tool(self):
        names = {t["name"] for t in TOOL_SCHEMAS}
        self.assertIn("list_collections", names)
        self.assertIn("list_collection_items", names)
        slugs = [c["slug"] for c in call_tool(self.ro, "list_collections", {})]
        self.assertIn("finance", slugs)
        hits = call_tool(
            self.ro, "list_collection_items", {"collection": "finance"}
        )
        self.assertEqual([h["item_id"] for h in hits], [self.study.id])

    def test_a_store_without_the_table_reads_as_empty(self):
        old_store = Path(self.tmp.name) / "old.sqlite3"
        conn = sqlite3.connect(old_store)
        conn.executescript(
            "CREATE TABLE items (id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
            "CREATE TABLE briefs (item_id TEXT PRIMARY KEY);"
        )
        conn.close()
        ro = IntelKnowledgeStore(old_store, read_only=True)
        self.addCleanup(ro.close)
        self.assertEqual(ro.list_collections(), [])
        self.assertEqual(ro.list_collection_items("ai"), [])


WIRELINE_LIST = """# Wireline list

Entries are delivered by Wireline for review.

## Inbox

### High

- [ ] **Adopt the fast reader** — cheaper extraction for saved pages
  <!-- inbox-result:res-fast -->

### Low

- [ ] **Watch the TLS fix** — upgrade when packaged

## Done

- [x] **Pin the HTTP client** — avoid the regression
  Done: 2026-11-20 — shipped
"""


class WikiAndProjectsMCPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        wiki = base / "wiki"
        for rel, text in {
            "topics/ai/agent-web-reading.md": (
                '---\ntitle: "Agent web reading"\ntype: topic\nareas: [ai]\n'
                'description: "Tools that turn pages into clean text."\n---\n\n'
                "# Agent web reading\n\n## Summary\n\nLumen cuts scraping cost "
                "[[lumen-reader-1a2b3c]].\n"
            ),
            "sources/2026-12/lumen-reader-1a2b3c.md": (
                '---\ntitle: "Lumen reader"\ntype: source\nurl: "https://x.example/lumen"\n---\n\n'
                "# Lumen reader\n\n## Write-up\n\nLumen turns pages into markdown.\n"
            ),
            "dossiers/agent-web.md": (
                '---\ntitle: "Agent web reading"\ntype: dossier\n'
                'description: "How agents read the web."\n---\n\n## Current picture\n\nCheap.\n'
            ),
            "personal/reading-list.md": "# Reading list\n\nMore agent web tools to try.\n",
        }.items():
            path = wiki / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.db = base / "intel.sqlite3"
        writer = ItemStore(self.db)
        sync_wiki(writer, wiki)
        item = IntelItem(source="rss", source_kind="rss", native_id="tls", title="TLS fix",
                         url="https://e.example/tls")
        writer.upsert_item(item)
        result_id = writer.record_item_analysis(
            item.id, "Brief.", drafts=[InboxResultDraft(
                category="method", domain="security", importance="high",
                subject_identity="tls-fix", title="Upgrade the TLS library",
                body="Fixes a downgrade.", decision_question="Upgrade now?",
                admission_reason="Affects the server.")],
            brief_kind="brief", source_intent="generic_feed",
        )["result_ids"][0]
        action = writer.request_inbox_action(result_id, "send_candidate",
                                             destination="server:market-desk")
        writer.transition_inbox_action(action.id, state="succeeded", actor="operator",
                                       receipt="server:market-desk docs/WIRELINE.md")
        writer.close()

        projects = base / "projects"
        (projects / "orchard" / ".git").mkdir(parents=True)
        (projects / "orchard" / "docs").mkdir()
        (projects / "orchard" / "docs" / "WIRELINE.md").write_text(WIRELINE_LIST, encoding="utf-8")
        configs = base / "configs"
        configs.mkdir()
        (configs / "projects.json").write_text(json.dumps({
            "orchard": "Fruit-tree care tracker.",
            "market-desk": "Market price notebook.",
            "_dormant": {"lantern": "Abandoned site generator."},
            "_index": {"orchard": {
                "path": str(projects / "orchard"), "fileable": True, "github": "me/orchard",
                "description": "Tracks fruit-tree care.", "stack": ["Python", "SQLite"],
                "dependencies": ["flask"], "external_apis": ["OpenWeather"],
                "news_triggers": ["Flask releases"], "manifests": ["pyproject.toml"],
                "activity": {"commits_30d": 4, "commits_90d": 9, "last_commit": "2026-11-30"},
                "indexed_at": "2026-12-01T00:00:00+00:00"}},
        }), encoding="utf-8")
        (configs / "project-hosts.json").write_text(json.dumps({
            "hosts": {"server": {"ssh_target": "server", "root": "/opt/projects"}},
            "canonical_hosts": {"market-desk": "server"}, "excluded_repos": [],
        }), encoding="utf-8")
        self.ro = IntelKnowledgeStore(self.db, read_only=True,
                                      projects_map=configs / "projects.json",
                                      project_hosts=configs / "project-hosts.json",
                                      projects_root=projects)
        self.addCleanup(self.ro.close)

    def test_search_wiki_ranks_title_matches_and_filters_by_kind(self):
        hits = call_tool(self.ro, "search_wiki", {"query": "agent web reading"})
        self.assertEqual(hits[0]["path"], "topics/ai/agent-web-reading.md")
        self.assertIn("personal/reading-list.md", [h["path"] for h in hits])
        dossiers = call_tool(self.ro, "search_wiki", {"query": "agent web", "kind": "dossier"})
        self.assertEqual([h["slug"] for h in dossiers], ["agent-web"])
        self.assertEqual(call_tool(self.ro, "search_wiki", {"query": "zzzz-nothing"}), [])

    def test_get_wiki_page_by_slug_or_path_with_links_and_bounds(self):
        page = call_tool(self.ro, "get_wiki_page", {"page": "agent-web-reading"})
        self.assertEqual(page["kind"], "topic")
        self.assertEqual(page["links"], ["lumen-reader-1a2b3c"])
        self.assertIn("Lumen cuts scraping cost", page["text"])
        clipped = call_tool(self.ro, "get_wiki_page",
                            {"page": "sources/2026-12/lumen-reader-1a2b3c.md", "max_chars": 40})
        self.assertTrue(clipped["truncated"])
        with self.assertRaises(KeyError):
            call_tool(self.ro, "get_wiki_page", {"page": "missing-page"})

    def test_list_wiki_pages_and_dossiers(self):
        sources = call_tool(self.ro, "list_wiki_pages", {"folder": "sources"})
        self.assertEqual([p["slug"] for p in sources], ["lumen-reader-1a2b3c"])
        self.assertEqual([d["slug"] for d in call_tool(self.ro, "list_dossiers", {})],
                         ["agent-web"])
        self.assertIn("Cheap.", call_tool(self.ro, "get_dossier", {"dossier": "agent-web"})["text"])
        with self.assertRaises(KeyError):
            call_tool(self.ro, "get_dossier", {"dossier": "agent-web-reading"})  # a topic page

    def test_list_projects_reports_index_fields_and_status(self):
        projects = {p["name"]: p for p in call_tool(self.ro, "list_projects", {})}
        self.assertEqual({n: p["status"] for n, p in projects.items()},
                         {"orchard": "active", "market-desk": "active", "lantern": "dormant"})
        orchard = projects["orchard"]
        self.assertEqual((orchard["stack"], orchard["external_apis"], orchard["github"]),
                         (["Python", "SQLite"], ["OpenWeather"], "me/orchard"))
        self.assertEqual(orchard["activity"]["commits_30d"], 4)
        self.assertEqual(next(iter(projects)), "orchard")  # most active first

    def test_list_proposals_reads_local_lists_and_falls_back_to_receipts(self):
        by_project = {p["project"]: p for p in call_tool(self.ro, "list_proposals", {})}
        self.assertEqual(set(by_project), {"orchard", "market-desk"})
        orchard = by_project["orchard"]
        self.assertTrue(orchard["available"])
        self.assertEqual([e["title"] for e in orchard["open"]["high"]], ["Adopt the fast reader"])
        self.assertEqual(orchard["open"]["high"][0]["result_id"], "res-fast")
        self.assertEqual([e["title"] for e in orchard["open"]["low"]], ["Watch the TLS fix"])
        self.assertEqual([e["title"] for e in orchard["done"]], ["Pin the HTTP client"])
        self.assertEqual(orchard["counts"]["done"], 1)
        remote = by_project["market-desk"]
        self.assertFalse(remote["available"])
        self.assertEqual([f["title"] for f in remote["filed"]], ["Upgrade the TLS library"])
        no_done = call_tool(self.ro, "list_proposals", {"project": "orchard", "include_done": False})
        self.assertNotIn("done", no_done[0])
        with self.assertRaises(KeyError):
            call_tool(self.ro, "list_proposals", {"project": "nope"})

    def _hosts(self, **config):
        path = Path(self.tmp.name) / "configs" / "hosts-variant.json"
        path.write_text(json.dumps({"hosts": {}, "canonical_hosts": {}, "excluded_repos": [],
                                    **config}), encoding="utf-8")
        ro = IntelKnowledgeStore(self.db, read_only=True,
                                 projects_map=self.ro.projects_map, project_hosts=path,
                                 projects_root=self.ro.projects_root)
        self.addCleanup(ro.close)
        return ro

    def test_list_proposals_reads_the_checkout_delivery_writes_to(self):
        renamed = self.ro.projects_root / "orchard-src"
        (renamed / ".git").mkdir(parents=True)
        (renamed / "docs").mkdir()
        (renamed / "docs" / "WIRELINE.md").write_text(
            WIRELINE_LIST.replace("Adopt the fast reader", "From the mapped checkout"),
            encoding="utf-8")
        mapped = self._hosts(directories={"orchard": "orchard-src"})
        orchard = call_tool(mapped, "list_proposals", {"project": "orchard"})[0]
        self.assertEqual(orchard["path"], str(renamed.resolve() / "docs" / "WIRELINE.md"))
        self.assertEqual([e["title"] for e in orchard["open"]["high"]], ["From the mapped checkout"])
        excluded = self._hosts(excluded_repos=["orchard"])
        self.assertFalse(call_tool(excluded, "list_proposals", {"project": "orchard"})[0]["available"])

    def test_new_tools_are_listed(self):
        names = {t["name"] for t in TOOL_SCHEMAS}
        self.assertTrue({"search_wiki", "get_wiki_page", "list_wiki_pages", "list_dossiers",
                         "get_dossier", "list_projects", "list_proposals"} <= names)

    def test_a_store_without_the_wiki_mirror_reads_as_empty(self):
        old_store = Path(self.tmp.name) / "old.sqlite3"
        sqlite3.connect(old_store).close()
        ro = IntelKnowledgeStore(old_store, read_only=True)
        self.addCleanup(ro.close)
        self.assertEqual(ro.search_wiki("anything"), [])
        self.assertEqual(ro.list_dossiers(), [])


if __name__ == "__main__":
    unittest.main()
