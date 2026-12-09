"""Tests for the self-building wiki: write-ups, topic filing, dossiers, hand-edit safety, the
search mirror and one whole update.

    PYTHONPATH=src python3 -m unittest tests.test_wiki
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from intel import wiki_layout as wl
from intel import wiki_topics as wt
from intel import wiki_writeups as ww
from intel.focus import FocusArea, FocusMatch, FocusRegistry
from intel.library_sync import sync_wiki
from intel.schema import IntelItem
from intel.store import ItemStore
from intel.wiki_dossiers import run_dossiers
from intel.wiki_update import Settings, run_update

AREAS = ["ai", "security", "general"]
AREA_CHOICES = [{"key": k, "title": k.title(), "about": f"{k} things"} for k in AREAS]
QUIET = lambda _message: None  # noqa: E731
REGISTRY = FocusRegistry(areas=(
    FocusArea(key="agent-web", title="Agent web reading", summary="How agents read the web.",
              questions=("Which extraction tools give agents clean text?",),
              match=FocusMatch(topic_tags=frozenset({"ai"}))),
))


def _source(slug, saved_at, title, *, areas="[ai]", focus="[]", text="Write-up text."):
    return f"""---
title: {json.dumps(title)}
type: source
kind: x_bookmark
url: "https://x.example/{slug[-3:]}"
author: "@a"
saved_at: "{saved_at}"
date: "{saved_at[:10]}"
item_id: "item:{slug}"
areas: {areas}
focus: {focus}
tags: []
---

# {title}

## Write-up

{text}
"""


def _wiki(root: Path, sources: dict[str, str]) -> Path:
    for slug, text in sources.items():
        path = root / "sources" / "2026-10" / f"{slug}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _three(root: Path) -> Path:
    return _wiki(root, {
        "reader-a-001": _source("reader-a-001", "2026-10-01T00:00:00+00:00", "Lumen reader",
                                focus="[agent-web]"),
        "reader-b-002": _source("reader-b-002", "2026-10-03T00:00:00+00:00", "Boilerplate stripper",
                                focus="[agent-web]"),
        "tls-c-003": _source("tls-c-003", "2026-10-02T00:00:00+00:00", "TLS downgrade fix",
                             areas="[security]"),
    })


def _filing(assignments=(), new_pages=(), loose=()):
    return json.dumps({"assignments": list(assignments), "new_pages": list(new_pages),
                       "loose": list(loose)})


PAGE = {"slug": "agent-web-reading", "title": "Agent web reading", "areas": ["ai"],
        "description": "Tools that turn pages into clean text for agents."}


def _parse(text, *, batch=("reader-a-001", "reader-b-002", "tls-c-003"), loose=None, pages=None,
           taken=()):
    return wt.parse_filing(text, batch=batch, loose=loose or {}, pages=pages or {},
                           taken=set(taken), areas=AREAS)


def _input(prompt: str) -> dict:
    return json.loads(prompt.split("\nINPUT:\n", 1)[1].split("\n\nYour previous reply", 1)[0])


class Model:
    """A stub completion: valid replies per purpose, recording every call."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, prompt, *, purpose, timeout=0, **_kwargs):
        self.calls.append(purpose)
        data = _input(prompt)
        if purpose == "wiki_writeup":
            return True, json.dumps({"writeups": [
                {"id": s["id"], "title": s["title"], "writeup": "What it does. " + s["text"][:80],
                 "why_saved": "Probably kept as a reference." if s["deliberate"] else "",
                 "area": s["area_hint"]} for s in data["sources"]]}), ""
        if purpose == "wiki_filing":
            batch = data["batch"]
            if data["pages"]:
                return True, _filing(assignments=[
                    {"source": s["source"], "page": data["pages"][0]["slug"], "line": "Adds one."}
                    for s in batch]), ""
            ai = [s for s in batch if "ai" in s["areas"]]
            rest = [s for s in batch if s not in ai]
            return True, _filing(
                assignments=[{"source": s["source"], "page": PAGE["slug"], "line": "Adds one."}
                             for s in ai] if len(ai) >= 2 else [],
                new_pages=[PAGE] if len(ai) >= 2 else [],
                loose=[{"source": s["source"], "area": (s["areas"] or ["general"])[0]}
                       for s in (rest if len(ai) >= 2 else batch)]), ""
        if purpose == "wiki_summary":
            slug = data["sources"][0]["slug"]
            return True, json.dumps({"summary": f"Clean text for agents [[{slug}]]."}), ""
        if purpose == "wiki_dossier":
            slug = data["new_sources"][0]["slug"]
            return True, json.dumps({"current_picture": f"Cheaper extraction [[{slug}]].",
                                     "recent_changes": [f"New tool [[{slug}]]."],
                                     "open_questions": ["Paywalls?"]}), ""
        return False, "", "unexpected purpose"


class FilingValidationTest(unittest.TestCase):
    def test_valid_reply_with_new_page(self):
        filing = _parse(_filing(
            assignments=[{"source": "reader-a-001", "page": PAGE["slug"], "line": "Reads."},
                         {"source": "reader-b-002", "page": PAGE["slug"], "line": "Strips."}],
            new_pages=[PAGE], loose=[{"source": "tls-c-003", "area": "security"}]))
        self.assertEqual(list(filing.new_pages), [PAGE["slug"]])
        self.assertEqual(len(filing.assignments), 2)
        self.assertEqual(filing.loose, {"tls-c-003": "security"})

    def test_unknown_source_page_or_area_rejects(self):
        for reply in (
            _filing(loose=[{"source": "nope-999", "area": "general"}]),
            _filing(assignments=[{"source": "reader-a-001", "page": "nope", "line": "x"}],
                    loose=[{"source": "reader-b-002", "area": "general"},
                           {"source": "tls-c-003", "area": "general"}]),
            _filing(loose=[{"source": s, "area": "gardening"}
                           for s in ("reader-a-001", "reader-b-002", "tls-c-003")]),
        ):
            with self.assertRaises(wl.Rejected):
                _parse(reply)

    def test_missing_or_duplicate_source_rejects(self):
        with self.assertRaisesRegex(wl.Rejected, "not filed"):
            _parse(_filing(loose=[{"source": "reader-a-001", "area": "general"}]))
        with self.assertRaisesRegex(wl.Rejected, "more than once"):
            _parse(_filing(loose=[{"source": s, "area": "general"} for s in
                                  ("reader-a-001", "reader-a-001", "reader-b-002", "tls-c-003")]))

    def test_slug_collision_and_bad_slugs_reject(self):
        assign = [{"source": "reader-a-001", "line": "a"}, {"source": "reader-b-002", "line": "b"}]
        rest = [{"source": "tls-c-003", "area": "general"}]
        for slug, taken in (("readers", {"readers"}), ("Bad Slug", set()), ("hub-ai", set()),
                            ("news-2026-10", set()), ("index", set())):
            reply = _filing(assignments=[{**a, "page": slug} for a in assign],
                            new_pages=[{**PAGE, "slug": slug}], loose=rest)
            with self.assertRaises(wl.Rejected, msg=slug):
                _parse(reply, taken=taken)

    def test_new_page_with_one_source_goes_loose(self):
        filing = _parse(_filing(
            assignments=[{"source": "reader-a-001", "page": PAGE["slug"], "line": "Reads."}],
            new_pages=[PAGE],
            loose=[{"source": "reader-b-002", "area": "general"},
                   {"source": "tls-c-003", "area": "general"}]))
        self.assertEqual(filing.new_pages, {})
        self.assertEqual(filing.assignments, [])
        self.assertEqual(filing.loose["reader-a-001"], "ai")
        self.assertTrue(filing.warnings)

    def test_loose_source_can_back_a_new_page(self):
        filing = _parse(_filing(
            assignments=[{"source": "reader-a-001", "page": PAGE["slug"], "line": "Reads."},
                         {"source": "old-900", "page": PAGE["slug"], "line": "Earlier."}],
            new_pages=[PAGE], loose=[{"source": "reader-b-002", "area": "general"}]),
            batch=("reader-a-001", "reader-b-002"), loose={"old-900": "ai"})
        self.assertIn(PAGE["slug"], filing.new_pages)
        self.assertIn(("old-900", PAGE["slug"], "Earlier."), filing.assignments)

    def test_line_is_clipped_and_unlinked(self):
        filing = _parse(_filing(
            assignments=[{"source": s, "page": PAGE["slug"], "line": "[[x]] " + "word " * 60}
                         for s in ("reader-a-001", "reader-b-002")],
            new_pages=[PAGE], loose=[{"source": "tls-c-003", "area": "general"}]))
        line = filing.assignments[0][2]
        self.assertLessEqual(len(line), wt.LINE_CHARS)
        self.assertNotIn("[[", line)


class TopicPagesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = _three(Path(self.tmp.name) / "wiki")
        self.state: dict = {}
        self.guard = wl.PageGuard(self.root, self.state)

    def test_timeline_append_dedupe_sort_and_summary_replace(self):
        sources = wt.load_sources(self.root)
        wiki, ledger = wt.Wiki(self.root, self.guard, AREAS), wt.Ledger.of(self.state)
        wt.apply_filing(wiki, ledger, _parse(_filing(
            assignments=[{"source": "reader-a-001", "page": PAGE["slug"], "line": "First."},
                         {"source": "reader-b-002", "page": PAGE["slug"], "line": "Third."}],
            new_pages=[PAGE], loose=[{"source": "tls-c-003", "area": "security"}])), sources)
        slug = PAGE["slug"]
        fields, _ = wl.parse_frontmatter(wiki.texts[slug])
        self.assertEqual((fields["type"], fields["areas"], fields["sources"]), ("topic", ["ai"], "2"))
        lines = wt.timeline_entries(wiki.texts[slug])
        self.assertEqual([wt.linked_slugs([line])[0] for line in lines],
                         ["reader-b-002", "reader-a-001"])
        self.assertEqual(lines[1], "- 2026-10-01 — First. — [[reader-a-001]] "
                                   "([source](https://x.example/001))")

        again = wt.Filing(assignments=[("reader-a-001", slug, "Dup."), ("tls-c-003", slug, "Second.")])
        wt.apply_filing(wiki, ledger, again, sources)
        lines = wt.timeline_entries(wiki.texts[slug])
        self.assertEqual([wt.linked_slugs([line])[0] for line in lines],
                         ["reader-b-002", "tls-c-003", "reader-a-001"])
        self.assertEqual(ledger.pages[slug]["pending"], 3)

        model = Model()
        wt.summarize_page(wiki, ledger, slug, sources, call=model, log=QUIET)
        text = wiki.texts[slug]
        self.assertIn("## Summary\n\nClean text for agents [[", text)
        self.assertNotIn(wt.PENDING_SUMMARY, text)
        self.assertLess(text.index("## Summary"), text.index("## Timeline"))
        self.assertEqual(ledger.pages[slug], {"pending": 0, "summarized": True})
        written, refused = wiki.write(self.guard)
        self.assertEqual(refused, [])
        self.assertEqual(written, [self.root / "topics" / "ai" / f"{slug}.md"])

    def test_summary_rejects_unknown_links_then_retries(self):
        replies = iter([json.dumps({"summary": "See [[made-up]]."}),
                        json.dumps({"summary": "See [[reader-a-001]]."})])
        prompts = []

        def call(prompt, **_kwargs):
            prompts.append(prompt)
            return True, next(replies), ""

        out = wl.call_validated(call, "P", lambda t: wt.parse_summary(t, allowed=["reader-a-001"]),
                                purpose="wiki_summary", label="summary", log=QUIET)
        self.assertEqual(out, "See [[reader-a-001]].")
        self.assertIn("made-up", prompts[1])

    def test_replace_section_keeps_other_sections(self):
        text = "---\ntitle: T\n---\n\n# T\n\n## Summary\n\nold\n\n## Timeline\n- 2026-01-01 — a — [[s]]\n"
        self.assertEqual(wl.replace_section(text, "Summary", "new"),
                         "---\ntitle: T\n---\n\n# T\n\n## Summary\n\nnew\n\n"
                         "## Timeline\n- 2026-01-01 — a — [[s]]\n")

    def test_hubs_and_index_keep_curated_sections(self):
        sources = wt.load_sources(self.root)
        wiki, ledger = wt.Wiki(self.root, self.guard, AREAS), wt.Ledger.of(self.state)
        wt.apply_filing(wiki, ledger, wt.Filing(
            assignments=[("reader-a-001", "readers", "One."), ("reader-b-002", "readers", "Two.")],
            new_pages={"readers": wt.Page("readers", "Readers", ("ai",), "Clean text.")},
            loose={"tls-c-003": "security"}), sources)
        wt.regenerate_hubs(wiki, ledger, sources, AREA_CHOICES)
        self.assertNotIn("hub-general", wiki.texts)
        self.assertIn("- [[readers|Readers]] — Clean text. (2 items, latest 2026-10-03)",
                      wiki.texts["hub-ai"])
        self.assertIn("- 2026-10-02 — TLS downgrade fix — [[tls-c-003]]", wiki.texts["hub-security"])
        wiki.write(self.guard)
        (self.root / "personal").mkdir()
        (self.root / "personal" / "reading-list.md").write_text(
            '---\ndescription: "My list."\n---\n\nBody.\n', encoding="utf-8")
        mine = "# My wiki\n\n> my own quote\n\n## Start here\n\n- [[readers]] — mine\n"
        (self.root / "index.md").write_text(mine, encoding="utf-8")
        self.assertIsNotNone(wt.write_index(self.root, self.guard))
        index = (self.root / "index.md").read_text(encoding="utf-8")
        self.assertTrue(index.startswith(mine.rstrip("\n") + "\n\n" + wt.INDEX_MARKER + "\n"))
        kept = index.split(wt.INDEX_MARKER)[0] + wt.INDEX_MARKER
        (self.root / "index.md").write_text(index.replace("## Area hubs", "## Area hubs x"),
                                            encoding="utf-8")
        wt.write_index(self.root, self.guard)
        again = (self.root / "index.md").read_text(encoding="utf-8")
        self.assertTrue(again.startswith(kept))  # the prefix stays byte for byte
        self.assertNotIn("## Area hubs x", again)  # below the marker is regenerated
        self.assertIn("## Area hubs", index)
        self.assertIn("- [[reading-list]] — My list.", index)
        self.assertNotIn("[[tls-c-003]]", index)  # sources are reached through hubs and pages
        self.assertIsNone(wt.write_index(self.root, self.guard))  # unchanged: no write


class HandEditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = _three(Path(self.tmp.name) / "wiki")
        self.state: dict = {}
        self.guard = wl.PageGuard(self.root, self.state)

    def _curate(self, model):
        wiki, result = wt.curate(self.root, self.state, self.guard, call=model,
                                 areas=AREA_CHOICES, log=QUIET)
        return wiki, result

    def test_hand_edited_page_keeps_its_prose_and_still_gains_timeline_lines(self):
        wiki, _ = self._curate(Model())
        wiki.write(self.guard)
        page = self.root / "topics" / "ai" / f"{PAGE['slug']}.md"
        mine = page.read_text(encoding="utf-8").replace("Clean text for agents", "My own words")
        page.write_text(mine, encoding="utf-8")
        _wiki(self.root, {f"reader-{n}-00{n}": _source(f"reader-{n}-00{n}", f"2026-10-1{n}T00:00:00+00:00",
                                                       f"Reader {n}") for n in (4, 5, 6)})
        model = Model()
        wiki, result = self._curate(model)
        wiki.write(self.guard)
        text = page.read_text(encoding="utf-8")
        self.assertEqual(result.marked_manual, [PAGE["slug"]])
        self.assertIn("summary: manual", text)
        self.assertIn("My own words", text)
        self.assertNotIn("wiki_summary", model.calls)  # three new lines, yet no rewrite
        self.assertEqual(len(wt.timeline_entries(text)), 5)

    def test_page_changed_during_the_run_is_not_overwritten(self):
        wiki, _ = self._curate(Model())
        wiki.set("hub-ai", "---\ntype: hub\n---\n\nnew\n")
        target = wiki.paths["hub-ai"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("someone else\n", encoding="utf-8")
        written, refused = wiki.write(self.guard)
        self.assertIn("hub-ai", refused)
        self.assertEqual(target.read_text(encoding="utf-8"), "someone else\n")

    def test_refused_page_rolls_back_only_this_runs_filings(self):
        wiki, _ = self._curate(Model())
        wiki.write(self.guard)
        _wiki(self.root, {"reader-d-004": _source("reader-d-004", "2026-10-09T00:00:00+00:00",
                                                  "Fourth reader")})
        ledger = wt.Ledger.of(self.state)
        snapshot = ledger.snapshot()
        wiki, _ = self._curate(Model())
        page = wiki.paths[PAGE["slug"]]
        page.write_text(page.read_text(encoding="utf-8") + "\nEdited mid-run.\n", encoding="utf-8")
        _written, refused = wiki.write(self.guard)
        self.assertEqual(refused, [PAGE["slug"]])
        ledger.rollback(snapshot, refused)
        filed = {Path(p).stem: t for p, t in self.state["filed"].items()}
        self.assertEqual(filed["reader-a-001"], PAGE["slug"])  # earlier runs' filings stay
        self.assertNotIn("reader-d-004", filed)  # this run's filing is undone
        self.assertEqual(self.state["pages"][PAGE["slug"]], snapshot[1][PAGE["slug"]])

    def test_new_dated_lines_keep_hand_written_lines(self):
        text = ("---\ntitle: T\n---\n\n## Timeline\n\nMy intro paragraph.\n\n"
                "- 2026-10-05 — newer — [[s1]]\n  continuation of s1\n  - nested note\n"
                "- 2026-10-01 — older — [[s2]]\n\n## After\n\nkept\n")
        line = "- 2026-10-03 — middle — [[s3]]"
        out, added = wt.merge_dated(text, [line, "- 2026-10-04 — dup — [[s1]]"])
        self.assertEqual(added, 1)
        self.assertEqual(out, text.replace("- 2026-10-01", line + "\n- 2026-10-01"))

    def test_existing_file_at_a_hub_path_is_not_replaced(self):
        hub = self.root / "topics" / "ai" / "hub-ai.md"
        hub.parent.mkdir(parents=True)
        hub.write_text("# My AI hub, no frontmatter\n", encoding="utf-8")
        (self.root / "personal").mkdir()
        (self.root / "personal" / "hub-security.md").write_text("mine\n", encoding="utf-8")
        wiki, _ = self._curate(Model())
        written, _ = wiki.write(self.guard)
        self.assertEqual(hub.read_text(encoding="utf-8"), "# My AI hub, no frontmatter\n")
        self.assertFalse((self.root / "topics" / "security" / "hub-security.md").exists())
        self.assertNotIn(hub, written)

    def test_symlinks_are_neither_read_nor_written_through(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (outside / "secret.md").write_text("---\ntype: topic\n---\nsecret\n", encoding="utf-8")
        (self.root / "topics").mkdir()
        (self.root / "topics" / "linked").symlink_to(outside, target_is_directory=True)
        (self.root / "sources" / "2026-10" / "link.md").symlink_to(outside / "secret.md")
        self.assertNotIn("secret", {p.stem for p in wl.walk_pages(self.root)})
        self.assertNotIn("link", wt.load_sources(self.root))
        target = self.root / "topics" / "linked" / "new.md"
        self.assertFalse(self.guard.write(target, "x", expected=None))
        self.assertFalse((outside / "new.md").exists())
        self.assertFalse(self.guard.write(self.root / ".." / "escape.md", "x", expected=None))

    def test_hand_edited_hub_is_not_regenerated(self):
        wiki, _ = self._curate(Model())
        wiki.write(self.guard)
        hub = self.root / "topics" / "ai" / "hub-ai.md"
        hub.write_text(hub.read_text(encoding="utf-8") + "\nMy note.\n", encoding="utf-8")
        wiki, _ = self._curate(Model())
        self.assertIn("hub-ai", wiki.frozen)
        self.assertNotIn("hub-ai", wiki.changed())


class WriteupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ItemStore(Path(self.tmp.name) / "intel.sqlite3")
        self.addCleanup(self.store.close)

    def _item(self, native, kind="x_bookmark", score=5.0, source=None):
        item = IntelItem(source=source or kind.replace("_", "-"), source_kind=kind,
                         native_id=native, title=f"Title {native}", url=f"https://e.example/{native}",
                         text=f"Body {native}", scores={"relevance_to_me": score})
        self.store.upsert_item(item)
        return item

    def test_selection_order_floor_session_fence_and_ledger(self):
        save = self._item("save")
        high = self._item("high", kind="rss", score=9.0)
        self._item("low", kind="rss", score=4.0)
        kept = self._item("kept", kind="rss", score=1.0)
        self.store.mark_reference(kept.id)
        self._item("session", kind="rss", score=9.5, source="sessions:x")
        chosen = ww.select_candidates(self.store, {}, cap=10, floor=8.0)
        self.assertEqual({c.item.id for c in chosen[:2]}, {save.id, kept.id})
        self.assertEqual(chosen[2].item.id, high.id)
        self.assertEqual(len(chosen), 3)
        done = ww.select_candidates(self.store, {"writeups": {save.id: "x"}}, cap=10, floor=8.0)
        self.assertNotIn(save.id, {c.item.id for c in done})

    def test_reply_must_cover_every_source_once(self):
        good = {"id": "a", "title": "T", "writeup": "Body.", "why_saved": "", "area": "ai"}
        with self.assertRaisesRegex(wl.Rejected, "not written"):
            ww.parse_reply(json.dumps({"writeups": [good]}), ids=["a", "b"], areas=AREAS)
        with self.assertRaisesRegex(wl.Rejected, "unknown area"):
            ww.parse_reply(json.dumps({"writeups": [{**good, "area": "gardening"}]}), ids=["a"],
                           areas=AREAS)
        with self.assertRaisesRegex(wl.Rejected, "headings"):
            ww.parse_reply(json.dumps({"writeups": [{**good, "writeup": "# H\nx"}]}), ids=["a"],
                           areas=AREAS)

    def test_notes_are_written_once_and_failed_batches_retry(self):
        save = self._item("save")
        root = Path(self.tmp.name) / "wiki"
        state: dict = {}
        guard = wl.PageGuard(root, state)
        failing = ww.run_writeups(self.store, root, state, guard, registry=FocusRegistry(),
                                  call=lambda *_a, **_k: (False, "", "down"), log=QUIET)
        self.assertEqual((failing.calls, state["writeups"]), (2, {}))
        result = ww.run_writeups(self.store, root, state, guard, registry=REGISTRY,
                                 call=Model(), log=QUIET)
        self.assertEqual(len(result.written), 1)
        note = root / result.written[0]
        fields, body = wl.parse_frontmatter(note.read_text(encoding="utf-8"))
        self.assertEqual((fields["type"], fields["item_id"]), ("source", save.id))
        self.assertIn("**Likely reason saved (inferred):**", body)
        again = ww.run_writeups(self.store, root, state, guard, registry=REGISTRY,
                                call=Model(), log=QUIET)
        self.assertEqual((again.calls, again.written), (0, []))


class DossierTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = _three(Path(self.tmp.name) / "wiki")
        self.state: dict = {}
        self.guard = wl.PageGuard(self.root, self.state)

    def test_new_dossier_absorbs_focus_sources_once(self):
        model = Model()
        result = run_dossiers(self.root, self.state, self.guard, registry=REGISTRY, call=model,
                              today="2026-12-03", log=QUIET)
        self.assertEqual(result.updated, ["agent-web"])
        text = (self.root / "dossiers" / "agent-web.md").read_text(encoding="utf-8")
        self.assertIn("## Current picture\n\nCheaper extraction [[reader-b-002]].", text)
        self.assertEqual(len(wt.section_entries(text, "Evidence")), 2)
        self.assertEqual(sorted(self.state["dossiers"]["agent-web"]), ["reader-a-001", "reader-b-002"])
        again = run_dossiers(self.root, self.state, self.guard, registry=REGISTRY, call=model,
                             log=QUIET)
        self.assertEqual((again.calls, again.updated), (0, []))

    def test_hand_edited_dossier_only_gains_evidence(self):
        run_dossiers(self.root, self.state, self.guard, registry=REGISTRY, call=Model(), log=QUIET)
        path = self.root / "dossiers" / "agent-web.md"
        path.write_text(path.read_text(encoding="utf-8").replace("Cheaper extraction", "Mine"),
                        encoding="utf-8")
        _wiki(self.root, {"reader-d-004": _source("reader-d-004", "2026-10-09T00:00:00+00:00",
                                                  "Fourth reader", focus="[agent-web]")})
        model = Model()
        result = run_dossiers(self.root, self.state, self.guard, registry=REGISTRY, call=model,
                              log=QUIET)
        text = path.read_text(encoding="utf-8")
        self.assertEqual((model.calls, result.evidence_only), ([], ["agent-web"]))
        self.assertIn("summary: manual", text)
        self.assertIn("Mine [[reader-b-002]]", text)
        self.assertIn("[[reader-d-004]]", wl.section(wl.parse_frontmatter(text)[1], "Evidence"))

    def test_failed_call_ledgers_nothing(self):
        result = run_dossiers(self.root, self.state, self.guard, registry=REGISTRY,
                              call=lambda *_a, **_k: (False, "", "down"), log=QUIET)
        self.assertTrue(result.failures)
        self.assertFalse((self.root / "dossiers" / "agent-web.md").exists())
        self.assertEqual(self.state.get("dossiers"), {})


class LibrarySyncTest(unittest.TestCase):
    def test_mirror_is_idempotent_and_prunes_deleted_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _three(Path(tmp) / "wiki")
            (root / ".obsidian").mkdir()
            (root / ".obsidian" / "skip.md").write_text("x", encoding="utf-8")
            (root / "notes.md").write_text("# My notes\n\nNo frontmatter.\n", encoding="utf-8")
            store = ItemStore(Path(tmp) / "intel.sqlite3")
            try:
                first = sync_wiki(store, root)
                self.assertEqual((first.seen, first.added), (4, 4))
                doc = store.get_library_document("wiki:notes.md")
                self.assertEqual((doc["title"], doc["tier"]), ("My notes", "page"))
                source = store.get_library_document("wiki:sources/2026-10/tls-c-003.md")
                self.assertEqual((source["tier"], source["tags"]), ("source", ["security"]))
                self.assertEqual(sync_wiki(store, root).added, 0)
                (root / "notes.md").unlink()
                self.assertEqual(sync_wiki(store, root).deleted, 1)
                self.assertIsNone(store.get_library_document("wiki:notes.md"))
            finally:
                store.close()


class UpdateTest(unittest.TestCase):
    def test_whole_update_then_a_second_run_does_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            store = ItemStore(base / "intel.sqlite3")
            try:
                for native in ("1", "2"):
                    item = IntelItem(source="x-bookmark", source_kind="x_bookmark", native_id=native,
                                     title=f"Agent reader {native}", url=f"https://x.example/{native}",
                                     text="Turns pages into clean text.")
                    item.provenance["topic_tag"] = "ai"
                    store.upsert_item(item)
                settings = Settings(root=base / "wiki", state_path=base / "wiki.json")
                model = Model()
                result = run_update(store, settings, registry=REGISTRY, call=model, log=QUIET)
                self.assertEqual(result.failures, [])
                self.assertEqual(model.calls, ["wiki_writeup", "wiki_filing", "wiki_summary",
                                               "wiki_dossier"])
                rels = {p.relative_to(base / "wiki").as_posix() for p in result.written}
                self.assertTrue({"README.md", "index.md", "dossiers/agent-web.md",
                                 f"topics/ai/{PAGE['slug']}.md", "topics/ai/hub-ai.md"} <= rels)
                self.assertEqual(result.sync.seen, len(rels))
                again = run_update(store, settings, registry=REGISTRY, call=model, log=QUIET)
                self.assertEqual((again.calls, again.written), (0, []))
            finally:
                store.close()

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_git_commit_knob_commits_written_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "wiki"
            root.mkdir()
            git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.test"]
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "mine.md").write_text("untracked and not ours\n", encoding="utf-8")
            page = root / "topics" / "ai" / "p.md"
            page.parent.mkdir(parents=True)
            page.write_text("x\n", encoding="utf-8")

            def run(argv, **kwargs):
                if argv[:1] == ["git"] and "commit" in argv:
                    argv = git + argv[3:]
                return subprocess.run(argv, **kwargs)

            self.assertEqual(wl.commit(root, [page], "wiki: test", run=run), "")
            tracked = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True,
                                     text=True, check=True).stdout.split()
            self.assertEqual(tracked, ["topics/ai/p.md"])
            self.assertIn("not the top", wl.commit(page.parent, [page], "m", run=run))


if __name__ == "__main__":
    unittest.main()
