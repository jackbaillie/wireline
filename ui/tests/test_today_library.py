"""Today + Library over a real temp intel store (bridge integration, like the inbox tests)."""

import pytest

from centre import create_app
from centre.db import CentreDB
from centre.intel_bridge import _wire
from centre.md_view import render
from centre.views.today import parse_brief
from conftest import make_config

NEWSLETTER_MD = """## TL;DR

- **FooTool** shipped [details](https://example.com/foo)
- markets moved

## AI & agents

Long paragraph about agents with `code` in it."""

# a fuller brief mirroring the live shape: TL;DR + several ## sections split by --- rules
STRUCTURED_MD = """## TL;DR

- **Agent reliability** is the story
- markets moved

---

## AI / Agents: Better Models

### Tool-use is the constraint

- point one
- point two

---

## Security / Privacy

Body prose about security."""


# --- brief parsing (pure) ---------------------------------------------------------------------


def test_parse_extracts_tldr_and_splits_sections():
    brief = parse_brief(STRUCTURED_MD)
    assert brief.structured
    assert "**Agent reliability** is the story" in brief.tldr
    assert "## " not in brief.tldr  # heading stripped from the block
    titles = [s.title for s in brief.sections]
    assert titles == ["AI / Agents: Better Models", "Security / Privacy"]
    assert "TL;DR" not in titles  # TL;DR is the hero, not a section card
    # inner ### subsections survive as body markdown for md_view
    assert "### Tool-use is the constraint" in brief.sections[0].body


def test_parse_strips_horizontal_rules():
    brief = parse_brief(STRUCTURED_MD)
    assert "---" not in brief.tldr
    assert "---" not in brief.sections[0].body


def test_parse_no_tldr_still_yields_sections():
    brief = parse_brief("## Section A\n\nbody a\n\n## Section B\n\nbody b")
    assert brief.tldr is None
    assert [s.title for s in brief.sections] == ["Section A", "Section B"]
    assert brief.structured  # sections alone are enough to structure


def test_parse_top_of_mind_is_the_hero():
    # a digest may open with '## Top of mind' instead of '## TL;DR' — still the hero card
    brief = parse_brief(
        "## Top of mind\n\nthe big signal today\n\n## Cloud security\n\n- a bug [x](u)"
    )
    assert "the big signal today" in brief.tldr
    assert brief.hero_title == "Top of mind"
    assert [s.title for s in brief.sections] == ["Cloud security"]


def test_parse_no_sections_falls_back():
    brief = parse_brief("Just a paragraph.\n\nAnd another, no headings at all.")
    assert brief.tldr is None
    assert brief.sections == []
    assert not brief.structured  # template renders the whole body
    assert "Just a paragraph." in brief.preamble


def test_parse_tldr_only_is_structured():
    brief = parse_brief("## TL;DR\n\n- lonely takeaway")
    assert brief.tldr == "- lonely takeaway"
    assert brief.sections == []
    assert brief.structured


def test_parse_empty_is_safe():
    empty = parse_brief("")
    assert not empty.structured and empty.tldr is None and empty.sections == []
    assert not parse_brief(None).structured  # type: ignore[arg-type]


def test_md_view_renders_subset():
    html = str(render(NEWSLETTER_MD))
    assert "<h3>TL;DR</h3>" in html
    assert "<ul><li><strong>FooTool</strong> shipped" in html
    assert '<a href="https://example.com/foo"' in html
    assert "<code>code</code>" in html
    assert "<p>Long paragraph" in html


def test_md_view_escapes_html():
    assert "<script>" not in str(render("hello <script>alert(1)</script>"))


def test_md_view_lifts_known_brief_section_labels():
    """Brief-era `**Label** —` line-leads render as one consistent section grammar, so old
    TL;DR briefs and new What-it-is explainers match."""
    html = str(
        render(
            "**TL;DR** — the gist.\n\n**What it is** — a thing.\n\n**Caveat**: maybe."
        )
    )
    assert '<span class="md-lab">tl;dr ▸</span> the gist.' in html
    assert '<span class="md-lab">what it is ▸</span> a thing.' in html
    assert '<span class="md-lab">caveat ▸</span> maybe.' in html


def test_md_view_leaves_unknown_bold_leads_alone():
    # bold emphasis at line start is NOT a section unless the label is in the known vocabulary
    html = str(render("**FooTool** shipped v2 today.\n- **Never** run it as root."))
    assert "md-lab" not in html
    assert "<p><strong>FooTool</strong> shipped v2 today.</p>" in html
    assert "<ul><li><strong>Never</strong> run it as root.</li></ul>" in html


@pytest.fixture
def seeded(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    it = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="n1",
        title="FooTool ships",
        url="https://example.com/foo",
    )
    it.scores["relevance_to_me"] = 8.0
    it.enrichment["condensed"] = "dense summary of foo"
    store.upsert_item(it)
    nl_id = store.add_newsletter("Daily Brief — 2026-07-03 PM", NEWSLETTER_MD)
    old_id = store.add_newsletter("Daily Brief — OLD", "## TL;DR\n\n- old news")
    store.add_brief(it.id, "**TL;DR** — searchable brief body about quicksilver")
    no_decision = IntelItem(
        source="telegram",
        source_kind="telegram",
        native_id="no-decision",
        title="Context cache field report",
        url="https://example.com/context-cache",
    )
    store.upsert_item(no_decision)
    store.record_item_analysis(
        no_decision.id,
        brief_md="**What it is** — a field report about bounded context caches.",
        drafts=[],
        brief_kind="brief",
        source_intent="curated_feed",
        no_result_reason=(
            "The report explains an implementation detail but creates no operator decision."
        ),
    )
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client, nl_id, old_id


def test_today_shows_latest_and_items_behind(seeded):
    client, nl_id, old_id = seeded
    html = client.get("/today").data.decode()
    # newest brief selected by default (OLD was inserted later but ordering is by id desc)
    assert "Daily Brief — OLD" in html  # in the archive select
    assert (
        "brief-hero" in html and "old news" in html
    )  # TL;DR promoted into the hero card
    assert "Written from" in html
    assert "FooTool ships" in html
    assert "dense summary of foo" in html


def test_today_page_heading_and_title_renamed(seeded):
    # display label is "Daily Brief" now; the /today route + blueprint are unchanged
    client, *_ = seeded
    html = client.get("/today").data.decode()
    assert "<h1>Daily Brief</h1>" in html
    assert "Daily Brief · Wireline" in html  # <title>
    assert "<h1>Today</h1>" not in html


def test_today_archive_navigation(seeded):
    client, nl_id, old_id = seeded
    html = client.get(f"/today?id={nl_id}").data.decode()
    # the ## AI & agents section becomes a card in the grid; its heading is the card title
    assert "brief-grid" in html
    assert "AI &amp; agents" in html or "AI & agents" in html
    assert "Long paragraph about agents" in html  # section body rendered in the card
    html_old = client.get(f"/today?id={old_id}").data.decode()
    assert "old news" in html_old


def test_today_empty_state(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.store import ItemStore

    ItemStore(config.intel_db).close()  # empty store, tables exist
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    assert b"No brief yet" in client.get("/today").data


def test_library_defaults_to_everything_and_research_is_a_tab(seeded):
    client, *_ = seeded
    default = client.get("/library").data.decode()
    assert "Everything" in default and "Research" in default
    assert "FooTool ships" in default
    research = client.get("/library?kind=research").data.decode()
    assert "FooTool ships" not in research

    archive = client.get("/library?kind=all").data.decode()
    assert "FooTool ships" in archive
    hit = client.get("/library?kind=all&q=quicksilver").data.decode()
    assert "FooTool ships" in hit
    miss = client.get("/library?kind=all&q=zzz-nothing").data.decode()
    assert "Nothing matches those filters" in miss
    saves = client.get("/library?kind=save").data.decode()
    assert "Nothing matches those filters" in saves


def test_library_shows_the_persisted_no_result_reason(seeded):
    client, *_ = seeded
    html = client.get("/library?kind=all&q=Context%20cache").data.decode()
    assert (
        "The report explains an implementation detail but creates no operator decision."
        in html
    )


@pytest.fixture
def mixed_library(tmp_path):
    """A library holding all three kinds at once, including a kept item that ALSO has a brief."""
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    brief_it = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="b1",
        title="Standalone brief item",
        url="https://example.com/brief",
    )
    brief_it.provenance["topic_tag"] = "ai"
    store.upsert_item(brief_it)
    store.add_brief(brief_it.id, "**Brief** — a persisted review.", kind="brief")

    save_it = IntelItem(
        source="x-bookmark",
        source_kind="x_bookmark",
        native_id="s1",
        title="Saved and analysed",
        url="https://x.com/status/9",
    )
    save_it.provenance["topic_tag"] = "finance"
    store.upsert_item(save_it)
    store.add_brief(save_it.id, "**Save** — the saves-analysed writeup.", kind="save")

    # a KEPT item that ALSO has a brief — it must appear ONCE, as kept (kept wins the de-dup)
    kept_it = IntelItem(
        source="telegram",
        source_kind="telegram",
        native_id="k1",
        title="Kept and briefed",
        url="https://example.com/kept-and-briefed",
    )
    kept_it.provenance["topic_tag"] = "security"
    store.upsert_item(kept_it)
    store.add_brief(
        kept_it.id, "**Kept brief** — folded into the kept entry.", kind="brief"
    )
    store.keep(kept_it.id, "keep this one")
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client


@pytest.fixture
def saved_library(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    unfiled = IntelItem(
        source="x-bookmark",
        source_kind="x_bookmark",
        native_id="saved-unfiled",
        title="Audience flywheel field notes",
        url="https://x.com/creator/status/1",
    )
    unfiled.author = "Creator One"
    unfiled.provenance["topic_tag"] = "business"
    store.upsert_item(unfiled)
    store.add_brief(
        unfiled.id,
        "**What it is** — A complete brief for an unfiled deliberate save.",
        kind="save",
    )

    filed = IntelItem(
        source="youtube",
        source_kind="youtube_save",
        native_id="saved-filed",
        title="Agent research workflow",
        url="https://www.youtube.com/watch?v=agentflow01",
    )
    filed.author = "Researcher Two"
    filed.provenance["topic_tag"] = "ai"
    filed.enrichment["filing"] = {
        "name": "Agent research workflow",
        "category": "Worth remembering",
        "type": "Tool",
        "what_it_is": "A workflow for delegating source research.",
        "why_it_matters": "It preserves operator attention.",
        "how_to_capitalise": "Adapt the workflow for content research.",
        "investigation_notes": "Tested against a small source set.",
        "confidence": "Observed",
        "source_url": filed.url,
        "source_date": "2026-09-06",
    }
    store.upsert_item(filed)
    store.add_brief(
        filed.id,
        "## Full saved brief\n\nThe complete filed-save analysis appears here.",
        kind="save",
    )
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client, {"filed": filed.id, "unfiled": unfiled.id}


def test_saved_workspace_lists_filed_and_unfiled_saves_with_counts(saved_library):
    client, _ = saved_library
    html = client.get("/library?kind=saves").data.decode()
    assert "<title>Saves · Library · Wireline</title>" in html
    assert "Audience flywheel field notes" in html
    assert "Agent research workflow" in html
    assert '<span class="tag tag-topic">business</span>' in html
    assert '<span class="tag tag-topic">ai</span>' in html
    assert "Tool · Worth remembering · Saved" in html
    assert 'Research<span class="chip-count">1</span>' in html
    assert 'Saves<span class="chip-count">2</span>' in html
    assert 'Everything<span class="chip-count">2</span>' in html
    assert "business (1)" in html and "ai (1)" in html


def test_saved_unfiled_filter_excludes_filed_save(saved_library):
    client, _ = saved_library
    html = client.get("/library?kind=saves&filed=unfiled").data.decode()
    assert "Audience flywheel field notes" in html
    assert "Agent research workflow" not in html
    assert "1 of 2" in html


def test_saved_detail_renders_full_brief_filing(saved_library):
    client, ids = saved_library
    html = client.get(
        f"/library?kind=saves&sel=source:item:{ids['filed']}&view=detail"
    ).data.decode()
    assert "<h3>Full saved brief</h3>" in html
    assert "The complete filed-save analysis appears here." in html
    assert '<section class="saved-filing-block" aria-label="Saved filing">' in html
    assert "<h3>What it is</h3>" in html
    assert "A workflow for delegating source research." in html
    assert 'href="https://www.youtube.com/watch?v=agentflow01"' in html


def test_saved_destination_filter_shows_saved_filing_in_research(saved_library):
    client, _ = saved_library
    html = client.get(
        "/library?kind=research&destination=saved"
    ).data.decode()
    assert "Agent research workflow" in html
    assert "Audience flywheel field notes" not in html
    assert '<option value="saved" selected>Saved (1)</option>' in html


def test_library_archive_merges_three_source_kinds(mixed_library):
    html = mixed_library.get("/library?kind=all").data.decode()
    assert "Standalone brief item" in html
    assert "Saved and analysed" in html
    assert "Kept and briefed" in html
    assert "3 items" in html
    assert "keep this one" in html


def test_library_kind_facet_isolates(mixed_library):
    only_brief = mixed_library.get("/library?kind=brief").data.decode()
    assert "Standalone brief item" in only_brief
    assert "Saved and analysed" not in only_brief  # a different kind
    assert (
        "Kept and briefed" not in only_brief
    )  # kept → de-duped out of the brief bucket
    only_kept = mixed_library.get("/library?kind=kept").data.decode()
    assert "Kept and briefed" in only_kept
    assert "Standalone brief item" not in only_kept



def test_library_age_filter(mixed_library):
    # everything in the fixture was just created -> a 1-day window keeps all, and the
    # active-filter note appears; a bogus value falls back to all-time
    day = mixed_library.get("/library?kind=all&age=1").data.decode()
    assert "3 of 3" in day
    assert "Saved and analysed" in day
    bogus = mixed_library.get("/library?kind=all&age=999").data.decode()
    assert "of 3" not in bogus


def test_library_sorts_by_time(mixed_library):
    """Default = newest first across kinds (kept sorts on keep time); oldest flips it."""
    newest = mixed_library.get("/library?kind=all").data.decode()
    oldest = mixed_library.get("/library?kind=all&sort=oldest").data.decode()
    # the kept item was kept LAST in the fixture -> first on newest, last on oldest
    assert newest.index("Kept and briefed") < newest.index("Standalone brief item")
    assert oldest.index("Kept and briefed") > oldest.index("Standalone brief item")


@pytest.fixture
def topic_facet_library(tmp_path):
    """Topic-tag facet material: two raw spellings of the same slug ('AI Chats' / 'ai-chats') and
    a collection alias pair ('privacy' / its collection slug 'security', from
    configs/collections.json) that must each collapse to ONE canonical facet, plus an x_bookmark entry for the raw source_kind facet test."""
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    def seed(native_id, title, url, topic_tag, source_kind="rss"):
        it = IntelItem(
            source="rss",
            source_kind=source_kind,
            native_id=native_id,
            title=title,
            url=url,
        )
        it.provenance["topic_tag"] = topic_tag
        store.upsert_item(it)
        store.add_brief(it.id, f"**Brief** — writeup for {title}.", kind="brief")

    seed("t1", "Chat title case", "https://example.com/t1", "AI Chats")
    seed("t2", "Chat lower slug", "https://example.com/t2", "ai-chats")
    seed("t3", "Privacy raw", "https://example.com/t3", "privacy")
    seed("t4", "Security raw", "https://example.com/t4", "security")
    seed(
        "t5",
        "Self hosted raw",
        "https://example.com/t5",
        "self-hosted",
        source_kind="x_bookmark",
    )
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client


def test_library_topic_dedupe_merges_raw_spelling_variants(topic_facet_library):
    html = topic_facet_library.get("/library?kind=all").data.decode()
    assert html.count('name="tag" value="ai-chats"') == 1
    assert 'value="AI Chats"' not in html
    hit = topic_facet_library.get("/library?kind=all&tag=ai-chats").data.decode()
    assert (
        "Chat title case" in hit and "Chat lower slug" in hit
    )  # both raw variants match


def test_library_topic_alias_merges_seeded_pairs(topic_facet_library):
    html = topic_facet_library.get("/library?kind=all").data.decode()
    assert html.count('name="tag" value="security"') == 1
    assert 'value="privacy"' not in html
    hit = topic_facet_library.get(
        "/library?kind=all&tag=security"
    ).data.decode()
    assert "Privacy raw" in hit and "Security raw" in hit


def test_library_topic_multiselect_returns_union(topic_facet_library):
    both = topic_facet_library.get(
        "/library?kind=all&tag=ai-chats&tag=security"
    ).data.decode()
    assert "Chat title case" in both and "Chat lower slug" in both
    assert "Privacy raw" in both and "Security raw" in both
    assert "Self hosted raw" not in both  # not selected -> excluded


def test_library_topic_single_tag_still_filters(topic_facet_library):
    single = topic_facet_library.get(
        "/library?kind=all&tag=ai-chats"
    ).data.decode()
    assert "Privacy raw" not in single and "Self hosted raw" not in single


def test_library_source_facet_lists_raw_kinds(topic_facet_library):
    html = topic_facet_library.get("/library?kind=all").data.decode()
    assert '<option value="x_bookmark"' in html
    assert '<option value="x"' not in html
    hit = topic_facet_library.get(
        "/library?kind=all&source=x_bookmark"
    ).data.decode()
    assert "Self hosted raw" in hit
    miss = topic_facet_library.get("/library?kind=all&source=x").data.decode()
    assert "Self hosted raw" not in miss


@pytest.fixture
def library_with_results(tmp_path):
    """A kept item and a standalone brief item, each linked to one Inbox result."""
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import InboxResultDraft, IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    kept_it = IntelItem(
        source="telegram",
        source_kind="telegram",
        native_id="pk1",
        title="Kept with an offer",
        url="https://example.com/kept-with-an-offer",
    )
    store.upsert_item(kept_it)
    store.record_item_analysis(
        kept_it.id,
        brief_md="**Brief** — a kept review.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="tool",
                domain="finance",
                subject_identity="kept-result",
                title="Adopt kept thing",
                body="r",
                decision_question="Should we adopt the kept thing?",
                admission_reason="The kept tool is a concrete candidate for agent work.",
            ),
            InboxResultDraft(
                category="opportunity",
                domain="finance",
                subject_identity="kept-result-opportunity",
                title="Track kept thing",
                body="r",
                decision_question="Should we track the kept thing?",
                admission_reason="The kept opportunity is worth tracking.",
            ),
        ],
    )
    store.keep(kept_it.id, "keep this")

    brief_it = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="pb1",
        title="Briefed with an offer",
        url="https://example.com/pb1",
    )
    store.upsert_item(brief_it)
    outcome = store.record_item_analysis(
        brief_it.id,
        brief_md="**Brief** — a persisted review.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="method",
                domain="finance",
                subject_identity="brief-result",
                title="Adopt briefed thing",
                body="r",
                suggested_destination="wireline",
                decision_question="Should we adopt the briefed thing?",
                admission_reason="The briefed method is a concrete agent-work option to evaluate.",
            )
        ],
    )
    store.set_inbox_review_state(outcome["result_ids"][0], "seen")
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client


def test_library_n1_fix_batches_item_and_result_lookup(
    library_with_results, monkeypatch
):
    """The Library renders linked results without per-row item reads."""
    from intel.store import ItemStore

    def boom_item(self, item_id):
        raise AssertionError("get_item() called — N+1 not fixed")

    monkeypatch.setattr(ItemStore, "get_item", boom_item)

    kept = library_with_results.get("/library?kind=all&q=Kept%20with").data.decode()
    assert "Kept with an offer" in kept
    assert kept.count("Inbox: ") == 2
    assert "Inbox: tool" in kept and "Inbox: opportunity" in kept
    assert kept.count('action="/library/action/send"') == 1
    assert 'action="/inbox/result/' not in kept

    brief = library_with_results.get(
        "/library?kind=all&q=Briefed%20with"
    ).data.decode()
    assert "Briefed with an offer" in brief
    assert "Inbox: method" in brief and "seen" in brief and "→ wireline" in brief


def test_library_keep_records_reference_and_source_action(library_with_results):
    from intel.schema import IntelItem
    from intel.store import ItemStore

    item_id = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="pb1",
        title="Briefed with an offer",
        url="https://example.com/pb1",
    ).id
    response = library_with_results.post(
        f"/library/{item_id}/keep",
        data={"note": "keep this source"},
    )
    assert response.status_code == 302

    config = library_with_results.application.config["CENTRE"]
    store = ItemStore(config.intel_db)
    try:
        kept = {
            row["item"].id: row
            for row in store.list_reference()
        }[item_id]
        actions = store.list_library_actions_for_subjects([("item", item_id)])
    finally:
        store.close()
    assert kept["reference_note"] == "keep this source"
    assert actions[("item", item_id)][0]["action_kind"] == "keep"
    assert actions[("item", item_id)][0]["delivery_state"] == "succeeded"
    assert actions[("item", item_id)][0]["receipt"] == f"reference:{item_id}"

    detail = library_with_results.get(
        f"/library?kind=all&sel=source:item:{item_id}&view=detail"
    ).data.decode()
    assert "<strong>Keep as reference</strong>" in detail
    assert f"reference:{item_id}" in detail


def test_library_exact_source_detail_bypasses_caps_without_changing_shelf(
    library_with_results, monkeypatch
):
    from centre.views import library as library_view
    from intel.schema import IntelItem
    from intel.store import ItemStore

    client = library_with_results
    config = client.application.config["CENTRE"]
    item_id = IntelItem(
        source="telegram",
        source_kind="telegram",
        native_id="pk1",
        title="Kept with an offer",
        url="https://example.com/kept-with-an-offer",
    ).id
    kept = client.post(
        f"/library/{item_id}/keep",
        data={"note": "Exact reference note outside the shelf window"},
    )
    assert kept.status_code == 302
    store = ItemStore(config.intel_db)
    try:
        store.add_brief(
            item_id,
            "**Brief** — exact persisted opening.\n\n"
            + "Detailed persisted evidence. " * 300
            + "\n\nExact persisted ending beyond the preview.",
        )
        decoy = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="window-decoy",
            title="Window decoy",
            url="https://example.com/window-decoy",
        )
        store.upsert_item(decoy)
        store.add_brief(decoy.id, "Unrelated newest brief.")
        store.keep(decoy.id, "Unrelated newest reference.")
    finally:
        store.close()
    monkeypatch.setattr(library_view, "_BRIEF_LIMIT", 1)
    monkeypatch.setattr(library_view, "_REF_LIMIT", 1)

    filters = {"kind": "all", "source": "rss", "q": "Window decoy"}
    shelf = client.get("/library", query_string=filters).data.decode()
    assert "Window decoy" in shelf
    assert "Kept with an offer" not in shelf
    assert '<span class="facet-note">1 of 1 ·' in shelf

    response = client.get(
        "/library",
        query_string={
            **filters,
            "sel": f"source:item:{item_id}",
            "view": "detail",
        },
    )
    assert response.status_code == 200
    html = response.data.decode()
    rows, detail = html.split(
        '<article class="library-detail" aria-label="Selected Library detail">', 1
    )
    assert '<span class="facet-note">1 of 1 ·' in rows
    assert '<option value="rss" selected>' in rows
    assert 'name="q" value="Window decoy"' in rows
    assert f"sel=source:item:{decoy.id}" in rows
    assert f"sel=source:item:{item_id}" not in rows
    assert "Kept with an offer" in detail
    assert "exact persisted opening." in detail
    assert "Exact persisted ending beyond the preview." in detail
    assert "Exact reference note outside the shelf window" in detail
    assert "Unrelated newest brief." not in detail
    assert "Unrelated newest reference." not in detail
    assert 'class="badge badge-kept">reference</span>' in detail
    assert 'action="/library/action/send"' in detail
    assert 'action="/library/action/track"' not in detail
    assert 'name="subject_kind" value="item"' in detail
    assert f'name="subject_id" value="{item_id}"' in detail
    assert "Save note" in detail and "Remove reference" in detail
    assert "Inbox: tool" in detail and "Inbox: opportunity" in detail
    assert "<strong>Keep as reference</strong>" in detail
    assert f"reference:{item_id}" in detail


def test_library_exact_raw_source_detail_renders_full_text_without_brief(seeded):
    from intel.schema import IntelItem
    from intel.store import ItemStore

    client, *_ = seeded
    config = client.application.config["CENTRE"]
    item = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="raw-detail",
        title="Raw source outside every brief shelf",
        url="https://example.com/raw-detail",
        text=(
            "Raw source opening.\n\n"
            + "Original source evidence. " * 300
            + "\n\nRaw source ending beyond the preview."
        ),
        summary="Short summary must not replace the full source.",
    )
    store = ItemStore(config.intel_db)
    try:
        store.upsert_item(item)
    finally:
        store.close()
    assert item.title not in client.get("/library?kind=all").data.decode()

    response = client.get(
        f"/library?kind=all&sel=source:item:{item.id}&view=detail"
    )
    assert response.status_code == 200
    html = response.data.decode()
    assert item.title in html
    assert "Raw source opening." in html
    assert "Raw source ending beyond the preview." in html
    assert 'action="/library/action/send"' in html
    assert f'name="subject_id" value="{item.id}"' in html


def test_library_exact_missing_source_record_returns_404(seeded):
    client, *_ = seeded
    response = client.get(
        "/library",
        query_string={"kind": "all", "sel": "source:item:missing-source", "view": "detail"},
    )
    assert response.status_code == 404


@pytest.fixture
def research_library(tmp_path):
    """Four filed deliberate saves: two share a filing name (one Research subject), one shares
    the subject name on a different destination, and one is an older separate subject."""
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    def filed_save(
        native_id: str,
        *,
        name: str,
        category: str,
        filing_type: str,
        source_url: str,
        source_date: str,
    ) -> IntelItem:
        item = IntelItem(
            source="x-bookmark",
            source_kind="x_bookmark",
            native_id=native_id,
            title=name,
            url=source_url,
        )
        item.author = "@example_author"
        item.enrichment["filing"] = {
            "name": name,
            "category": category,
            "type": filing_type,
            "what_it_is": f"What {name} is.",
            "why_it_matters": f"Why {name} matters.",
            "how_to_capitalise": f"Use {name} carefully.",
            "investigation_notes": f"Evidence notes for {name}.",
            "risk_notes": f"Risks for {name}.",
            "confidence": "Observed" if filing_type == "Tool" else "Claimed",
            "flag": False,
            "flag_reason": "",
            "source_url": source_url,
            "source_date": source_date,
        }
        return item

    store = ItemStore(config.intel_db)
    for item in (
        filed_save(
            "router-old",
            name="Delta router updated",
            category="Security",
            filing_type="Strategy",
            source_url="https://research.example/router-old",
            source_date="2026-09-04",
        ),
        filed_save(
            "router-new",
            name="Delta router updated",
            category="Security",
            filing_type="Tool",
            source_url="https://research.example/router-new",
            source_date="2026-09-06",
        ),
        filed_save(
            "technology",
            name="Delta router updated",
            category="AI & agents",
            filing_type="Reference",
            source_url="https://research.example/technology",
            source_date="2026-09-06",
        ),
        filed_save(
            "old-signal",
            name="Older unchanged signal",
            category="Security",
            filing_type="Reference",
            source_url="https://research.example/older",
            source_date="2026-09-05",
        ),
    ):
        store.upsert_item(item)
        store.add_brief(item.id, f"Saved analysis of {item.title}.", kind="save")
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client


def test_research_subject_identity_dedupes_provenance(research_library):
    html = research_library.get(
        "/library?kind=research&destination=security").data.decode().replace("&amp;", "&")
    assert "Delta router updated" in html
    assert html.count("sel=research:security:name:delta+router+updated") == 1
    assert "https://research.example/technology" not in html
    assert "https://research.example/router-new" in html
    assert "https://research.example/router-old" in html
    assert "Confidence: Observed" in html

    technology_detail = research_library.get(
        "/library?kind=research&destination=all"
        "&sel=research:technology:name:delta%20router%20updated&view=detail"
    ).data.decode()
    assert "https://research.example/technology" in technology_detail
    assert "/library/action/" not in html


def test_research_type_filter_rejects_selection_outside_filtered_results(
    research_library,
):
    html = research_library.get(
        "/library?kind=research&destination=all&type=Reference"
        "&sel=research:security:name:delta+router+updated&view=detail"
    ).data.decode()
    assert "https://research.example/technology" in html
    assert "https://research.example/router-new" not in html
    assert 'value=\"Reference\" selected' in html


def test_research_uses_filing_date_for_updated_column_and_sort(research_library):
    html = research_library.get("/library?kind=research&destination=security").data.decode()
    assert '<span>Updated</span>' in html
    assert '<time datetime="2026-09-06">2026-09-06</time>' in html
    assert html.index("Delta router updated") < html.index("Older unchanged signal")


def test_glance_bullets_derivation():
    from centre.views.library import glance_bullets

    # old-era labelled line: the label prefix is stripped, its body prose is KEPT
    md = (
        "**What it is** — A scanner for finding bugs in agents. It runs nightly on the fleet! "
        "Third sentence with more. Fourth should be cut.\n\nNext paragraph never reached."
    )
    bullets = glance_bullets(md)
    assert bullets[0] == "A scanner for finding bugs in agents."
    assert bullets[1] == "It runs nightly on the fleet!"
    assert len(bullets) == 3 and "Fourth" not in " ".join(bullets)
    # no brief -> condensed fallback; nothing at all -> empty
    assert glance_bullets("", "Dense one-liner from the scorer.") == [
        "Dense one-liner from the scorer."
    ]
    assert glance_bullets("", "") == []


def test_nav_links_live(seeded):
    client, *_ = seeded
    html = client.get("/inbox").data.decode()
    assert "/today" in html and "/library" in html
    assert "nav-soon" not in html
