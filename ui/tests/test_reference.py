"""Reference and linked-result behaviour on the merged Library surface.

The Library owns source-level Reference stamps. Linked Inbox results keep their own review and
action state; the shelf links to them instead of exposing a second set of action controls.
"""

import pytest

from centre import create_app
from centre.db import CentreDB
from centre.intel_bridge import _wire
from conftest import make_config


@pytest.fixture
def ref_app(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import InboxResultDraft, IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    # 1) a kept source: persisted brief, topic tag, linked Inbox result/evidence, and keep-note
    ugc = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="ugc1",
        title="Ask Studio stored prompt injection",
        url="https://example.com/ask-studio-injection",
    )
    ugc.provenance["topic_tag"] = "vuln-research"
    ugc.enrichment["condensed"] = (
        "A UGC-ingesting assistant leaks context via stored injection."
    )
    store.upsert_item(ugc)
    analysis = store.record_item_analysis(
        ugc.id,
        brief_md="**Pattern** — stored injection in UGC-ingesting AI assistants; "
        "link-exfil and platform-trust confusion follow.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="tool",
                domain="ai",
                subject_identity="ugc-injection",
                title="UGC injection",
                body="offer body",
                decision_question="Should we add UGC injection tests to content ingestion?",
                admission_reason="Stored prompt injection is a concrete content-ingestion risk.",
            )
        ],
    )
    evidence = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="ugc-evidence",
        title="Supporting report",
        url="https://evidence.example/a",
    )
    store.upsert_item(evidence)
    store.record_item_analysis(
        evidence.id,
        brief_md="Supporting analysis.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="tool",
                domain="ai",
                subject_identity="ugc-injection",
                title="UGC injection",
                body="supporting body",
                decision_question="Should we add UGC injection tests to content ingestion?",
                admission_reason="Supporting evidence confirms the content-ingestion risk.",
            )
        ],
    )
    store._conn.execute("DELETE FROM briefs WHERE item_id = ?", (evidence.id,))
    store._conn.commit()
    assert analysis["result_ids"]
    store.keep(ugc.id, "vuln-class pattern worth a write-up")

    # 2) a directly-kept bookmark: no brief, no proposal, no condensed — the graceful-missing case
    raw = IntelItem(
        source="x-bookmark",
        source_kind="x_bookmark",
        native_id="raw1",
        title="Raw bookmark, no writeup",
        url="https://x.com/status/1",
    )
    raw.provenance["topic_tag"] = "finance"
    store.upsert_item(raw)
    store.keep(raw.id, "")

    # 3) an un-kept item — must never surface (no brief, not kept)
    unkept = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="unkept1",
        title="Not kept at all",
        url="https://example.com/nope",
    )
    store.upsert_item(unkept)
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client, config, ugc.id, raw.id


def test_lists_kept_items_in_archive(ref_app):
    client, *_ = ref_app
    html = client.get("/library?kind=all").data.decode()
    assert "Ask Studio stored prompt injection" in html
    assert "Raw bookmark, no writeup" in html
    assert "Not kept at all" not in html
    assert "2 items" in html
    assert "reference" in html


def test_kept_source_links_to_inbox_result_from_archive_detail(ref_app):
    client, _, ugc_id, _ = ref_app
    detail = _archive_detail(client, ugc_id).replace("&amp;", "&")
    assert "Open result" in detail
    assert "sel=inbox:" in detail
    assert "scope=archive" not in detail
    assert "Inbox: tool" in detail
    assert "Queue" not in detail and "My to-do" not in detail


def test_library_send_writes_the_repo_todo_with_notes_and_a_stable_subject(ref_app, monkeypatch):
    client, config, ugc_id, _raw_id = ref_app
    from intel import project_delivery
    from intel.project_delivery import ProjectDiscovery, ProjectTarget
    from intel.store import ItemStore

    monkeypatch.setattr(project_delivery, "LOCAL_HOST", "workstation")

    project = config.projects_root / "homelab"
    (project / ".git").mkdir(parents=True)
    target = ProjectTarget(key="workstation:homelab", name="homelab", host="workstation", root=config.projects_root)
    monkeypatch.setattr(
        "centre.views.library.active_project_targets",
        lambda _config, **_kw: ProjectDiscovery(targets=(target,), errors={}),
    )
    detail = _archive_detail(client, ugc_id)
    assert 'action="/library/action/send"' in detail
    assert 'name="note" maxlength="500"' in detail
    assert 'name="subject_kind" value="item"' in detail
    assert f'name="subject_id" value="{ugc_id}"' in detail
    assert 'value="workstation:homelab"' in detail
    assert 'value="server:old-homelab"' not in detail
    assert 'action="/inbox/result/' not in detail
    data = {
        "subject_kind": "item",
        "subject_id": ugc_id,
        "destination": target.key,
        "kind": "all",
        "sel": f"source:item:{ugc_id}",
        "view": "detail",
        "note": "Capture this request",
    }
    response = client.post("/library/action/send", data=data)
    assert response.status_code == 302
    assert "kind=all" in response.headers["Location"]
    assert "view=detail" in response.headers["Location"]
    # an operator send: the repo's own docs/TODO.md, never its WIRELINE.md
    todo = project / "docs" / "TODO.md"
    text = todo.read_text("utf-8")
    assert text.startswith("## From Wireline\n\n- [ ] **")
    assert "\n  Operator note " in text and ": Capture this request\n" in text
    data["note"] = "Updated request"
    for _ in range(2):
        assert client.post("/library/action/send", data=data).status_code == 302
    text = todo.read_text("utf-8")
    assert "Ask Studio stored prompt injection" in text
    assert text.count(": Updated request\n") == 1
    assert text.count(": Capture this request\n") == 1  # append-only: earlier notes stay
    assert text.count("<!-- wireline-todo:library:") == 1
    assert not (project / "docs" / "WIRELINE.md").exists()

    store = ItemStore(config.intel_db)
    try:
        [action] = store.list_library_actions_for_subjects([("item", ugc_id)])[("item", ugc_id)]
        assert action["action_kind"] == "send_candidate"
        assert action["destination"] == "todo:workstation:homelab"
        assert action["delivery_state"] == "succeeded"
        linked = store.get_inbox_results_for_items([ugc_id])[ugc_id]
        assert linked[0]["review_state"] == "new"
        kept = next(row for row in store.list_reference() if row["item"].id == ugc_id)
        assert kept["reference_note"] == "vuln-class pattern worth a write-up"
    finally:
        store.close()
    detail = _archive_detail(client, ugc_id)
    assert "<strong>Send to project</strong>" in detail
    assert "workstation:homelab/docs/TODO.md#wireline-todo:library:" in detail


def test_retired_library_actions_are_unavailable_but_historic_receipts_remain(ref_app, tmp_path):
    client, config, ugc_id, _raw_id = ref_app
    from intel.store import ItemStore

    personal = tmp_path / "personal-todo.md"
    personal.write_text("# Original personal notes\n", encoding="utf-8")
    ideas = tmp_path / "project-ideas.md"
    ideas.write_text("# Original ideas\n", encoding="utf-8")
    store = ItemStore(config.intel_db)
    try:
        for kind, destination, path in (
            ("track", "personal-todo", personal),
            ("queue", "project-ideas", ideas),
        ):
            action = store.request_library_action("item", ugc_id, kind, destination=destination)
            store.transition_library_action(
                action.id, state="succeeded", actor="operator", receipt=f"file:{path}"
            )
    finally:
        store.close()
    for action in ("track", "project_idea"):
        assert client.post(
            f"/library/action/{action}", data={"subject_kind": "item", "subject_id": ugc_id}
        ).status_code == 404
    detail = _archive_detail(client, ugc_id)
    assert 'action="/library/action/track"' not in detail
    assert 'action="/library/action/project_idea"' not in detail
    assert "<strong>Add to my to-do</strong>" in detail
    assert "<strong>Park as project idea</strong>" in detail
    assert f"file:{personal}" in detail
    assert f"file:{ideas}" in detail
    assert personal.read_text("utf-8") == "# Original personal notes\n"
    assert ideas.read_text("utf-8") == "# Original ideas\n"


def test_brief_entries_get_reference_and_result_links(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import InboxResultDraft, IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    plain = IntelItem(
        source="x-bookmark",
        source_kind="x_bookmark",
        native_id="fav1",
        title="HTML video demo",
        url="https://x.com/status/fav1",
    )
    offered = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="off1",
        title="Result-bearing brief",
        url="https://example.com/off1",
    )
    for it in (plain, offered):
        store.upsert_item(it)
    store.add_brief(plain.id, "A save write-up.", kind="save")
    outcome = store.record_item_analysis(
        offered.id,
        brief_md="A brief.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="tool",
                domain="ai",
                subject_identity="off1",
                title="Adopt it",
                body="r",
                suggested_destination="homelab",
                decision_question="Should we adopt the tool from Result-bearing brief?",
                admission_reason="The tool is a concrete candidate for the homelab workflow.",
            )
        ],
    )
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    plain_detail = _archive_detail(client, plain.id)
    assert f"/library/{plain.id}/keep" in plain_detail
    assert "Keep as reference" in plain_detail
    offered_detail = _archive_detail(client, offered.id).replace("&amp;", "&")
    assert f"sel={outcome['result_ids'][0]}" in offered_detail
    assert "Open result" in offered_detail
    assert "/approve" not in offered_detail and "/todo" not in offered_detail

    r = client.post(f"/library/{plain.id}/keep", data={"note": "love this"})
    assert r.status_code == 302 and "/library" in r.headers["Location"]
    store = ItemStore(config.intel_db)
    kept = {row["item"].id: row["reference_note"] for row in store.list_reference()}
    store.close()
    assert kept.get(plain.id) == "love this"
    assert f"/library/{plain.id}/keep" not in _archive_detail(client, plain.id)


def test_library_shows_linked_result_states_and_destinations(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import InboxResultDraft, IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    seen = IntelItem(
        source="x-list",
        source_kind="x_list",
        native_id="ap1",
        title="actually great and free",
        url="https://x.com/status/ap1",
    )
    dismissed = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="pe1",
        title="Dismissed result item",
        url="https://example.com/pe1",
    )
    plain = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="pl1",
        title="Plain briefed item",
        url="https://example.com/pl1",
    )
    for item in (seen, dismissed, plain):
        store.upsert_item(item)
    seen_outcome = store.record_item_analysis(
        seen.id,
        brief_md="A write-up.",
        brief_kind="save",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="tool",
                domain="finance",
                subject_identity="seen-result",
                title="Adopt the free thing",
                body="r",
                suggested_destination="homelab",
                decision_question="Should we adopt the free thing?",
                admission_reason="The free tool is a concrete workflow improvement to evaluate.",
            )
        ],
    )
    dismissed_outcome = store.record_item_analysis(
        dismissed.id,
        brief_md="Another write-up.",
        brief_kind="brief",
        source_intent="curated_feed",
        drafts=[
            InboxResultDraft(
                category="method",
                domain="finance",
                subject_identity="dismissed-result",
                title="Dismiss this",
                body="r",
                decision_question="Should we adopt the method from Dismissed result item?",
                admission_reason="The method is a concrete workflow option to evaluate.",
            )
        ],
    )
    store.add_brief(plain.id, "No result here.", kind="brief")
    store.set_inbox_review_state(seen_outcome["result_ids"][0], "seen")
    store.set_inbox_review_state(
        dismissed_outcome["result_ids"][0], "dismissed", reason="not interested"
    )
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    seen_detail = _archive_detail(client, seen.id).replace("&amp;", "&")
    assert "Inbox: tool" in seen_detail and "seen" in seen_detail
    assert "→ homelab" in seen_detail
    assert f"sel={seen_outcome['result_ids'][0]}" in seen_detail
    dismissed_detail = _archive_detail(client, dismissed.id)
    assert "Inbox: method" in dismissed_detail and "dismissed" in dismissed_detail
    assert "Open result" not in _archive_detail(client, plain.id)


def test_reading_layout_renders_brief_note_tags_and_evidence(ref_app):
    client, _, ugc_id, _ = ref_app
    detail = _archive_detail(client, ugc_id)
    assert "stored injection in UGC-ingesting AI assistants" in detail
    assert "vuln-class pattern worth a write-up" in detail
    assert "Why I referenced this" in detail
    assert "vuln-research" in detail
    assert "evidence 1" in detail


def _archive_detail(client, item_id: str) -> str:
    return client.get(
        f"/library?kind=all&sel=source:item:{item_id}&view=detail"
    ).data.decode()


def test_missing_brief_is_graceful(ref_app):
    client, _, _, raw_id = ref_app
    assert "Referenced without a writeup" in _archive_detail(client, raw_id)


def test_kept_kind_filter(ref_app):
    client, *_ = ref_app
    kept = client.get("/library?kind=kept").data.decode()
    assert "Ask Studio stored prompt injection" in kept
    assert "Raw bookmark, no writeup" in kept
    # no briefs/saves seeded → those kinds are empty against a non-empty shelf
    briefs = client.get("/library?kind=brief").data.decode()
    assert "Nothing matches those filters" in briefs


def test_tag_facet_filters(ref_app):
    client, *_ = ref_app
    only_vuln = client.get(
        "/library?kind=all&tag=vuln-research"
    ).data.decode()
    assert "Ask Studio stored prompt injection" in only_vuln
    assert "Raw bookmark, no writeup" not in only_vuln
    assert "1 of 2" in only_vuln


def test_source_facet_filters(ref_app):
    client, *_ = ref_app
    only_bookmark = client.get(
        "/library?kind=all&source=x_bookmark"
    ).data.decode()
    assert "Raw bookmark, no writeup" in only_bookmark
    assert "Ask Studio stored prompt injection" not in only_bookmark


def test_text_search_over_brief(ref_app):
    client, *_ = ref_app
    hit = client.get("/library?kind=all&q=stored%20injection").data.decode()
    assert "Ask Studio stored prompt injection" in hit
    assert "Raw bookmark, no writeup" not in hit
    miss = client.get("/library?kind=all&q=zzz-nothing-here").data.decode()
    assert "Nothing matches those filters" in miss


def test_text_search_matches_the_reference_note_alone(ref_app):
    client, _config, ugc_id, raw_id = ref_app
    query = "/library?kind=all&q=zebra-ledger"
    assert "Raw bookmark, no writeup" not in client.get(query).data.decode()

    r = client.post(f"/library/{raw_id}/note", data={"note": "zebra-ledger heuristic"})
    assert r.status_code == 302
    hit = client.get(query).data.decode()
    assert "Raw bookmark, no writeup" in hit
    assert "Ask Studio stored prompt injection" not in hit


def test_kept_note_can_be_edited_and_cleared_without_unkeeping(ref_app):
    client, config, ugc_id, _raw_id = ref_app
    from intel.store import ItemStore

    detail = _archive_detail(client, ugc_id)
    assert f"/library/{ugc_id}/note" in detail
    assert 'value="vuln-class pattern worth a write-up"' in detail
    assert "Clear note" in detail

    r = client.post(
        f"/library/{ugc_id}/note",
        data={"note": "  <i>sharper</i> reason  ", "kind": "all", "view": "detail"},
    )
    assert r.status_code == 302 and "/library" in r.headers["Location"]
    detail = _archive_detail(client, ugc_id)
    assert 'value="&lt;i&gt;sharper&lt;/i&gt; reason"' in detail
    assert "<i>sharper</i>" not in detail

    assert client.post(
        f"/library/{ugc_id}/note", data={"note": "ignored", "clear": "1"}
    ).status_code == 302
    store = ItemStore(config.intel_db)
    kept = {row["item"].id: row["reference_note"] for row in store.list_reference()}
    store.close()
    assert kept[ugc_id] == ""
    detail = _archive_detail(client, ugc_id)
    assert "Why I referenced this" not in detail
    assert "Clear note" not in detail
    assert "Remove reference" in detail


def test_unkeep_removes_reference_without_changing_linked_result(ref_app):
    client, config, ugc_id, raw_id = ref_app
    r = client.post(f"/library/{ugc_id}/unkeep")
    assert r.status_code == 302
    detail = _archive_detail(client, ugc_id)
    assert "vuln-class pattern worth a write-up" not in detail
    assert "brief" in detail
    assert "Open result" in detail
    assert "Raw bookmark, no writeup" in client.get(
        "/library?kind=all"
    ).data.decode()
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    results = store.get_inbox_results_for_items([ugc_id])[ugc_id]
    refs = {row["item"].id for row in store.list_reference()}
    store.close()
    assert len(results) == 1 and results[0]["review_state"] == "new"
    assert ugc_id not in refs


def test_unkeep_direct_bookmark_without_proposal(ref_app):
    client, config, ugc_id, raw_id = ref_app
    # raw bookmark has no proposal — unkeep must still clear the stamp without erroring
    assert client.post(f"/library/{raw_id}/unkeep").status_code == 302
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    refs = {r["item"].id for r in store.list_reference()}
    store.close()
    assert raw_id not in refs


def test_reference_url_redirects_to_library(ref_app):
    client, *_ = ref_app
    r = client.get("/reference")  # old link → 301 permanent redirect
    assert r.status_code == 301
    assert r.headers["Location"].endswith("/library?kind=kept")


def test_empty_state(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.store import ItemStore

    ItemStore(config.intel_db).close()  # empty store, tables exist
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    assert b"No research subjects" in client.get("/library?kind=research").data
    assert b"Your library is empty" in client.get("/library").data
    assert b"Your library is empty" in client.get("/library?kind=all").data
