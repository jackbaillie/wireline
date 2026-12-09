"""Flask integration contracts for the unified result Inbox."""

from __future__ import annotations

from html.parser import HTMLParser
import json
import re

import pytest

from centre import create_app

from centre.db import CentreDB
from centre.intel_bridge import _wire
from conftest import make_config

ASYNC_HEADERS = {"X-Command-Centre-Async": "inbox", "Accept": "application/json"}
TOOL_TEXT = """# Retry with backoff

Retry a bounded number of times, then return the real error.
"""


def _draft(
    category: str,
    subject: str,
    *,
    domain: str = "finance",
    destination: str = "",
    kind: str = "new",
    importance: str = "medium",
    decision: str = "",
):
    from intel.schema import InboxResultDraft

    return InboxResultDraft(
        category=category,
        domain=domain,
        importance=importance,
        subject_identity=subject,
        title=f"Review {subject}",
        body=f"{subject} is a concrete {category.replace('_', ' ')} result. Review the evidence before acting.",
        decision_question=decision
        or f"Should we put {subject} to work on the operator's projects?",
        result_kind=kind,
        route_mode="manual",
        suggested_destination=destination,
        claim_status="unverified",
        claim_text=f"The source makes a claim about {subject}.",
        admission_reason=f"{subject} is a concrete {category.replace('_', ' ')} worth reviewing.",
    )


def _add_result(
    store,
    *,
    native_id: str,
    category: str,
    subject: str,
    source_kind: str = "rss",
    source: str = "rss",
    domain: str = "finance",
    destination: str = "",
    text: str | None = None,
    intent: str = "curated_feed",
    importance: str = "medium",
    decision: str = "",
):
    from intel.schema import IntelItem

    item = IntelItem(
        source=source,
        source_kind=source_kind,
        native_id=native_id,
        title=f"Source for {subject}",
        summary=f"{subject} summary from the original item.",
        url=f"https://example.test/{native_id}",
        text=text,
    )
    store.upsert_item(item)
    result_id = store.record_item_analysis(
        item.id,
        f"Brief for {subject}",
        [
            _draft(
                category,
                subject,
                domain=domain,
                destination=destination,
                importance=importance,
                decision=decision,
            )
        ],
        brief_kind="save" if source_kind == "x_bookmark" else "brief",
        source_intent=intent,
    )["result_ids"][0]
    return item.id, result_id


def _write_project_map(config, *active: str, dormant: tuple[str, ...] = ()) -> None:
    """The routing map the pickers read: ``{name: description}`` plus parked ``_dormant``."""
    config.projects_map_path.parent.mkdir(parents=True, exist_ok=True)
    config.projects_map_path.write_text(
        json.dumps(
            {
                **{name: f"{name} routes repo notes." for name in active},
                "_dormant": {name: f"{name} is parked." for name in dormant},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def inbox_app(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    ids = {}
    ids["tool_item"], ids["tool"] = _add_result(
        store,
        native_id="tool",
        category="tool",
        subject="FooTool",
        destination="wireline",
        text=TOOL_TEXT,
        importance="high",
        decision="Should we test FooTool against an existing scanner?",
    )
    # a second source for the same subject: it attaches to the tool result as supporting evidence
    ids["tool_second_item"], _ = _add_result(
        store,
        native_id="tool-again",
        category="tool",
        subject="FooTool",
        source="supporting-feed",
        destination="wireline",
    )
    ids["learning_item"], ids["learning"] = _add_result(
        store,
        native_id="learning",
        category="learning",
        subject="Queue discipline",
        source_kind="x_bookmark",
        source="x-bookmark",
        domain="finance",
        destination="inspector",
        intent="saved_by_operator",
    )
    ids["method_item"], ids["method"] = _add_result(
        store,
        native_id="method",
        category="method",
        subject="Bounded retries",
        importance="low",
    )
    ids["opportunity_item"], ids["opportunity"] = _add_result(
        store,
        native_id="opportunity",
        category="opportunity",
        subject="Local model release",
        domain="finance",
    )
    ids["change_item"], ids["change"] = _add_result(
        store,
        native_id="change",
        category="project_change",
        subject="Wireline schema change",
        destination="wireline",
    )
    ids["nonmarket_item"], ids["nonmarket"] = _add_result(
        store,
        native_id="generic-agent-tool",
        category="tool",
        subject="Generic agent helper",
        domain="ai",
    )
    ids["archived_item"], ids["archived"] = _add_result(
        store,
        native_id="archived",
        category="tool",
        subject="ArchivedTool",
    )
    # an archived card that never recorded a decision question
    store._conn.execute(
        "UPDATE inbox_results SET archived_at = ?, archived_reason = 'test-archive', "
        "decision_question = '' WHERE id = ?",
        ("2026-08-08T01:00:00+00:00", ids["archived"]),
    )
    store._conn.commit()
    store.close()

    (config.projects_root / "wireline" / "docs").mkdir(parents=True)
    (config.projects_root / "wireline" / ".git").mkdir()
    (config.projects_root / "wireline" / "docs" / "WIRELINE.md").write_text(
        "# TODO\n\n## High\n\n- [ ] Existing operator item\n", encoding="utf-8"
    )
    (config.projects_root / "inspector" / "docs").mkdir(parents=True)
    (config.projects_root / "inspector" / ".git").mkdir(parents=True)
    # the send pickers offer only ACTIVE routing-map projects that discovery resolved
    _write_project_map(config, "wireline", "inspector")

    db = CentreDB(config.centre_db)
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    return client, config, db, ids


def _post(client, result_id: str, action: str, **data):
    return client.post(f"/inbox/result/{result_id}/{action}", data=data)


class _FormReader(HTMLParser):
    """Every <form> in a fragment: its action and the fields a browser would actually submit."""

    def __init__(self):
        super().__init__()
        self.forms: list[dict] = []
        self._open: dict | None = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "form":
            self._open = {
                "action": attributes.get("action", ""),
                "method": (attributes.get("method") or "get").lower(),
                "fields": {},
            }
            self.forms.append(self._open)
        elif tag == "input" and self._open is not None and attributes.get("name"):
            self._open["fields"][attributes["name"]] = attributes.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self._open = None


def _forms(fragment: str) -> list[dict]:
    reader = _FormReader()
    reader.feed(fragment)
    return reader.forms


def _row(html: str, result_id: str) -> str:
    """One list row's markup: from its card marker to the next card (or the detail pane)."""
    after = html.split(f'data-result-id="{result_id}"', 1)[1]
    return after.split("data-inbox-card", 1)[0].split('<div class="ibx-detail"', 1)[0]


def _has_row(html: str, result_id: str) -> bool:
    return f'data-result-id="{result_id}"' in html


def _count(html: str, key: str) -> int:
    return int(html.split(f'data-inbox-count="{key}">', 1)[1].split("<", 1)[0])


def _quick_form(html: str, result_id: str, verb: str) -> dict:
    """The row's quick control for one verb — asserted to exist exactly once."""
    matching = [
        form
        for form in _forms(_row(html, result_id))
        if form["action"].endswith(f"/inbox/result/{result_id}/{verb}")
    ]
    assert len(matching) == 1, f"expected one quick {verb} form, got {len(matching)}"
    return matching[0]


def test_inbox_renders_one_result_feed_with_category_and_sources(inbox_app):
    client, _config, _db, ids = inbox_app
    response = client.get(f"/inbox?sel={ids['tool']}&view=detail")
    html = response.data.decode()

    assert response.status_code == 200
    assert "Review FooTool" in html
    assert "Tools" in html and "Learning" in html and "Methods" in html
    assert "Opportunities" in html and "Changes" in html
    assert "Supporting sources (1)" in html
    assert "Source for FooTool" in html
    assert "from a source you curated" in html
    assert "not verified" in html
    assert "wireline" in html
    # The proposal era is gone: no priority, no overflow, no expiry. "Approve" is NOT part of
    # that vocabulary any more — it is the row's one-click apply of an already-suggested project
    # — so it is checked for what it does (see the quick-control tests) rather than banned here.
    assert "priority" not in html.lower()
    assert "overflow" not in html.lower()
    assert "expire" not in html.lower()


def test_every_category_uses_one_common_action_menu(inbox_app):
    client, _config, _db, ids = inbox_app
    expected = {
        "send": "Send to project",
        "keep": "Keep as reference",
    }

    for result_name in ("tool", "learning", "method", "opportunity", "change"):
        result_id = ids[result_name]
        html = client.get(f"/inbox?sel={result_id}&view=detail").data.decode()
        detail = html.split('<div class="ibx-detail"', 1)[1]
        assert f"/inbox/result/{result_id}/choose" in detail
        for verb, label in expected.items():
            assert f'<option value="{verb}"' in detail
            assert label in detail
            assert f"/inbox/result/{result_id}/{verb}" not in detail
        for removed in ("track", "project_idea", "seen", "improve", "install", "uninstall"):
            assert f'<option value="{removed}"' not in detail
            assert f"/inbox/result/{result_id}/{removed}" not in detail
        for label in ("Add to my to-do", "Park as project idea", "No action", "Install skill"):
            assert label not in detail


def test_action_chooser_is_available_only_for_active_results(inbox_app):
    client, _config, _db, ids = inbox_app

    active = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    chooser = active.split('<form class="act-choose"', 1)[1].split("</form>", 1)[0]
    send_option = chooser.split('<option value="send"', 1)[1].split("</option>", 1)[0]
    destination = chooser.split('name="destination"', 1)[1].split("</select>", 1)[0]

    assert " selected>" in send_option
    assert 'value="server:wireline" selected' in destination
    assert '<button class="btn btn-primary" type="submit">Apply</button>' in chooser
    assert '<option value="keep"' in chooser
    assert 'name="send_note"' in chooser and 'name="reference_note"' in chooser

    archived = client.get(
        f"/inbox?scope=archive&sel={ids['archived']}&view=detail"
    ).data.decode()
    assert "Review ArchivedTool" in archived
    assert 'class="act-choose"' not in archived
    assert 'class="li-quick"' not in archived
    assert "<form" not in archived.split('<article class="detail"', 1)[1]


def test_project_dropdown_uses_host_keys_and_canonical_studio_once(
    inbox_app,
    monkeypatch,
):
    client, config, _db, ids = inbox_app
    from intel import project_delivery

    _write_project_map(config, "wireline", "studio")

    targets = (
        project_delivery.ProjectTarget(
            "server:wireline",
            "wireline",
            "server",
            config.projects_root / "wireline",
        ),
        project_delivery.ProjectTarget(
            "workstation:studio",
            "studio",
            "workstation",
            "/opt/projects/studio",
            "workstation",
        ),
    )
    monkeypatch.setattr(
        project_delivery,
        "discover_project_targets",
        lambda *args, **kwargs: project_delivery.ProjectDiscovery(
            targets,
            {"backup-host": "SSH discovery timed out"},
        ),
    )

    html = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    assert html.count('value="workstation:studio"') == 1
    assert 'value="server:studio"' not in html
    assert "studio (workstation)" in html
    assert 'value="server:wireline" selected' in html
    assert "Could not reach backup-host to list its projects: SSH discovery timed out" in html

    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    try:
        store._conn.execute(
            "UPDATE inbox_results SET suggested_destination = 'studio' WHERE id = ?",
            (ids["tool"],),
        )
        store._conn.commit()
    finally:
        store.close()
    remote = client.get("/inbox").data.decode()
    quick = _quick_form(remote, ids["tool"], "send")
    row = _row(remote, ids["tool"])
    assert quick["fields"]["destination"] == "workstation:studio"
    assert "to studio (workstation)</span>" in row


def test_project_exclusions_apply_to_active_inbox(inbox_app):
    client, config, _db, ids = inbox_app
    excluded = config.projects_root / "kestrel"
    (excluded / ".git").mkdir(parents=True)
    _write_project_map(config, "wireline", "inspector", "kestrel")
    config.project_hosts_config.write_text(
        '{"hosts":{},"canonical_hosts":{},"excluded_repos":["kestrel"]}\n',
        encoding="utf-8",
    )

    html = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    assert 'value="server:kestrel"' not in html
    assert 'value="server:wireline"' in html

    archived = client.get(
        f"/inbox?scope=archive&sel={ids['archived']}&view=detail"
    ).data.decode()
    assert 'value="server:wireline"' not in archived


def test_send_pickers_and_posts_accept_only_active_routing_projects(inbox_app):
    client, config, _db, ids = inbox_app
    for name in ("parked-repo", "stray"):  # real local repos the routing map does not route to
        (config.projects_root / name / "docs").mkdir(parents=True)
        (config.projects_root / name / ".git").mkdir()
        (config.projects_root / name / "docs" / "WIRELINE.md").write_text("# TODO\n", encoding="utf-8")
    _write_project_map(config, "wireline", "inspector", dormant=("parked-repo",))

    assert _post(client, ids["tool"], "keep").status_code == 302  # puts it on the Library shelf
    inbox = client.get(f"/inbox?sel={ids['opportunity']}&view=detail").data.decode()
    library = client.get(
        f"/library?kind=all&sel=source:item:{ids['tool_item']}&view=detail"
    ).data.decode()
    for html in (inbox, library):
        assert 'value="server:wireline"' in html
        assert 'value="server:parked-repo"' not in html and 'value="server:stray"' not in html

    # a stale or hand-built POST cannot route to a parked or unmapped repo
    for name in ("parked-repo", "stray"):
        refused = client.post(
            f"/inbox/result/{ids['change']}/send",
            data={"destination": f"server:{name}"},
            headers=ASYNC_HEADERS,
        )
        assert refused.status_code == 400 and refused.get_json()["ok"] is False
        assert "That project target is unavailable." in refused.get_json()["message"]
        flashed = client.post(
            "/library/action/send",
            data={"subject_kind": "item", "subject_id": ids["tool_item"],
                  "destination": f"server:{name}"},
            follow_redirects=True,
        ).data.decode()
        assert "That project target is unavailable." in flashed
        todo = config.projects_root / name / "docs" / "WIRELINE.md"
        assert todo.read_text(encoding="utf-8") == "# TODO\n"
        assert not (config.projects_root / name / "docs" / "TODO.md").exists()

    # accepting a discovery edits the map; the next request offers it without a restart
    _write_project_map(config, "wireline", "inspector", "parked-repo")
    assert 'value="server:parked-repo"' in client.get(
        f"/inbox?sel={ids['opportunity']}&view=detail"
    ).data.decode()


def test_list_row_is_scanned_by_its_decision_question(inbox_app):
    client, _config, _db, ids = inbox_app
    html = client.get("/inbox").data.decode()
    row = html.split(f'data-result-id="{ids["tool"]}"', 1)[1].split("</div>", 1)[0]

    assert (
        '<p class="li-ask">Should we test FooTool against an existing scanner?</p>'
    ) in row
    # the result title stays: the question says what to decide, the title says what about
    assert "Review FooTool" in row
    assert row.index("Review FooTool") < row.index("li-ask")
    # the question replaces the write-up excerpt rather than stacking on top of it
    assert "li-glance" not in row
    assert "is a concrete tool result" not in row


def test_archived_row_without_a_question_keeps_its_write_up_instead_of_inventing_one(
    inbox_app,
):
    client, _config, _db, ids = inbox_app
    html = client.get(
        f"/inbox?scope=archive&sel={ids['archived']}&view=detail"
    ).data.decode()
    row = html.split(f'data-result-id="{ids["archived"]}"', 1)[1].split("</div>", 1)[0]

    assert "li-ask" not in row
    assert '<p class="li-glance">ArchivedTool is a concrete tool result.' in row

    detail = html.split('class="decision', 1)[1].split("</div>", 1)[0]
    assert "No decision question was recorded for this card." in detail
    assert "Should we" not in detail
    assert 'class="decision is-none"' in html


def test_detail_explains_the_decision_description_reason_and_source_before_actions(
    inbox_app,
):
    client, _config, _db, ids = inbox_app
    html = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    detail = html.split('<div class="ibx-detail"', 1)[1]

    order = [
        detail.index('class="detail-title"'),
        detail.index("Decision ▸"),
        detail.index("Should we test FooTool against an existing scanner?"),
        detail.index("What this is ▸"),
        detail.index("FooTool is a concrete tool result."),
        detail.index("Why this is here ▸"),
        detail.index("FooTool is a concrete tool worth reviewing."),
        detail.index("Came from ▸"),
        detail.index("Source for FooTool"),
        detail.index("FooTool summary from the original item."),
        detail.index("Supporting sources (1)"),
        detail.index('class="acts"'),
    ]
    assert order == sorted(order)
    assert 'name="dismiss_reason"' not in detail
    assert "already knew" not in detail
    assert ">No action<" not in detail
    assert "why (optional) — future analysis learns from this" in detail
    assert "What we learned" not in detail
    assert "Open questions" not in detail
    assert "Confirm it against the operator" not in detail


def test_primary_source_is_open_and_only_supporting_sources_are_collapsed(inbox_app):
    client, _config, _db, ids = inbox_app
    html = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    primary = html.split('<div class="block came-from"', 1)[1].split("</div>", 1)[0]
    supporting = html.split('<details class="sources"', 1)[1].split("</details>", 1)[0]

    assert "Source for FooTool" in primary
    assert "FooTool summary from the original item." in primary
    assert '<details class="sources" data-inbox-sources>' in html
    assert "The source makes a claim about FooTool." in supporting
    assert 'badge-live">first source' not in supporting


def test_single_source_result_has_no_supporting_sources_disclosure(inbox_app):
    client, _config, _db, ids = inbox_app
    html = client.get(f"/inbox?sel={ids['method']}&view=detail").data.decode()

    assert "Came from ▸" in html
    assert "Source for Bounded retries" in html
    assert "Supporting sources (" not in html


def test_decoration_never_invents_a_decision_question():
    from centre.views.inbox import _decorate

    assert _decorate({})["decision_question"] == ""
    assert _decorate({"decision_question": "  Should we adopt it?\n"})[
        "decision_question"
    ] == ("Should we adopt it?")


def _importance_badge(rank: str, label: str) -> str:
    """The exact badge markup: the class that colours it, the word, and the reader-only prefix."""
    return (
        f'<span class="importance importance-{rank}" title="how much this matters">'
        f'<span class="sr-only">importance: </span>{label}</span>'
    )


def test_list_shows_one_importance_badge_per_result_next_to_its_kind(inbox_app):
    client, _config, _db, ids = inbox_app
    html = client.get("/inbox").data.decode()

    # high and low are set on their results; the learning result never asked, so it reads medium.
    assert _importance_badge("high", "High") in html
    assert _importance_badge("medium", "Medium") in html
    assert _importance_badge("low", "Low") in html

    row = html.split(f'data-result-id="{ids["tool"]}"', 1)[1].split("</div>", 1)[0]
    assert row.index('class="cat cat-tool"') < row.index(
        _importance_badge("high", "High")
    )
    assert _importance_badge("low", "Low") not in row


def test_detail_header_shows_the_selected_result_own_importance(inbox_app):
    client, _config, _db, ids = inbox_app

    low = client.get(f"/inbox?sel={ids['method']}&view=detail").data.decode()
    header = low.split('class="detail-meta"', 1)[1].split("</div>", 1)[0]
    assert _importance_badge("low", "Low") in header
    assert header.index('class="cat cat-method"') < header.index('class="importance')

    high = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    high_header = high.split('class="detail-meta"', 1)[1].split("</div>", 1)[0]
    assert _importance_badge("high", "High") in high_header
    assert _importance_badge("low", "Low") not in high_header


def test_unexpected_or_missing_importance_reads_as_medium():
    from centre.views.inbox import _decorate

    assert _decorate({"importance": "URGENT"})["importance_label"] == "Medium"
    assert _decorate({})["importance"] == "medium"
    assert _decorate({"importance": " High "})["importance_label"] == "High"


def test_active_and_archive_filters_use_store_scopes(inbox_app):
    client, _config, _db, ids = inbox_app

    tools = client.get("/inbox?cat=tool").data.decode()
    assert "Review FooTool" in tools
    assert "Review Queue discipline" not in tools
    assert "Review Generic agent helper" in tools
    assert '<option value="ai"' in tools

    agents = client.get(f"/inbox?domain=ai&sel={ids['nonmarket']}&view=detail")
    assert agents.status_code == 200
    assert "Review Generic agent helper" in agents.data.decode()
    assert "Review FooTool" not in agents.data.decode()
    assert f"/inbox/result/{ids['nonmarket']}/choose" in agents.data.decode()

    archived = client.get(
        "/inbox?scope=archive&domain=ai"
    ).data.decode()
    assert "Review Generic agent helper" not in archived
    assert "Review FooTool" not in archived

    saved = client.get("/inbox?review=any&saved=1").data.decode()
    assert "Review Queue discipline" in saved
    assert "Review Bounded retries" not in saved

    source = client.get("/inbox?review=any&source=x_bookmark").data.decode()
    assert "Review Queue discipline" in source
    assert "Review FooTool" not in source

    search = client.get("/inbox?review=any&q=Local+model").data.decode()
    assert "Review Local model release" in search
    assert "Review FooTool" not in search


def test_dismiss_restore_and_async_counts_use_result_id(inbox_app):
    client, config, _db, ids = inbox_app
    learned = config.intel_state_dir / "inbox-feedback.md"

    plain = _post(client, ids["method"], "dismiss")
    assert plain.status_code == 302
    assert not learned.exists()

    dismissed = client.post(
        f"/inbox/result/{ids['learning']}/dismiss",
        data={"note": "needs a local example"},
        headers=ASYNC_HEADERS,
    )
    payload = dismissed.get_json()
    assert dismissed.status_code == 200
    assert payload["ok"] is True
    assert payload["result_id"] == ids["learning"]
    assert payload["counts"]["all"] == 4
    feedback = learned.read_text(encoding="utf-8")
    assert 'Operator reason: "needs a local example"' in feedback
    assert '"title": "Review Queue discipline"' in feedback
    assert "Should we put Queue discipline to work on the operator's projects?" in feedback
    assert "Card-specific reason;" in feedback
    assert "dismissal itself does not reject this subject or future opportunities" in feedback
    assert f"inbox-result-feedback:{ids['learning']}:" in feedback
    assert "Feedback saved. file:" in payload["message"]
    dismissed_html = client.get(
        f"/inbox?review=dismissed&sel={ids['learning']}"
    ).data.decode()
    assert "needs a local example" in dismissed_html
    assert "too thin" not in dismissed_html

    restored = _post(client, ids["learning"], "restore")
    assert restored.status_code == 302
    assert "Review Queue discipline" in client.get("/inbox").data.decode()


def test_resurfaced_card_displays_the_current_decision_and_source(inbox_app):
    client, config, _db, ids = inbox_app
    store = _store(config)
    try:
        store.set_inbox_review_state(ids["opportunity"], "dismissed", reason="expired")
        _item_id, result_id = _add_result(
            store,
            native_id="fresh-release-round",
            category="opportunity",
            subject="Local model release",
            decision="Should we join the newly opened round?",
        )
        assert result_id == ids["opportunity"]
    finally:
        store.close()
    detail = client.get(f"/inbox?sel={result_id}&view=detail").data.decode()
    assert "Should we join the newly opened round?" in detail
    primary = detail.split('<div class="block came-from"', 1)[1].split("</div>", 1)[0]
    assert "https://example.test/fresh-release-round" in primary
    assert "Supporting sources (1)" in detail


def test_removed_verbs_have_no_inbox_route(inbox_app):
    client, config, _db, ids = inbox_app
    for verb in ("track", "project_idea", "seen", "improve"):
        response = client.post(
            f"/inbox/result/{ids['tool']}/{verb}",
            data={"improvement": "x", "destination": "server:wireline"},
            headers=ASYNC_HEADERS,
        )
        assert response.status_code == 404, verb
        chose = client.post(
            f"/inbox/result/{ids['tool']}/choose",
            data={"selected_action": verb},
            headers=ASYNC_HEADERS,
        )
        assert chose.status_code == 400, verb
    assert not (config.intel_state_dir / "inbox-feedback.md").exists()


def test_send_writes_the_repo_todo_with_the_operator_note_and_shows_the_badge(inbox_app):
    client, config, _db, ids = inbox_app
    response = client.post(
        f"/inbox/result/{ids['change']}/choose",
        data={
            "selected_action": "send",
            "destination": "server:wireline",
            "send_note": "  check the\n migration order first ",
            "reference_note": "ignored by send",
        },
        headers=ASYNC_HEADERS,
    )
    assert response.status_code == 200 and response.get_json()["ok"] is True
    assert response.get_json()["message"].startswith("Added to wireline's to-do")
    docs = config.projects_root / "wireline" / "docs"
    todo = docs / "TODO.md"
    text = todo.read_text(encoding="utf-8")
    assert text.startswith("## From Wireline\n\n- [ ] **")
    assert f"<!-- wireline-todo:{ids['change']} -->\n" in text
    assert "\n  Operator note " in text and ": check the migration order first\n" in text
    assert "ignored by send" not in text
    wireline = docs / "WIRELINE.md"  # only automatic routing writes the Wireline list
    assert not wireline.exists() or f"inbox-result:{ids['change']}" not in wireline.read_text("utf-8")
    seen = client.get(f"/inbox?review=seen&sel={ids['change']}").data.decode()
    assert "To-do → wireline" in _row(seen, ids["change"])
    # Dismiss never withdraws a to-do entry, and says so.
    dismissed = client.post(f"/inbox/result/{ids['change']}/dismiss", headers=ASYNC_HEADERS)
    assert "It stays in wireline's to-do." in dismissed.get_json()["message"]
    assert todo.read_text(encoding="utf-8") == text

    too_long = client.post(
        f"/inbox/result/{ids['tool']}/send",
        data={"destination": "server:wireline", "send_note": "x" * 501},
        headers=ASYNC_HEADERS,
    )
    assert too_long.status_code == 400
    assert f"wireline-todo:{ids['tool']}" not in todo.read_text(encoding="utf-8")


def _auto_file(
    config, result_id: str, project: str = "orchard", *, receipt: str | None = None
) -> None:
    """Settle an automatic project send the way inbox-analyze / triage do (non-operator actor)."""
    store = _store(config)
    try:
        action = store.request_inbox_action(
            result_id,
            "send_candidate",
            destination=f"workstation:{project}",
            actor="classifier",
        )
        assert store.transition_inbox_action(
            action.id,
            state="succeeded",
            actor="classifier",
            receipt=receipt or f"ssh:workstation:/opt/projects/{project}/docs/WIRELINE.md#marker",
        )
        assert store.get_inbox_result(result_id)["review_state"] == "new"
    finally:
        store.close()


def _route_automatically(config, result_id: str, project: str = "wireline") -> None:
    """File the card into ``project``'s real docs/WIRELINE.md the way automatic routing does: the
    only writer of that list (every operator send goes to the repo's TODO.md)."""
    import os
    from unittest import mock

    from intel import result_actions
    from intel.project_delivery import ProjectTarget

    store = _store(config)
    try:
        store._conn.execute(
            "UPDATE inbox_results SET route_mode = 'auto_candidate', suggested_destination = ? "
            "WHERE id = ?",
            (project, result_id),
        )
        store._conn.commit()
        target = ProjectTarget(
            key=f"server:{project}", name=project, host="server", root=config.projects_root
        )
        with mock.patch.dict(os.environ, {"PROJECTS_MAP": str(config.projects_map_path)}):
            outcome = result_actions.send_project_candidate(store, result_id, target=target)
        assert outcome.ok, outcome.message
    finally:
        store.close()


def test_automatic_route_writes_the_wireline_list_not_the_repo_todo(inbox_app):
    client, config, _db, ids = inbox_app
    docs = config.projects_root / "wireline" / "docs"
    _route_automatically(config, ids["change"])

    listed = (docs / "WIRELINE.md").read_text(encoding="utf-8")
    assert listed.startswith("# TODO\n\n## High\n\n- [ ] Existing operator item\n")
    assert listed.count(f"<!-- inbox-result:{ids['change']} -->") == 1
    assert "Requested: operator" not in listed
    assert not (docs / "TODO.md").exists()
    store = _store(config)
    try:
        result = store.get_inbox_result(ids["change"])
        assert result["review_state"] == "new"
        assert [a["destination"] for a in result["actions"]] == ["server:wireline"]
    finally:
        store.close()
    article = client.get(
        f"/inbox?review=any&sel={ids['change']}&view=detail", follow_redirects=True
    ).data.decode()
    assert "Auto-filed → wireline" in article


def test_auto_filed_card_leaves_active_and_lists_under_auto_filed(inbox_app):
    client, config, _db, ids = inbox_app
    before = client.get("/inbox").data.decode()
    _auto_file(config, ids["tool"])

    active = client.get("/inbox").data.decode()
    assert not _has_row(active, ids["tool"])
    assert _has_row(active, ids["change"])  # a manual card is unaffected
    assert _count(active, "decision_all") == _count(before, "decision_all") - 1
    assert _count(active, "auto_filed") == 1

    filed = client.get("/inbox?filed=auto").data.decode()
    row = _row(filed, ids["tool"])
    assert row and "→ orchard" in row
    assert not _has_row(filed, ids["change"])
    detail = client.get(f"/inbox?filed=auto&sel={ids['tool']}&view=detail").data.decode()
    article = detail.split('<article class="detail"', 1)[1]
    assert "→ orchard" in article
    assert "ssh:workstation:/opt/projects/orchard/docs/WIRELINE.md#marker" in article

    # a link to the card from elsewhere opens it under Auto-filed, not as a stray Active pick
    moved = client.get(f"/inbox?review=any&sel={ids['tool']}")
    assert moved.status_code == 302
    assert "filed=auto" in moved.headers["Location"]

    # normal actions still work there and return to the same filtered view
    form = _quick_form(filed, ids["tool"], "dismiss")
    assert form["fields"].get("filed") == "auto"
    response = client.post(form["action"], data=form["fields"])
    assert response.status_code == 302
    assert "filed=auto" in response.headers["Location"]
    store = _store(config)
    try:
        assert store.get_inbox_result(ids["tool"])["review_state"] == "dismissed"
    finally:
        store.close()


def test_superseded_send_returns_to_unfiled_without_a_filed_badge(inbox_app):
    from datetime import datetime, timezone

    client, config, _db, ids = inbox_app
    result_id = ids["change"]
    _route_automatically(config, result_id)
    assert not _has_row(client.get("/inbox?filed=none").data.decode(), result_id)
    store = _store(config)
    try:
        card = store.get_inbox_result(result_id)
        receipt = card["actions"][0]["receipt"]
        refreshed = _draft(
            card["category"], card["subject_identity"], destination="wireline",
        )
        refreshed.route_mode = "auto_candidate"
        refreshed.body = "New evidence changes the proposed schema migration."
        with store._tx() as conn:
            assert store._refresh_inbox_result(
                conn, result_id, refreshed, primary_item_id=None,
                reason="new source evidence", now=datetime.now(timezone.utc).isoformat(),
            )
        card = store.get_inbox_result(result_id)
        assert not card["auto_filed"]
        assert card["review_state"] == "new"
        assert card["actions"][0]["superseded"] == 1
        assert card["actions"][0]["receipt"] == receipt
    finally:
        store.close()

    unfiled = client.get("/inbox?filed=none").data.decode()
    assert _has_row(unfiled, result_id)
    assert "Filed →" not in _row(unfiled, result_id)
    assert "Auto-filed →" not in _row(unfiled, result_id)
    assert not _has_row(client.get("/inbox?filed=auto").data.decode(), result_id)
    detail = client.get(
        f"/inbox?filed=none&sel={result_id}&view=detail"
    ).data.decode()
    article = detail.split('<article class="detail"', 1)[1]
    assert "Filed →" not in article
    assert "Auto-filed →" not in article
    assert "What has been done ▸" in article
    from html import unescape
    assert receipt in unescape(article)


def test_operator_send_is_not_auto_filed_and_lists_under_filed_by_you(inbox_app):
    client, _config, _db, ids = inbox_app
    _post(client, ids["change"], "send", destination="server:wireline")
    seen = client.get("/inbox?review=seen").data.decode()
    assert _has_row(seen, ids["change"])
    assert not _has_row(client.get("/inbox?filed=auto&review=any").data.decode(), ids["change"])
    mine = client.get("/inbox?filed=operator&review=any").data.decode()
    assert _has_row(mine, ids["change"]) and not _has_row(mine, ids["tool"])
    assert _count(mine, "operator_filed") == 1
    # a link to the card from the operator view keeps it there instead of redirecting
    kept = client.get(f"/inbox?filed=operator&review=any&sel={ids['change']}")
    assert kept.status_code == 200
    form = _quick_form(mine, ids["change"], "dismiss")
    assert form["fields"].get("filed") == "operator"


def test_new_card_on_an_already_filed_story_lists_under_auto_filed(inbox_app, monkeypatch):
    client, config, _db, _ids = inbox_app
    _write_project_map(config, "homelab")
    monkeypatch.setenv("PROJECTS_MAP", str(config.projects_map_path))
    store = _store(config)
    try:
        item_id, earlier = _add_result(
            store, native_id="bounded-review", category="method",
            subject="Bounded agent-review loops", source_kind="x_bookmark", source="x-bookmark",
            domain="ai", destination="homelab", intent="saved_by_operator",
        )
        # the next batch triage proposes the same bookmark for the same project
        run_id = store.start_focus_review_run("", "live", window_start=None, window_end=None)
        proposal_id, added = store.upsert_focus_proposal(
            {
                "identity_key": "bounded-review", "kind": "Coding workflow",
                "title": "Bounded agent code review",
                "what_it_is": "A bounded agent code-review loop.",
                "proposal": "Trial the bounded review loop on one repository.",
                "decision_question": "Can one repository use the bounded review loop?",
                "project": "homelab", "evidence": "Author claim.", "evidence_status": "claimed",
                "source_item_ids": [item_id], "source_urls": [],
            },
            run_id=run_id, area="", mode="live",
        )
        again = store.admit_focus_proposal(
            proposal_id, new_source_ids=added, route_mode="auto_candidate"
        )
    finally:
        store.close()
    # A migrated destination keeps the original receipt text, even its former checkout path.
    _auto_file(
        config, earlier, "homelab",
        receipt="ssh:workstation:/opt/projects/old-homelab/docs/WIRELINE.md#marker",
    )

    # built on a bookmark, so show_me keeps it in Active too; it also lists under Auto-filed
    active = client.get("/inbox").data.decode()
    assert _has_row(active, again)
    filed = client.get("/inbox?filed=auto").data.decode()
    assert "Auto-filed → homelab" in _row(filed, again)
    detail = client.get(f"/inbox?filed=auto&sel={again}&view=detail").data.decode()
    article = detail.split('<article class="detail"', 1)[1].replace("&amp;", "&")
    assert "Already filed" in article
    assert "ssh:workstation:/opt/projects/old-homelab/docs/WIRELINE.md#marker" in article
    assert f"sel={earlier}" in article
    assert "What has been done" not in article  # no receipt of its own


def test_homelab_identity_resolves_picker_auto_and_operator_filing(inbox_app, monkeypatch):
    client, config, _db, ids = inbox_app
    from intel import project_delivery

    monkeypatch.setattr(project_delivery, "LOCAL_HOST", "workstation")
    project = config.projects_root / "homelab"
    (project / ".git").mkdir(parents=True)
    _write_project_map(config, "homelab")
    store = _store(config)
    try:
        store._conn.execute(
            "UPDATE inbox_results SET suggested_destination = 'homelab' WHERE id IN (?, ?)",
            (ids["tool"], ids["change"]),
        )
        store._conn.commit()
    finally:
        store.close()

    active = client.get("/inbox").data.decode()
    assert _quick_form(active, ids["tool"], "send")["fields"]["destination"] == "workstation:homelab"
    detail = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    assert detail.count('value="workstation:homelab" selected') == 1
    assert 'value="server:old-homelab"' not in detail
    assert 'value="workstation:old-homelab"' not in detail
    unavailable = client.post(
        f"/inbox/result/{ids['change']}/send",
        data={"destination": "server:old-homelab"},
        headers=ASYNC_HEADERS,
    )
    assert unavailable.status_code == 400
    assert not (project / "docs" / "TODO.md").exists()

    _auto_file(config, ids["tool"], "homelab")
    filed = client.get("/inbox?filed=auto").data.decode()
    assert "Auto-filed → homelab" in _row(filed, ids["tool"])
    assert _count(filed, "auto_filed") == 1
    assert _count(client.get("/inbox").data.decode(), "decision_all") == _count(active, "decision_all") - 1
    response = _post(client, ids["change"], "send", destination="workstation:homelab")
    assert response.status_code == 302
    mine = client.get("/inbox?filed=operator&review=any").data.decode()
    assert "To-do → homelab" in _row(mine, ids["change"])
    assert _count(mine, "operator_filed") == 1
    assert not _has_row(mine, ids["tool"])
    assert f"<!-- wireline-todo:{ids['change']} -->" in (project / "docs" / "TODO.md").read_text("utf-8")
    store = _store(config)
    try:
        [action] = store.get_inbox_result(ids["change"])["actions"]
        assert action["destination"] == "todo:workstation:homelab"
        assert action["delivery_state"] == "succeeded"
    finally:
        store.close()


def _triage_run(config, items: list[dict], *, status: str = "ok") -> int:
    store = _store(config)
    try:
        run_id = store.start_triage_run(
            window_start="2026-10-18T09:30:00+00:00", window_end="2026-10-19T09:30:00+00:00"
        )
        store.finish_triage_run(run_id, status=status, item_count=len(items), items=items)
        return run_id
    finally:
        store.close()


def test_worth_knowing_lists_triage_items_by_run_newest_first(inbox_app):
    client, config, _db, ids = inbox_app
    from intel.schema import IntelItem

    authored = IntelItem(
        source="x-list",
        source_kind="x_list",
        native_id="wk-authored",
        title="Fuzzing harness release",
        url="https://example.test/wk-authored",
        author="@example_author",
    )
    store = _store(config)
    try:
        store.upsert_item(authored)
    finally:
        store.close()
    _triage_run(config, [
        {"item_id": ids["method_item"], "bucket": "worth_knowing", "group_key": "retries",
         "reason": "Older run: bounded retries keep coming up."},
        {"item_id": ids["opportunity_item"], "bucket": "ignore", "group_key": "noise",
         "reason": "Ignored item must not show."},
    ])
    _triage_run(config, [
        {"item_id": authored.id, "bucket": "worth_knowing", "group_key": "fuzz",
         "reason": "New harness, measured on public targets."},
        {"item_id": ids["change_item"], "bucket": "proposal", "group_key": "schema",
         "reason": "Proposal must not show here."},
    ])
    _triage_run(config, [
        {"item_id": ids["learning_item"], "bucket": "worth_knowing", "group_key": "q",
         "reason": "Failed runs are never listed."},
    ], status="failed")

    response = client.get("/inbox/worth-knowing")
    assert response.status_code == 200
    html = response.data.decode()
    runs = html.split('class="wk-run"')[1:]
    assert len(runs) == 2
    newest, older = runs
    assert 'href="https://example.test/wk-authored"' in newest
    assert "Fuzzing harness release" in newest and "@example_author" in newest
    assert "New harness, measured on public targets." in newest
    assert "Older run: bounded retries keep coming up." in older
    assert "Source for Bounded retries" in older
    for absent in ("Ignored item must not show.", "Proposal must not show here.",
                   "Failed runs are never listed."):
        assert absent not in html
    # it sits in the Inbox section nav, which stays usable from here
    assert 'href="/inbox"' in html


def test_worth_knowing_has_an_empty_state_before_any_run(inbox_app):
    client, _config, _db, _ids = inbox_app
    html = client.get("/inbox/worth-knowing").data.decode()
    assert 'class="wk-run"' not in html
    assert 'class="empty"' in html


def test_old_track_and_queue_receipts_still_render(inbox_app):
    client, config, _db, ids = inbox_app
    store = _store(config)
    try:
        for kind, receipt in (
            ("queue", "file:/tmp/queue.md#idea"),
            ("track", "file:/tmp/to-do.md#track"),
        ):
            action = store.request_inbox_action(
                ids["tool"], kind, destination="", actor="operator"
            )
            assert store.transition_inbox_action(
                action.id, state="succeeded", actor="operator", receipt=receipt
            )
    finally:
        store.close()
    detail = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    action_log = detail.split('class="act-log"', 1)[1].split("</ul>", 1)[0]
    assert "<strong>Queue review</strong>" in action_log
    assert "<strong>Add to my to-do</strong>" in action_log


def test_send_candidate_writes_once_with_host_qualified_receipt(inbox_app):
    client, config, _db, ids = inbox_app
    endpoint = f"/inbox/result/{ids['change']}/send"

    first = client.post(
        endpoint, data={"destination": "server:wireline"}, headers=ASYNC_HEADERS
    )
    second = client.post(
        endpoint, data={"destination": "server:wireline"}, headers=ASYNC_HEADERS
    )

    assert first.status_code == 200 and first.get_json()["ok"] is True
    assert (
        second.status_code == 200
        and second.get_json()["message"] == "Already in wireline's to-do"
    )
    docs = config.projects_root / "wireline" / "docs"
    text = (docs / "TODO.md").read_text(encoding="utf-8")
    assert text.count(f"<!-- wireline-todo:{ids['change']} -->") == 1
    listed = (docs / "WIRELINE.md").read_text(encoding="utf-8")
    assert listed == "# TODO\n\n## High\n\n- [ ] Existing operator item\n"  # never touched
    detail = client.get(
        f"/inbox?review=seen&sel={ids['change']}&view=detail"
    ).data.decode()
    assert "succeeded" in detail
    assert f"server:wireline/docs/TODO.md#wireline-todo:{ids['change']}" in detail


def test_keep_uses_its_real_destination(inbox_app):
    client, config, _db, ids = inbox_app
    from intel.store import ItemStore

    kept = _post(client, ids["tool"], "keep")
    assert kept.status_code == 302

    store = ItemStore(config.intel_db)
    try:
        references = {row["item"].id for row in store.list_reference()}
        assert references == {ids["tool_item"]}
        assert store.get_inbox_result(ids["tool"])["review_state"] == "seen"
    finally:
        store.close()


def test_keep_chooser_stores_an_optional_reference_note(inbox_app):
    client, config, _db, ids = inbox_app
    from intel.store import ItemStore

    detail = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    chooser = detail.split('<form class="act-choose"', 1)[1].split("</form>", 1)[0]
    assert 'name="reference_note"' in chooser

    kept = _post(
        client,
        ids["tool"],
        "choose",
        selected_action="keep",
        destination="server:wireline",
        reference_note="  <b>why</b> this retry pattern  ",
    )
    assert kept.status_code == 302

    store = ItemStore(config.intel_db)
    try:
        notes = {r["item"].id: r["reference_note"] for r in store.list_reference()}
        assert notes == {ids["tool_item"]: "<b>why</b> this retry pattern"}
        assert store.get_inbox_result(ids["tool"])["review_state"] == "seen"
    finally:
        store.close()

    library = client.get(
        f"/library?kind=all&sel=source:item:{ids['tool_item']}&view=detail"
    ).data.decode()
    assert "&lt;b&gt;why&lt;/b&gt; this retry pattern" in library
    assert "<b>why</b>" not in library


def test_archived_result_post_is_rejected_without_changing_receipts_or_history(
    inbox_app,
):
    client, config, _db, ids = inbox_app
    from intel.store import ItemStore

    sent = client.post(
        f"/inbox/result/{ids['change']}/send",
        data={"destination": "server:wireline"},
        headers=ASYNC_HEADERS,
    )
    assert sent.status_code == 200 and sent.get_json()["ok"] is True

    store = ItemStore(config.intel_db)
    try:
        with store._tx() as conn:
            conn.execute(
                "UPDATE inbox_results SET archived_at = ?, archived_reason = ? WHERE id = ?",
                ("2026-08-08T01:00:00+00:00", "test-archive", ids["change"]),
            )
        before = store.get_inbox_result(ids["change"])
        assert before["archived_reason"] == "test-archive"
        before_actions = list(before["actions"])
        before_review = before["review_state"]
    finally:
        store.close()

    rejected = client.post(
        f"/inbox/result/{ids['change']}/keep",
        data={"scope": "archive", "review": "any"},
        headers=ASYNC_HEADERS,
    )
    assert rejected.status_code == 409
    assert rejected.get_json()["message"] == "Archived results are read-only."

    store = ItemStore(config.intel_db)
    try:
        after = store.get_inbox_result(ids["change"])
        assert after["actions"] == before_actions
        assert after["review_state"] == before_review
    finally:
        store.close()

    history = client.get(
        f"/inbox?scope=archive&review=any&sel={ids['change']}&view=detail"
    ).data.decode()
    assert "Source for Wireline schema change" in history
    assert "What has been done ▸" in history
    assert before_actions[0]["receipt"].split("#", 1)[0] in history
    assert 'class="acts"' not in history
    assert "Promote to the current inbox" not in history


def test_nondecision_result_is_archived_and_direct_project_action_is_rejected(
    inbox_app,
):
    client, config, _db, ids = inbox_app
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    try:
        store._conn.execute(
            "UPDATE inbox_results SET inbox_admission = 'reference' WHERE id = ?",
            (ids["change"],),
        )
        store._conn.commit()
    finally:
        store.close()

    response = client.post(
        f"/inbox/result/{ids['change']}/send",
        data={"destination": "server:wireline"},
        headers=ASYNC_HEADERS,
    )
    assert response.status_code == 409
    assert response.get_json()["message"] == "Archived results are read-only."
    todo = config.projects_root / "wireline" / "docs" / "WIRELINE.md"
    assert f"inbox-result:{ids['change']}" not in todo.read_text(encoding="utf-8")


def test_inactive_deep_link_redirects_to_read_only_archive(inbox_app):
    client, config, _db, ids = inbox_app

    response = client.get(f"/inbox?sel={ids['archived']}&view=detail")
    assert response.status_code == 302
    location = response.headers["Location"]
    assert "scope=archive" in location
    assert "sel=" in location

    detail = client.get(location).data.decode()
    assert "Review ArchivedTool" in detail
    assert "Source for ArchivedTool" in detail
    assert "Read-only Archive" in detail
    assert "future analysis learns from this" not in detail
    assert "Promote" not in detail

    feedback = client.post(
        f"/inbox/result/{ids['archived']}/dismiss",
        data={"note": "Do not admit this result."},
        headers=ASYNC_HEADERS,
    )
    assert feedback.status_code == 409
    assert not (config.intel_state_dir / "inbox-feedback.md").exists()


def test_direct_post_can_use_common_verb_for_any_category(inbox_app):
    client, _config, _db, ids = inbox_app
    response = client.post(
        f"/inbox/result/{ids['tool']}/send",
        data={"destination": "server:wireline"},
        headers=ASYNC_HEADERS,
    )
    assert response.status_code == 200
    assert response.get_json()["ok"] is True


def test_common_action_chooser_executes_the_selected_action(inbox_app):
    client, config, _db, ids = inbox_app
    response = client.post(
        f"/inbox/result/{ids['change']}/choose",
        data={"selected_action": "send", "destination": "server:wireline"},
        headers=ASYNC_HEADERS,
    )

    assert response.status_code == 200
    assert response.get_json()["ok"] is True
    todo = config.projects_root / "wireline" / "docs" / "TODO.md"
    assert f"<!-- wireline-todo:{ids['change']} -->" in todo.read_text(encoding="utf-8")


def test_unknown_result_and_missing_destination_fail_visibly(inbox_app):
    client, _config, _db, ids = inbox_app
    unknown = _post(client, "inbox:not-real", "keep")
    missing = client.post(
        f"/inbox/result/{ids['change']}/send", data={}, headers=ASYNC_HEADERS
    )

    assert unknown.status_code == 302
    assert missing.status_code == 400
    assert missing.get_json()["ok"] is False
    assert "Choose which project" in missing.get_json()["message"]


def test_active_and_archive_tabs_show_canonical_counts(inbox_app):
    client, _config, _db, _ids = inbox_app

    active = client.get("/inbox").data.decode()
    assert "Review FooTool" in active
    assert "Active" in active and "Archive" in active
    assert 'data-inbox-count="decision_all">6</span>' in active
    assert 'data-inbox-count="archive">1</span>' in active

    archive = client.get("/inbox?scope=archive").data.decode()
    assert "Review Generic agent helper" not in archive
    assert "Review ArchivedTool" in archive
    assert "Review FooTool" not in archive


# ---- deep read: the whole stored brief behind one decision ------------------------------

DEEP_BRIEF = """**TL;DR** — FooTool replaces three hand-rolled retry helpers.

## What it actually does

- Bounded retries with jitter, configured per call site.
- The real error after the last attempt, never a swallowed exception.

The maintainers ran it against a flaky staging gateway for six weeks and published the failure
counts, which is the part that makes this worth reading rather than another retry wrapper.

<script>alert('xss')</script>

Closing note with a [link](https://example.test/foo-tool) to the original write-up.
"""


def _store(config):
    from intel.store import ItemStore

    return ItemStore(config.intel_db)


def test_deep_read_renders_the_whole_brief_with_source_and_back_links(inbox_app):
    client, config, _db, ids = inbox_app
    store = _store(config)
    try:
        store.add_brief(ids["tool_item"], DEEP_BRIEF)
    finally:
        store.close()

    response = client.get(
        f"/inbox/result/{ids['tool']}/brief?cat=tool&review=any&domain=ai"
    )
    html = response.data.decode()

    assert response.status_code == 200
    # the whole document, not the detail pane's excerpt: first line through last
    assert "FooTool replaces three hand-rolled retry helpers" in html
    assert "<h3>What it actually does</h3>" in html
    assert "Bounded retries with jitter" in html
    assert "published the failure\ncounts" in html or "published the failure" in html
    assert "Closing note with a" in html
    assert "…" not in html.split('class="reader-body', 1)[1]
    # rendered through md_view: real markup for markdown, escaped markup for anything else
    assert '<a href="https://example.test/foo-tool"' in html
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html
    # where it came from, and the way back to exactly the view that was open
    assert "Source for FooTool" in html
    assert 'href="https://example.test/tool"' in html
    assert "Review FooTool" in html
    back = html.split('← back to the inbox</a>', 1)[0].rsplit('href="', 1)[1].rstrip('">')
    assert back.startswith("/inbox?")
    for part in ("cat=tool", "review=any", "domain=ai", f"sel={ids['tool']}", "view=detail"):
        assert part in back.replace("&amp;", "&")


def test_deep_read_control_appears_in_the_detail_only_with_a_brief(inbox_app):
    client, config, _db, ids = inbox_app
    detail = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    assert f"/inbox/result/{ids['tool']}/brief" in detail
    assert "Deep read" in detail

    store = _store(config)
    try:
        store._conn.execute(
            "DELETE FROM briefs WHERE item_id = ?", (ids["tool_item"],)
        )
        store._conn.commit()
    finally:
        store.close()

    without = client.get(f"/inbox?sel={ids['tool']}&view=detail").data.decode()
    assert f"/inbox/result/{ids['tool']}/brief" not in without
    assert "Deep read" not in without


def test_deep_read_is_404_for_unknown_result_or_missing_brief(inbox_app):
    client, config, _db, ids = inbox_app
    assert client.get("/inbox/result/inbox:not-real/brief").status_code == 404

    store = _store(config)
    try:
        store._conn.execute(
            "DELETE FROM briefs WHERE item_id = ?", (ids["method_item"],)
        )
        store._conn.execute(
            "UPDATE briefs SET brief_md = '   ' WHERE item_id = ?",
            (ids["opportunity_item"],),
        )
        store._conn.commit()
    finally:
        store.close()

    assert client.get(f"/inbox/result/{ids['method']}/brief").status_code == 404
    assert client.get(f"/inbox/result/{ids['opportunity']}/brief").status_code == 404


# ---- quick Approve / Dismiss in the list -------------------------------------------------


def test_quick_approve_applies_the_suggested_project_once_and_marks_seen(inbox_app):
    client, config, _db, ids = inbox_app
    form = _quick_form(client.get("/inbox").data.decode(), ids["change"], "send")

    # the row submits the discovered host-qualified key, never the bare suggestion
    assert form["method"] == "post"
    assert form["fields"]["destination"] == "server:wireline"

    first = client.post(form["action"], data=form["fields"], headers=ASYNC_HEADERS)
    second = client.post(form["action"], data=form["fields"], headers=ASYNC_HEADERS)

    assert first.status_code == 200 and first.get_json()["ok"] is True
    assert second.get_json()["message"] == "Already in wireline's to-do"

    todo = config.projects_root / "wireline" / "docs" / "TODO.md"
    assert todo.read_text(encoding="utf-8").count(f"wireline-todo:{ids['change']}") == 1
    store = _store(config)
    try:
        actions = store.get_inbox_result(ids["change"])["actions"]
        assert [a["destination"] for a in actions] == ["todo:server:wireline"]
        assert actions[0]["delivery_state"] == "succeeded"
        assert actions[0]["receipt"] == (
            f"server:wireline/docs/TODO.md#wireline-todo:{ids['change']}"
        )
        assert store.get_inbox_result(ids["change"])["review_state"] == "seen"
    finally:
        store.close()
    assert "Review Wireline schema change" not in client.get("/inbox").data.decode()


def test_quick_approve_is_disabled_without_one_discovered_project(inbox_app, monkeypatch):
    client, config, _db, ids = inbox_app

    # no suggestion at all
    row = _row(client.get("/inbox").data.decode(), ids["method"])
    assert f"/inbox/result/{ids['method']}/send" not in row
    assert "disabled" in row
    assert "no project is suggested" in row
    assert f'id="qa-why-{ids["method"]}"' in row

    # a suggestion no discovered project answers to
    store = _store(config)
    try:
        store._conn.execute(
            "UPDATE inbox_results SET suggested_destination = 'ghost-project' WHERE id = ?",
            (ids["opportunity"],),
        )
        store._conn.commit()
    finally:
        store.close()
    ghost = _row(client.get("/inbox").data.decode(), ids["opportunity"])
    assert f"/inbox/result/{ids['opportunity']}/send" not in ghost
    assert "ghost-project" not in ghost.split("li-quick", 1)[1]

    # the same repo name on two hosts: no unambiguous answer, so no one-click send
    from centre import intel_bridge
    from intel import project_delivery

    intel_bridge._discovery_cache.clear()  # the first render's discovery would be reused

    monkeypatch.setattr(
        project_delivery,
        "discover_project_targets",
        lambda *args, **kwargs: project_delivery.ProjectDiscovery(
            (
                project_delivery.ProjectTarget(
                    "server:wireline", "wireline", "server", config.projects_root / "wireline"
                ),
                project_delivery.ProjectTarget(
                    "workstation:wireline",
                    "wireline",
                    "workstation",
                    "/opt/projects/wireline",
                    "workstation",
                ),
            ),
            {},
        ),
    )
    ambiguous = _row(client.get("/inbox").data.decode(), ids["change"])
    assert f"/inbox/result/{ids['change']}/send" not in ambiguous
    assert "disabled" in ambiguous


def test_configured_domain_renders_its_vocabulary_title(inbox_app):
    client, _config, _db, _ids = inbox_app
    listing = client.get("/inbox?cat=learning&domain=finance").data.decode()

    assert "<span>Finance</span>" in listing


def test_unknown_domain_falls_back_to_a_readable_slug(inbox_app):
    from centre.views.inbox import _domain_label

    assert _domain_label("finance") == "Finance"
    assert _domain_label("supply_chain") == "Supply chain"


def test_quick_dismiss_marks_the_row_dismissed_and_returns_to_the_same_view(inbox_app):
    client, _config, _db, ids = inbox_app
    listing = client.get("/inbox?cat=learning&domain=finance").data.decode()
    form = _quick_form(listing, ids["learning"], "dismiss")

    # a plain browser post: no JavaScript, no async header
    response = client.post(form["action"], data=form["fields"])

    assert response.status_code == 302
    location = response.headers["Location"]
    assert "cat=learning" in location and "domain=finance" in location
    assert f"sel={ids['learning']}" in location
    assert "Review Queue discipline" not in client.get("/inbox").data.decode()
    assert (
        "Review Queue discipline"
        in client.get("/inbox?review=dismissed").data.decode()
    )


def test_async_send_and_dismiss_answer_with_the_state_after_the_action(inbox_app):
    client, config, _db, ids = inbox_app
    todo = config.projects_root / "wireline" / "docs" / "TODO.md"
    before = client.post(
        f"/inbox/result/{ids['change']}/send", data={}, headers=ASYNC_HEADERS
    ).get_json()

    # failure: nothing happens, the result keeps its state, the page gets the reason
    assert before["ok"] is False and before["message"]
    assert before["review_state"] == "new" and before["is_active"] is True
    assert not todo.exists()
    new_count = before["counts"]["decision_all"]

    sent = client.post(
        f"/inbox/result/{ids['change']}/send",
        data={"destination": "server:wireline", "review": "new"},
        headers=ASYNC_HEADERS,
    )
    payload = sent.get_json()
    assert sent.status_code == 200 and payload["ok"] is True
    assert payload["result_id"] == ids["change"]
    assert payload["review_state"] == "seen" and payload["is_active"] is True
    assert payload["counts"]["decision_all"] == new_count - 1
    assert f"wireline-todo:{ids['change']}" in todo.read_text(encoding="utf-8")

    dismissed = client.post(
        f"/inbox/result/{ids['learning']}/dismiss",
        data={"note": "", "review": "new"},
        headers=ASYNC_HEADERS,
    ).get_json()
    assert dismissed["ok"] is True and dismissed["review_state"] == "dismissed"
    assert dismissed["counts"]["decision_all"] == new_count - 2

    archived = client.post(f"/inbox/result/{ids['archived']}/dismiss", headers=ASYNC_HEADERS)
    assert archived.status_code == 409
    assert archived.get_json()["ok"] is False and archived.get_json()["is_active"] is False
    missing = client.post("/inbox/result/no-such-result/dismiss", headers=ASYNC_HEADERS)
    assert missing.status_code == 404
    assert missing.get_json()["ok"] is False and missing.get_json()["review_state"] == ""


def test_dismiss_withdraws_the_filed_entry_and_restore_does_not_refile_it(inbox_app):
    client, config, _db, ids = inbox_app
    todo = config.projects_root / "wireline" / "docs" / "WIRELINE.md"
    marker = f"  <!-- inbox-result:{ids['change']} -->\n"
    _route_automatically(config, ids["change"])
    filed = todo.read_text(encoding="utf-8")
    todo.write_text(
        filed.replace(marker, marker + "  Review 2026-10-31: keep — review note\n"),
        encoding="utf-8",
    )

    dismissed = client.post(
        f"/inbox/result/{ids['change']}/dismiss", data={"note": ""}, headers=ASYNC_HEADERS
    ).get_json()

    assert dismissed["ok"] is True and dismissed["category"] == "ok"
    assert dismissed["message"] == "Dismissed. Withdrew the entry from server:wireline."
    assert todo.read_text(encoding="utf-8") == (
        "# TODO\n\n## High\n\n- [ ] Existing operator item\n\n## Inbox\n"
    )
    detail = client.get(f"/inbox?review=dismissed&sel={ids['change']}&view=detail").data.decode()
    log = detail.split('<ul class="act-log">', 1)[1].split("</ul>", 1)[0]
    assert "withdrawn" in log and "badge-closed" in log

    assert _post(client, ids["change"], "restore").status_code == 302
    assert f"inbox-result:{ids['change']}" not in todo.read_text(encoding="utf-8")


def test_done_clears_a_filed_card_from_the_queue_and_keeps_the_project_entry(inbox_app):
    client, config, _db, ids = inbox_app
    todo = config.projects_root / "wireline" / "docs" / "TODO.md"
    marker = f"wireline-todo:{ids['change']}"
    assert _post(client, ids["change"], "send", destination="server:wireline").status_code == 302
    assert _post(client, ids["change"], "restore").status_code == 302  # filed and unread again
    listing = client.get("/inbox").data.decode()
    assert _quick_form(listing, ids["change"], "done")  # a filed card offers Done, not Approve
    assert not any(f["action"].endswith("/send") for f in _forms(_row(listing, ids["change"])))

    done = client.post(f"/inbox/result/{ids['change']}/done", headers=ASYNC_HEADERS).get_json()

    assert done["ok"] is True and done["review_state"] == "seen"
    assert done["message"] == "Done. It stays in wireline's to-do list."
    assert todo.read_text(encoding="utf-8").count(marker) == 1
    assert not _has_row(client.get("/inbox").data.decode(), ids["change"])


def _list_order(html: str) -> list[str]:
    return re.findall(r'data-inbox-card data-result-id="([^"]+)"', html)


def test_a_noted_apply_pins_the_card_to_the_top_until_done_or_dismiss(inbox_app):
    client, config, db, ids = inbox_app
    store = _store(config)
    try:  # distinct ages: method and opportunity are the two OLDEST Active cards
        for day, key in enumerate(
            ("method", "opportunity", "change", "learning", "tool", "nonmarket"), start=1
        ):
            store._conn.execute(
                "UPDATE inbox_results SET created_at = ? WHERE id = ?",
                (f"2026-10-{day:02d}T00:00:00+00:00", ids[key]),
            )
        store._conn.commit()
    finally:
        store.close()
    before = client.get("/inbox").data.decode()
    assert _list_order(before)[0] == ids["nonmarket"]  # newest first by default
    new_count = _count(before, "decision_all")

    kept = client.post(
        f"/inbox/result/{ids['method']}/choose",
        data={"selected_action": "keep", "reference_note": "reuse for the retry rewrite",
              "send_note": "ignored by keep", "review": "new"},
        headers=ASYNC_HEADERS,
    ).get_json()
    assert kept["ok"] is True and kept["review_state"] == "seen" and kept["pinned"] is True

    # the oldest card, now Seen, heads the default New view above the newer un-noted ones
    listing = client.get("/inbox").data.decode()
    assert _list_order(listing)[:2] == [ids["method"], ids["nonmarket"]]
    assert ">pinned</span>" in _row(listing, ids["method"])
    assert ">pinned</span>" not in _row(listing, ids["nonmarket"])
    assert _count(listing, "decision_all") == new_count - 1  # not in the New count
    assert _quick_form(listing, ids["method"], "done")
    assert "reuse for the retry rewrite" in client.get(
        f"/inbox?sel={ids['method']}&view=detail"
    ).data.decode()

    sent = client.post(
        f"/inbox/result/{ids['opportunity']}/choose",
        data={"selected_action": "send", "destination": "server:wireline",
              "send_note": "check this before the release", "review": "new"},
        headers=ASYNC_HEADERS,
    ).get_json()
    assert sent["ok"] is True and sent["pinned"] is True
    # an Apply without a note marks the card seen and does not pin it
    plain = client.post(
        f"/inbox/result/{ids['change']}/choose",
        data={"selected_action": "send", "destination": "server:wireline", "review": "new"},
        headers=ASYNC_HEADERS,
    ).get_json()
    assert plain["ok"] is True and plain["pinned"] is False

    # two pinned cards: the most recent Apply first, in New and in every list they belong to
    pinned_first = [ids["opportunity"], ids["method"]]
    for url in ("/inbox", "/inbox?review=seen", "/inbox?review=any"):
        assert _list_order(client.get(url).data.decode())[:2] == pinned_first, url
    assert _list_order(client.get("/inbox?review=seen").data.decode())[2] == ids["change"]
    assert ids["change"] not in _list_order(client.get("/inbox").data.decode())
    mine = _list_order(client.get("/inbox?filed=operator&review=any").data.decode())
    assert mine == [ids["opportunity"], ids["change"]]

    # Done unpins (the card leaves New); Dismiss unpins too
    done = client.post(
        f"/inbox/result/{ids['opportunity']}/done", headers=ASYNC_HEADERS
    ).get_json()
    assert done["ok"] is True and done["pinned"] is False and done["message"].endswith("Unpinned.")
    listing = client.get("/inbox").data.decode()
    assert ids["opportunity"] not in _list_order(listing)
    assert _list_order(listing)[0] == ids["method"]
    seen = _list_order(client.get("/inbox?review=seen").data.decode())
    assert seen[0] == ids["method"] and seen.index(ids["change"]) < seen.index(ids["opportunity"])
    dismissed = client.post(
        f"/inbox/result/{ids['method']}/dismiss", headers=ASYNC_HEADERS
    ).get_json()
    assert dismissed["ok"] is True and dismissed["pinned"] is False
    assert ids["method"] not in _list_order(client.get("/inbox").data.decode())
    assert db.inbox_pins() == {}


def test_sending_to_another_project_moves_the_entry(inbox_app):
    client, config, _db, ids = inbox_app
    wireline = config.projects_root / "wireline" / "docs"
    inspector = config.projects_root / "inspector" / "docs"
    listed = f"inbox-result:{ids['change']}"
    marker = f"wireline-todo:{ids['change']}"
    _route_automatically(config, ids["change"])  # auto-filed in wireline's Wireline list

    moved = client.post(f"/inbox/result/{ids['change']}/send",
                        data={"destination": "server:inspector"}, headers=ASYNC_HEADERS).get_json()

    # the operator's send lands in inspector's own to-do and withdraws the automatic filing
    assert moved["ok"] is True and moved["category"] == "ok"
    assert moved["message"] == "Added to inspector's to-do"
    assert listed not in (wireline / "WIRELINE.md").read_text(encoding="utf-8")
    assert (inspector / "TODO.md").read_text(encoding="utf-8").count(marker) == 1
    assert not (inspector / "WIRELINE.md").exists()

    # sending it back adds wireline's to-do; a to-do entry is never withdrawn
    back = client.post(f"/inbox/result/{ids['change']}/send",
                       data={"destination": "server:wireline"}, headers=ASYNC_HEADERS).get_json()
    assert back["ok"] is True and back["message"] == "Added to wireline's to-do"
    assert (wireline / "TODO.md").read_text(encoding="utf-8").count(marker) == 1
    assert (inspector / "TODO.md").read_text(encoding="utf-8").count(marker) == 1
    assert listed not in (wireline / "WIRELINE.md").read_text(encoding="utf-8")


def test_a_failed_withdrawal_does_not_block_the_dismiss_and_is_shown(inbox_app):
    client, config, _db, ids = inbox_app
    todo = config.projects_root / "wireline" / "docs" / "WIRELINE.md"
    _route_automatically(config, ids["change"])
    # a hand-copied duplicate makes the entry ambiguous, so withdrawal must refuse it
    filed = todo.read_text(encoding="utf-8")
    todo.write_text(filed + "\n## Copied by hand\n\n" + filed.split("## Inbox\n\n", 1)[1],
                    encoding="utf-8")
    before = todo.read_bytes()

    dismissed = client.post(
        f"/inbox/result/{ids['change']}/dismiss", data={"note": ""}, headers=ASYNC_HEADERS
    ).get_json()

    assert dismissed["ok"] is True and dismissed["review_state"] == "dismissed"
    assert dismissed["category"] == "warn"
    assert "Could not withdraw the entry from server:wireline" in dismissed["message"]
    assert todo.read_bytes() == before
    detail = client.get(
        f"/inbox?review=dismissed&sel={ids['change']}&view=detail", follow_redirects=True
    ).data.decode()
    log = detail.split('<ul class="act-log">', 1)[1].split("</ul>", 1)[0]
    assert "Withdrawal failed: ProjectDeliveryError" in log



def test_plain_send_post_still_redirects_to_the_same_view(inbox_app):
    client, _config, _db, ids = inbox_app
    listing = client.get("/inbox?cat=project_change").data.decode()
    form = _quick_form(listing, ids["change"], "send")

    response = client.post(form["action"], data=form["fields"])

    assert response.status_code == 302
    location = response.headers["Location"]
    assert "cat=project_change" in location and f"sel={ids['change']}" in location
    assert _row(client.get("/inbox?review=seen").data.decode(), ids["change"])


def test_inbox_reuses_a_clean_host_discovery_but_retries_a_failed_one(
    inbox_app, monkeypatch
):
    client, config, _db, ids = inbox_app
    from intel import project_delivery

    calls: list[int] = []
    errors: dict[str, str] = {"workstation": "SSH discovery timed out"}
    target = project_delivery.ProjectTarget(
        "server:wireline", "wireline", "server", config.projects_root.resolve()
    )

    def discover(*_args, **_kwargs):
        calls.append(1)
        return project_delivery.ProjectDiscovery((target,), dict(errors))

    monkeypatch.setattr(project_delivery, "discover_project_targets", discover)

    client.get("/inbox")
    client.get(f"/inbox?sel={ids['change']}&view=detail")
    assert len(calls) == 2  # a discovery with a host error is never reused

    errors.clear()
    client.get("/inbox")
    client.get(f"/inbox?sel={ids['change']}&view=detail")
    sent = client.post(
        f"/inbox/result/{ids['change']}/send",
        data={"destination": "server:wireline"},
        headers=ASYNC_HEADERS,
    )
    assert sent.get_json()["ok"] is True
    assert len(calls) == 3


def test_quick_controls_are_siblings_of_the_row_link_and_carry_the_view(inbox_app):
    client, _config, _db, ids = inbox_app
    html = client.get("/inbox?cat=tool&review=any&q=FooTool").data.decode()
    row = _row(html, ids["tool"])

    # nothing interactive is nested inside the row anchor
    anchor = row.split("</a>", 1)[0]
    assert "<form" not in anchor and "<button" not in anchor
    assert 'class="li-quick"' in row.split("</a>", 1)[1]
    assert 'role="list"' in html
    assert f'role="listitem" data-inbox-card data-result-id="{ids["tool"]}"' in html
    assert 'aria-current="true"' in anchor
    assert 'role="option"' not in row

    for verb in ("send", "dismiss"):
        fields = _quick_form(html, ids["tool"], verb)["fields"]
        assert fields["cat"] == "tool"
        assert fields["review"] == "any"
        assert fields["q"] == "FooTool"
        assert fields["scope"] == "current"

    # a dismissed row offers no second dismissal
    _post(client, ids["tool"], "dismiss")
    dismissed = _row(
        client.get("/inbox?review=dismissed").data.decode(), ids["tool"]
    )
    assert f"/inbox/result/{ids['tool']}/dismiss" not in dismissed


def _empty_inbox_client(tmp_path, *, analysed_at: str | None = None):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    if analysed_at:
        item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id="empty-analysis-source",
            title="An analysis with no decision",
            url="https://example.test/empty-analysis-source",
        )
        store.upsert_item(item)
        store._conn.execute(
            "INSERT INTO inbox_item_analyses "
            "(item_id, status, result_ids, no_result_reason, recorded_at) "
            "VALUES (?, 'analysed', '[]', 'No concrete decision.', ?)",
            (item.id, analysed_at),
        )
        store._conn.commit()
    store.close()
    db = CentreDB(config.centre_db)
    db.save_snapshot(
        "ops",
        {
            "timers": [
                {
                    "unit": "wireline-inbox-analyze.timer",
                    "activates": "wireline-inbox-analyze.service",
                    "next": "2026-09-07T19:00:00+00:00",
                }
            ],
            "services": {},
        },
    )
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    return client


def test_active_empty_state_explains_gates_and_latest_analysis(tmp_path):
    client = _empty_inbox_client(
        tmp_path / "with-analysis",
        analysed_at="2026-09-06T19:08:32.512486+00:00",
    )
    html = client.get("/inbox").data.decode()

    assert "Nothing to review" in html
    assert "only holds things that need a decision from you" in html
    assert "past cards stay in the Archive" in html
    assert 'Last run: <span title="2026-09-06T19:08:32.512486+00:00">' in html
    assert "read 1 item, found 0 results, 0 need a decision" in html
    assert 'Next run: <span title="2026-09-07T19:00:00+00:00">' in html
    category_tabs = html.split('aria-label="Result kind"', 1)[1].split("</nav>", 1)[0]
    assert "All" in category_tabs
    for label in ("Tools", "Learning", "Methods", "Opportunities", "Changes", "Updates"):
        assert label not in category_tabs


def test_active_empty_state_omits_last_analysis_when_none_exists(tmp_path):
    client = _empty_inbox_client(tmp_path / "without-analysis")
    html = client.get("/inbox").data.decode()

    assert "only holds things that need a decision from you" in html
    assert "Last run:" not in html


def test_archived_row_without_a_reason_reads_archived(inbox_app):
    client, config, _db, ids = inbox_app
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    with store._tx() as conn:
        conn.execute(
            "UPDATE inbox_results SET archived_at = ?, archived_reason = NULL WHERE id = ?",
            ("2026-09-06T23:42:10+00:00", ids["nonmarket"]),
        )
    store.close()

    no_reason = client.get(
        f"/inbox?scope=archive&sel={ids['nonmarket']}&view=detail"
    ).data.decode()
    assert "archived" in _row(no_reason, ids["nonmarket"])


def test_sourceless_focus_card_renders_proposal_first_and_offers_send_not_keep(inbox_app):
    client, config, _db, ids = inbox_app

    store = _store(config)
    try:
        run = store.start_focus_review_run("agentic-coding", "live", window_start=None, window_end=None)
        proposal_id, added = store.upsert_focus_proposal({
            "identity_key": "agent-fuzzing", "kind": "Bug-finding method", "title": "Agent fuzzing",
            "what_it_is": "A finding on agents that fuzz parsers; the authors report two bugs.",
            "proposal": "Review the original source for the fuzzing method and establish whether "
                        "we can use it in wireline to catch parser bugs.",
            "decision_question": "Can we use the fuzzing method in wireline to catch parser bugs?",
            "project": "wireline", "already_have": "Unit tests for the parser.",
            "evidence": "Author-reported, two bugs.", "evidence_status": "claimed",
            "source_item_ids": [], "source_urls": ["https://example.test/finding"],
        }, run_id=run, area="agentic-coding", mode="live")
        card_id = store.admit_focus_proposal(proposal_id, new_source_ids=added)
        # A proposal stored before the source-first fields existed, linked to an ordinary card.
        store._conn.execute(
            "INSERT INTO focus_proposals (id,run_id,area,mode,identity_key,title,decision_question,"
            "project,change_md,why_fits,evidence,evidence_status,already_have,trial,source_item_ids,"
            "source_urls,inbox_result_id,created_at,updated_at) "
            "VALUES ('old',?,'agentic-coding','live','old','Old','Old?','wireline','Change.',"
            "'Fits.','Evidence.','claimed','','Trial.','[]','[]',?,'2026-10-18','2026-10-18')",
            (run, ids["change"]),
        )
        store._conn.commit()
    finally:
        store.close()

    page = client.get(f"/inbox?sel={card_id}&view=detail").data.decode()
    detail = page.split("data-inbox-detail", 1)[1]
    card = detail.split('<p class="focus-src">', 1)[1]
    order = [card.index(text) for text in (
        "Bug-finding method", "Agent fuzzing", "What it is ▸", "the authors report two bugs",
        "Proposal → wireline ▸", "to catch parser bugs.", "Already have ▸",
        "Unit tests for the parser.", "Evidence ▸", "Author-reported, two bugs.",
    )]
    assert order == sorted(order)
    assert "Decision ▸" not in detail.split('class="acts"', 1)[0]
    row = page.split(f'data-result-id="{card_id}"', 1)[1].split("</a>", 1)[0]
    assert row.index("Agent fuzzing") < row.index("to catch parser bugs.")
    chooser = detail.split('<form class="act-choose"', 1)[1].split("</form>", 1)[0]
    assert 'value="send"' in chooser and 'value="keep"' not in chooser

    old = client.get(f"/inbox?sel={ids['change']}&view=detail").data.decode()
    old_detail = old.split("data-inbox-detail", 1)[1]
    assert "Decision ▸" in old_detail and "Focus review ▸" in old_detail
    assert "What it is ▸" not in old_detail

    keep = client.post(f"/inbox/result/{card_id}/keep", headers=ASYNC_HEADERS)
    assert keep.status_code == 400 and keep.get_json()["ok"] is False
    sent = client.post(
        f"/inbox/result/{card_id}/send", data={"destination": "server:wireline"}, headers=ASYNC_HEADERS
    )
    assert sent.get_json()["ok"] is True
    todo = (config.projects_root / "wireline" / "docs" / "TODO.md").read_text(encoding="utf-8")
    assert "Agent fuzzing" in todo and "to catch parser bugs." in todo
    assert todo.count(f"wireline-todo:{card_id}") == 1
    dismissed = client.post(f"/inbox/result/{card_id}/dismiss", headers=ASYNC_HEADERS)
    assert dismissed.get_json()["ok"] is True
    assert dismissed.get_json()["message"] == "Dismissed. It stays in wireline's to-do."


def test_area_filter_lists_card_areas_and_narrows_to_one(inbox_app):
    client, config, _db, ids = inbox_app
    store = _store(config)
    try:
        run = store.start_focus_review_run("ai-bug-finding", "live", window_start=None, window_end=None)
        proposal_id, added = store.upsert_focus_proposal({
            "identity_key": "parser-fuzzing", "kind": "Bug-finding method", "title": "Parser fuzzing",
            "what_it_is": "A fuzzing harness for parsers.", "proposal": "Add parser fuzzing to orchard.",
            "decision_question": "Add parser fuzzing?", "project": "orchard", "already_have": "",
            "evidence": "Author-reported.", "evidence_status": "claimed",
            "source_item_ids": [], "source_urls": ["https://example.test/fuzz"],
        }, run_id=run, area="ai-bug-finding", mode="live")
        card_id = store.admit_focus_proposal(proposal_id, new_source_ids=added)
    finally:
        store.close()

    page = client.get("/inbox").data.decode()
    select = page.split('<select name="area"', 1)[1].split("</select>", 1)[0]
    assert 'value="ai-bug-finding"' in select and 'value="none"' in select

    narrowed = client.get("/inbox?area=ai-bug-finding").data.decode()
    assert f'data-result-id="{card_id}"' in narrowed
    assert f'data-result-id="{ids["change"]}"' not in narrowed
    rest = client.get("/inbox?area=none").data.decode()
    assert f'data-result-id="{card_id}"' not in rest
    assert f'data-result-id="{ids["change"]}"' in rest
