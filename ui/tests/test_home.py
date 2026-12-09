"""Home — the landing page: newest proposals, alerts sent, saves, the Inbox queue and the brief.

Coverage combines pure unit tests for TL;DR extraction with integration tests that drive the
Flask view over a real temporary intel store and saved ops snapshot, plus the bounded Inbox-read
contract and graceful rendering over an empty store.
"""

import pytest

from centre import create_app
from centre.db import CentreDB
from centre.intel_bridge import _wire
from centre.views.home import tldr_markdown
from conftest import SNAPSHOT, make_config

NEWSLETTER_MD = """## TL;DR

- **FooTool** shipped [details](https://example.com/foo)
- markets moved on the news
- a third TL;DR bullet
- fourth bullet
- fifth bullet
- SIXTH should be dropped

## AI & agents

A body paragraph that must NOT appear in the hero."""


# --- TL;DR extraction (pure) ------------------------------------------------------------------


def test_tldr_extracts_bullets_under_heading():
    md = tldr_markdown(NEWSLETTER_MD)
    assert "**FooTool** shipped" in md
    assert "a third TL;DR bullet" in md
    assert "A body paragraph" not in md  # stops at the next heading


def test_tldr_caps_bullets():
    md = tldr_markdown(NEWSLETTER_MD, max_bullets=5)
    assert "fifth bullet" in md
    assert "SIXTH should be dropped" not in md


def test_tldr_fallback_without_heading():
    md = tldr_markdown("- lonely bullet\n- second\n\n## Later\n\nprose")
    assert "lonely bullet" in md
    assert "prose" not in md


def test_tldr_empty_is_safe():
    assert tldr_markdown("") == ""
    assert tldr_markdown(None) == ""  # type: ignore[arg-type]


# --- the view over real data ------------------------------------------------------------------


def _seed_store(config):
    """Newsletter + brief + save + kept reference + Inbox results."""
    from intel.schema import InboxResultDraft, IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)
    store.add_newsletter("Daily Brief — 2026-07-04 AM", NEWSLETTER_MD)

    results = (
        ("tool-a", "Adopt FooTool now", "tool", "FooTool", "wireline"),
        ("tool-b", "Adopt BazTool too", "tool", "BazTool", ""),
        ("learning", "Review BarTool", "learning", "BarTool", ""),
    )
    for native_id, title, category, subject, destination in results:
        item = IntelItem(
            source="rss",
            source_kind="rss",
            native_id=native_id,
            title=f"Source for {subject}",
            url=f"https://example.com/{native_id}",
        )
        store.upsert_item(item)
        store.record_item_analysis(
            item.id,
            f"Brief for {subject}",
            [
                InboxResultDraft(
                    category=category,
                    domain="finance",
                    subject_identity=subject,
                    title=title,
                    body=f"{subject} is worth reviewing.",
                    admission_reason=f"{subject} is worth reviewing for the operator's workflow.",
                    suggested_destination=destination,
                    claim_status="unverified",
                    decision_question=(
                        f"Should the operator use {subject} for repeated agent reviews?"
                    ),
                )
            ],
            brief_kind="brief",
            source_intent="curated_feed",
        )
    brief_item = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="brief-item",
        title="A saved brief item",
        url="https://example.com/saved",
    )
    store.upsert_item(brief_item)
    store.add_brief(brief_item.id, "**TL;DR** — the saved brief body", kind="brief")

    save_item = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="save-item",
        title="A saves-analysed item",
        url="https://example.com/save",
    )
    store.upsert_item(save_item)
    store.add_brief(save_item.id, "a saves-analysed review", kind="save")

    kept_item = IntelItem(
        source="rss",
        source_kind="rss",
        native_id="kept-item",
        title="A freshly-Kept item",
        url="https://example.com/kept",
    )
    store.upsert_item(kept_item)
    store.keep(kept_item.id, note="worth remembering")
    store.close()


WIRELINE_MD = """# Wireline list

## Inbox
### High
- [ ] **Patch the edge proxy** — upgrade before the weekend.
  Source: feed: x_list (edge-list)
  Evidence: https://example.com/advisory
  <!-- inbox-result:r-edge -->
### Medium
- [ ] **Try the new cache** — halves page latency.
### Low

## Done
"""


def _seed_projects_and_alerts(config):
    """One local checkout with a high and a medium proposal, plus a sent and a failed alert."""
    import json

    from intel.store import ItemStore

    repo = config.projects_root / "alpha"
    (repo / ".git").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "docs" / "WIRELINE.md").write_text(WIRELINE_MD, encoding="utf-8")
    config.projects_map_path.parent.mkdir(parents=True, exist_ok=True)
    config.projects_map_path.write_text(json.dumps({"alpha": "Alpha gets edge notes."}),
                                        encoding="utf-8")
    store = ItemStore(config.intel_db)
    sent = store.claim_triage_urgent(run_id=1, group_key="g1", item_ids=["a"],
                                     text="**Edge proxy** exploited in the wild")
    store.settle_triage_urgent(sent, sent=True)
    failed = store.claim_triage_urgent(run_id=1, group_key="g2", item_ids=["b"],
                                       text="Second urgent story")
    store.settle_triage_urgent(failed, sent=False, error="HTTP 502")
    store.close()


@pytest.fixture
def home_client(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    _seed_store(config)
    _seed_projects_and_alerts(config)

    db = CentreDB(config.centre_db)
    db.save_snapshot("ops", SNAPSHOT)  # broken.service fails; wireline-collect is ok
    app = create_app(config, db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    return client


def test_home_leads_with_proposals_by_importance(home_client):
    html = home_client.get("/").data.decode()
    proposals = html.split('id="h-proposals"', 1)[1].split('id="h-alerts"', 1)[0]
    assert proposals.index("Patch the edge proxy") < proposals.index("Try the new cache")
    assert "/projects?sel=alpha&amp;view=detail#p-r-edge" in proposals
    assert "X list · edge-list" in proposals  # the Source line in plain words
    assert "2 open proposals</a> (1 high)" in html


def test_home_lists_sent_and_failed_alerts(home_client):
    html = home_client.get("/").data.decode()
    alerts = html.split('id="h-alerts"', 1)[1].split("</section>", 1)[0]
    assert "<strong>Edge proxy</strong> exploited in the wild" in alerts
    assert "Second urgent story" in alerts and "not delivered" in alerts and "HTTP 502" in alerts
    assert "1 failed to send" in alerts
    assert "2 alerts in the last 30 days" in html


def test_home_shows_latest_brief_glance(home_client):
    html = home_client.get("/").data.decode()
    assert "Daily Brief — 2026-07-04 AM" in html
    assert "FooTool" in html  # TL;DR bullet rendered
    assert "A body paragraph" not in html  # only the TL;DR, not the whole newsletter


def test_home_review_list_links_to_inbox_detail(home_client):
    html = home_client.get("/").data.decode()
    assert "3 to review" in html
    assert "Adopt FooTool now" in html
    assert "sel=" in html and "view=detail" in html


def test_home_saves_are_deliberate_saves_and_references(home_client):
    html = home_client.get("/").data.decode()
    saves = html.split('id="h-saves"', 1)[1].split("</section>", 1)[0]
    assert "A saves-analysed item" in saves
    assert "A freshly-Kept item" in saves and "Reference" in saves
    assert "A saved brief item" not in saves  # automatic briefs stay in the Library
    assert "sel=source:item:" in saves


def test_home_active_nav_and_dashboard_redirect(home_client):
    html = home_client.get("/").data.decode()
    assert '<a href="/" aria-current="page">Home</a>' in html
    r = home_client.get("/dashboard")
    assert r.status_code == 301 and r.headers["Location"].endswith("/")


# --- perf contract: bounded Inbox reads ------------------------------------------------------


def test_home_never_fetches_individual_items(home_client, monkeypatch):
    """The Home Inbox preview uses the joined result query, never one item lookup per row."""
    from intel.store import ItemStore

    def _boom(self, item_id):
        raise AssertionError(
            "home page must not call ItemStore.get_item (N+1 regression)"
        )

    monkeypatch.setattr(ItemStore, "get_item", _boom)
    response = home_client.get("/")
    assert response.status_code == 200
    assert "Adopt FooTool now" in response.data.decode()


def test_home_result_query_is_bounded_to_five(home_client, monkeypatch):
    """The result preview remains a small bounded read."""
    from intel.store import ItemStore

    seen_limits = []
    original = ItemStore.list_inbox_results

    def _spy(self, **kwargs):
        seen_limits.append(kwargs.get("limit", 200))
        return original(self, **kwargs)

    monkeypatch.setattr(ItemStore, "list_inbox_results", _spy)
    assert home_client.get("/").status_code == 200
    assert seen_limits and all(limit <= 5 for limit in seen_limits)


# --- empty states -----------------------------------------------------------------------------


def test_home_empty_store_renders(tmp_path):
    """Empty store, no ops snapshot: the page still renders with informative empty states."""
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.store import ItemStore

    ItemStore(config.intel_db).close()  # empty store, tables exist
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()

    r = client.get("/")
    assert r.status_code == 200
    html = r.data.decode()
    assert "No open proposals." in html
    assert "No alerts in the last 30 days." in html
    assert "No brief yet" in html
    assert "Nothing waiting for a decision." in html
    assert "Nothing saved yet" in html


def test_home_missing_store_degrades(tmp_path):
    """No intel DB file at all: reads fail soft, the page renders zeros not a 500."""
    config = make_config(tmp_path)  # points at missing-intel.sqlite3
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    client = app.test_client()
    assert client.get("/").status_code == 200
