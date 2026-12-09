"""Broad subject collections on the Library shelf.

Seeds memberships through ``assign_collection``, then drives the Flask Library view: the ordered
subject rail, subject filtering, kept-first ordering, tombstone removal, and empty-subject copy.
"""
import pytest

from centre import create_app
from centre.db import CentreDB
from centre.intel_bridge import _wire
from conftest import make_config


@pytest.fixture
def coll_app(tmp_path):
    config = make_config(tmp_path)
    _wire(config.intel_src)
    from intel.schema import IntelItem
    from intel.store import ItemStore

    store = ItemStore(config.intel_db)

    # 1) a briefed member of Finance
    briefed = IntelItem(source="rss", source_kind="rss", native_id="qc1",
                        title="Interest rates, explained",
                        url="https://example.com/rates")
    briefed.provenance["topic_tag"] = "finance"
    store.upsert_item(briefed)
    store.add_brief(briefed.id, "**Pattern** — how rate changes move bond prices.")
    store.assign_collection(briefed.id, "finance", note="rule=topic-tag:finance")

    # 2) a KEPT member of the same subject, assigned EARLIER — kept floats above the newer one
    kept = IntelItem(source="x-bookmark", source_kind="x_bookmark", native_id="qc2",
                     title="Index fund primer", url="https://x.com/status/mm")
    store.upsert_item(kept)
    store.keep(kept.id, "the clearest primer I have found")
    store.assign_collection(kept.id, "finance", note="rule=topic-tag:finance")

    # 3) a bare member — no brief, no keep, no proposal: the plain high-relevance case
    bare = IntelItem(source="rss", source_kind="rss", native_id="ic1",
                     title="Sandbox escape write-up", url="https://example.com/escape")
    store.upsert_item(bare)
    store.assign_collection(bare.id, "security", note="rule=topic-tag:security")

    # 4) an item on NO shelf — must never show under a collection
    loose = IntelItem(source="rss", source_kind="rss", native_id="loose1",
                      title="Filed nowhere at all", url="https://example.com/loose")
    store.upsert_item(loose)
    store.add_brief(loose.id, "A brief with no collection.")
    store.close()

    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    app.config["INBOX_FEEDBACK"] = lambda c: None
    client = app.test_client()
    return client, config, {"briefed": briefed.id, "kept": kept.id,
                            "bare": bare.id, "loose": loose.id}




def test_collection_rail_lists_every_collection_with_counts(coll_app):
    """The category index shows every defined subject and its live member count, including
    empty categories."""
    client, *_ = coll_app
    html = client.get("/library?kind=all").data.decode()
    assert 'aria-label="Categories"' in html
    assert "AI" in html and "Security" in html
    assert "Business" in html                                     # defined but empty: still listed
    assert 'collection=finance' in html.replace("&amp;", "&")
    assert 'Finance<span class="chip-count">2</span>' in html
    assert 'Security<span class="chip-count">1</span>' in html
    assert 'Business<span class="chip-count">0</span>' in html


def test_collection_filter_shows_only_its_members(coll_app):
    client, *_ = coll_app
    html = client.get("/library?kind=all&collection=finance").data.decode()
    assert "Interest rates, explained" in html
    assert "Index fund primer" in html
    assert "Sandbox escape write-up" not in html                    # other shelf
    assert "Filed nowhere at all" not in html                       # no shelf at all
    # the shelf names itself and says what it holds
    assert "Finance" in html
    assert "Economics, financial markets, companies" in html


def test_archive_category_count_matches_filtered_population(coll_app):
    client, *_ = coll_app
    archive = client.get("/library?kind=all").data.decode()
    assert "Categories" in archive
    assert 'Finance<span class="chip-count">2</span>' in archive

    finance = client.get("/library?kind=all&collection=finance").data.decode()
    assert "<h1>Library</h1>" in finance
    assert "2 items" in finance


def test_bare_member_renders_without_a_brief_or_keep(coll_app):
    client, *_ = coll_app
    html = client.get(
        "/library?kind=all&collection=security"
    ).data.decode()
    assert "Sandbox escape write-up" in html
    assert "https://example.com/escape" in html


def test_kept_members_float_to_the_top(coll_app):
    """Operator's own picks lead the shelf, even when a newer assignment sits above them in the
    store's newest-assigned-first order."""
    client, *_ = coll_app
    html = client.get("/library?kind=all&collection=finance").data.decode()
    assert html.index("Index fund primer") < html.index("Interest rates, explained")


def test_deterministic_rule_note_is_not_shown_as_an_obsolete_item_type(coll_app):
    client, *_ = coll_app
    shelf = client.get("/library?kind=all&collection=finance").data.decode()
    assert "tag-type" not in shelf
    assert "rule=topic-tag" not in shelf


def test_remove_button_tombstones_the_membership(coll_app):
    client, config, ids = coll_app
    shelf = client.get(
        f"/library?kind=all&collection=finance&sel=source:item:{ids['briefed']}&view=detail"
    ).data.decode()
    action = f"/library/{ids['briefed']}/collection/finance/remove"
    assert action in shelf

    r = client.post(action, data={"kind": "all"})
    assert r.status_code == 302
    assert "collection=finance" in r.headers["Location"].replace("&amp;", "&")

    from intel.store import ItemStore
    store = ItemStore(config.intel_db)
    members = {it.id for it in store.list_collection_members("finance")}
    # Deterministic auto-assignment must not be able to put it back (tombstone, not delete).
    resisted = store.assign_collection(ids["briefed"], "finance", note="rule=topic-tag:finance")
    store.close()
    assert ids["briefed"] not in members and ids["kept"] in members
    assert resisted is False

    shelf = client.get("/library?kind=all&collection=finance").data.decode()
    assert "Interest rates, explained" not in shelf
    assert "Index fund primer" in shelf
    assert "Interest rates, explained" in client.get(
        "/library?kind=all"
    ).data.decode()


def test_empty_collection_explains_itself(coll_app):
    """An empty shelf shows its definition text, not a bare 'nothing here' list."""
    client, *_ = coll_app
    html = client.get("/library?kind=all&collection=business").data.decode()
    assert "Nothing in Business yet." in html
    assert "Building and running companies and products" in html


def test_filters_keep_the_collection_selected(coll_app):
    """Narrowing inside a shelf stays inside the shelf: the search form and the kind chips carry
    the slug, and a no-match search says so without dropping the operator back to the whole shelf."""
    client, *_ = coll_app
    html = client.get("/library?kind=all&collection=finance").data.decode()
    assert '<input type="hidden" name="collection" value="finance">' in html
    miss = client.get(
        "/library?kind=all&collection=finance&q=nothingmatchesthis"
    ).data.decode()
    assert "matches those filters" in miss
    assert "collection=finance" in miss.replace("&amp;", "&")
