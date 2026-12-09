"""Config page: one home for the pipeline's editable files — about-me, profile, learned
preferences, the sources config — plus the read-only code-owned prompts."""
from __future__ import annotations

import re
import sys

from centre import create_app
from centre.db import CentreDB
from conftest import make_config


def make_client(tmp_path, *, write_docs=True):
    config = make_config(tmp_path)
    if write_docs:
        config.profile_path.parent.mkdir(parents=True, exist_ok=True)
        config.profile_path.write_text("profile before\n")
        config.sources_config_path.write_text('{"hackernews": {"min_score": 100}}\n')
    app = create_app(config, db=CentreDB(config.centre_db))
    app.config["TESTING"] = True
    return app.test_client(), config


def _textarea(html, doc_id):
    match = re.search(
        rf'name="doc" value="{doc_id}">\s*<textarea[^>]*>(.*?)</textarea>', html, re.S
    )
    assert match, f"{doc_id} editor missing"
    return match.group(1)


def test_page_renders_every_section(tmp_path):
    client, config = make_client(tmp_path)
    html = client.get("/config").data.decode()
    for heading in ("About you", "Scoring", "Sources", "Prompts Wireline sends the models"):
        assert f"<h2>{heading}" in html
    assert "profile before" in html
    for path in (config.about_me_path, config.profile_path, config.preferences_path,
                 config.sources_config_path):
        assert str(path) in html
    assert re.findall(r'name="doc" value="([^"]+)"', html) == [
        "about-me", "profile", "preferences", "sources",
    ]


# --- profile.md (backup-retaining; never created from the page) --------------------------------

def test_profile_save_writes_file_and_backup(tmp_path):
    client, config = make_client(tmp_path)
    r = client.post("/config/doc/save", data={"doc": "profile", "body": "profile after"},
                    follow_redirects=True)
    assert r.status_code == 200
    assert "Saved Profile" in r.data.decode()
    assert config.profile_path.read_text() == "profile after\n"
    assert config.profile_path.with_name("profile.md.bak").read_text() == "profile before\n"


def test_unknown_doc_rejected_without_write(tmp_path):
    client, config = make_client(tmp_path)
    before = config.profile_path.read_text()
    r = client.post("/config/doc/save", data={"doc": "other", "body": "changed"},
                    follow_redirects=True)
    assert "Unknown config document" in r.data.decode()
    assert config.profile_path.read_text() == before


def test_missing_plain_docs_degrade_editor_off(tmp_path):
    client, _ = make_client(tmp_path, write_docs=False)
    html = client.get("/config").data.decode()
    # profile.md and the sources config must exist; about-me and preferences may not.
    assert html.count("Could not read this document") == 2
    assert re.findall(r'name="doc" value="([^"]+)"', html) == ["about-me", "preferences"]


def test_missing_profile_save_still_refuses_to_create(tmp_path):
    client, config = make_client(tmp_path, write_docs=False)
    r = client.post("/config/doc/save", data={"doc": "profile", "body": "new"},
                    follow_redirects=True)
    assert "Could not save Profile" in r.data.decode()
    assert not config.profile_path.exists()


# --- about-me.md / preferences-learned.md (create-if-missing) -----------------------------------

def test_missing_about_me_renders_empty_editor_and_first_save_creates_it(tmp_path):
    client, config = make_client(tmp_path)
    assert not config.about_me_path.exists()
    html = client.get("/config").data.decode()
    assert _textarea(html, "about-me") == ""
    assert str(config.about_me_path) in html

    client.post("/config/doc/save", data={"doc": "about-me", "body": "first draft"})
    assert config.about_me_path.read_text() == "first draft\n"
    assert not config.about_me_path.with_name("about-me.md.bak").exists()
    assert _textarea(client.get("/config").data.decode(), "about-me") == "first draft\n"


def test_about_me_save_writes_file_and_backup(tmp_path):
    client, config = make_client(tmp_path)
    config.about_me_path.write_text("about before\n")
    client.post("/config/doc/save", data={"doc": "about-me", "body": "about after"})
    assert config.about_me_path.read_text() == "about after\n"
    assert config.about_me_path.with_name("about-me.md.bak").read_text() == "about before\n"


def test_missing_create_docs_show_badge_until_saved(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/config").data.decode().count("not created yet") == 2
    client.post("/config/doc/save", data={"doc": "preferences", "body": "- no punditry"})
    assert client.get("/config").data.decode().count("not created yet") == 1


def test_preferences_save_creates_sibling_of_profile(tmp_path):
    client, config = make_client(tmp_path)
    client.post("/config/doc/save", data={"doc": "preferences", "body": "- no punditry\n"})
    prefs = config.profile_path.with_name("preferences-learned.md")
    assert prefs.read_text() == "- no punditry\n"
    assert config.profile_path.read_text() == "profile before\n"  # one save touches one doc
    assert not config.about_me_path.exists()


# --- sources: configs/sources.json (checked by the pipeline's sources loader) --------------------

def test_sources_save_is_validated_by_the_pipeline_loader_and_keeps_backup(tmp_path):
    client, config = make_client(tmp_path)
    before = config.sources_config_path.read_text()
    r = client.post("/config/doc/save", data={"doc": "sources", "body": "{broken"},
                    follow_redirects=True)
    assert "Sources must be valid JSON" in r.data.decode()
    r = client.post("/config/doc/save", data={"doc": "sources", "body": '{"hackernewz": {}}'},
                    follow_redirects=True)
    assert "Sources is invalid" in r.data.decode()
    assert "hackernewz" in r.data.decode()
    assert config.sources_config_path.read_text() == before      # invalid never written

    after = '{"hackernews": {"min_score": 300}}'
    client.post("/config/doc/save", data={"doc": "sources", "body": after})
    assert config.sources_config_path.read_text() == after + "\n"
    assert config.sources_config_path.with_name("sources.json.bak").read_text() == before


def test_missing_sources_shows_the_example_and_first_save_creates_it(tmp_path):
    client, config = make_client(tmp_path)
    config.sources_config_path.unlink()
    example = '{"rss": {"feeds": [{"url": "https://example.org/feed.xml"}]}}\n'
    config.sources_config_path.with_name("sources.example.json").write_text(example)
    html = client.get("/config").data.decode()
    assert "not created yet" in html
    assert "https://example.org/feed.xml" in _textarea(html, "sources")

    client.post("/config/doc/save", data={"doc": "sources", "body": example})
    assert config.sources_config_path.read_text() == example
    assert not config.sources_config_path.with_name("sources.json.bak").exists()


def test_sources_card_carries_cost_warning(tmp_path):
    client, _ = make_client(tmp_path)
    assert "check\n      the cost of a new source" in client.get("/config").data.decode()


# --- nav -----------------------------------------------------------------------------------------

def test_config_nav_link_present_on_other_pages(client):
    html = client.get("/ops").get_data(as_text=True)
    assert 'href="/config"' in html
    assert ">Config<" in html


# --- code-owned prompts Wireline sends the models (read-only, imported from src/intel) ---------

def _prompt_section(html: str) -> str:
    return html.split('id="code-prompts"', 1)[1].split("</section>", 1)[0]


def test_code_prompts_render_read_only_in_order(tmp_path):
    client, _ = make_client(tmp_path)
    section = _prompt_section(client.get("/config").data.decode())
    ids = re.findall(r'<details class="cfg-prompt" id="prompt-([\w-]+)">', section)
    assert ids == ["house-voice", "save-depth", "filing", "brief", "source-summary",
                   "source-extraction", "batch-triage"]
    assert "badge-fail" not in section
    assert "<textarea" not in section
    from intel.voice import HOUSE_VOICE

    assert HOUSE_VOICE.strip().splitlines()[0] in section


def test_code_prompts_survive_import_failures(tmp_path, monkeypatch):
    client, _ = make_client(tmp_path)
    assert client.get("/config").status_code == 200  # import everything once, then break one
    monkeypatch.setitem(sys.modules, "intel.voice", None)  # import of intel.voice now fails
    r = client.get("/config")
    assert r.status_code == 200
    section = _prompt_section(r.data.decode())
    assert "Could not load intel.voice.HOUSE_VOICE: ModuleNotFoundError" in section
    assert section.count('<span class="badge badge-fail">unavailable</span>') == 1
