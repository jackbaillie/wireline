import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import centre.config as config_module
from centre.config import Config


@contextmanager
def _isolated(ui):
    """Point the UI at ``ui`` inside a scratch pipeline checkout, away from this checkout's files."""
    with (
        mock.patch.object(config_module, "REPO_ROOT", ui),
        mock.patch.object(config_module, "PIPELINE_ROOT", ui.parent),
    ):
        yield


def test_settings_precedence_matches_the_pipeline(tmp_path):
    ui = tmp_path / "ui"
    (tmp_path / "configs").mkdir()
    ui.mkdir()
    (tmp_path / ".env").write_text(
        "CENTRE_PORT=8401\nCENTRE_BIND_EXTRA=10.0.0.1 # note\n"
        "CENTRE_POLL_INTERVAL=11\nCENTRE_SECRET=from-secrets\n")
    (tmp_path / "configs/settings.env").write_text(
        "CENTRE_PORT=8402\nCENTRE_POLL_INTERVAL=12\nCENTRE_SECRET=from-settings\n")
    (ui / ".env").write_text("CENTRE_POLL_INTERVAL=13\nCENTRE_SECRET=from-ui\n")
    with (
        mock.patch.dict(os.environ, {"CENTRE_SECRET": "from-process"}, clear=True),
        _isolated(ui),
    ):
        config = Config.from_env()

    assert config.secret_key == "from-process"  # the process environment beats every file
    assert config.poll_interval == 13           # ui/.env beats the checkout's files
    assert config.port == 8402                  # configs/settings.env beats .env
    assert config.bind_extra == "10.0.0.1"      # .env alone sets the rest, with comment rules


def test_from_env_reads_bind_units_and_pipeline_root(tmp_path):
    root = tmp_path / "pipeline"
    with (
        mock.patch.dict(
            os.environ,
            {
                "WIRELINE_ROOT": str(root),
                "CENTRE_BIND_EXTRA": " 10.0.0.5 ",
                "CENTRE_OPS_UNITS": "collect, triage,,",
                "CENTRE_PORT": "8400",
            },
            clear=True,
        ),
        _isolated(tmp_path / "ui"),
    ):
        config = Config.from_env()

    assert config.port == 8400
    assert config.bind_extra == "10.0.0.5"
    assert config.ops_units == ("collect", "triage")
    assert config.intel_db == root / "state/intel.sqlite3"
    assert config.intel_src == root / "src"
    assert config.projects_root == tmp_path
    assert config.profile_path == root / "configs/profile.md"
    assert config.preferences_path == root / "configs/preferences-learned.md"
    assert config.about_me_path == root / "configs/about-me.md"


def test_from_env_defaults_without_overrides(tmp_path):
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        _isolated(tmp_path / "ui"),
    ):
        config = Config.from_env()

    assert config.bind_extra == ""
    assert config.ops_units == config_module.DEFAULT_OPS_UNITS
    assert config.intel_db == tmp_path / "state/intel.sqlite3"
    assert config.secret_key  # an ephemeral key when CENTRE_SECRET is unset
    assert config.sources_config_path == tmp_path / "configs/sources.json"


def test_root_env_configures_the_ui_and_ui_env_wins(tmp_path):
    ui = tmp_path / "ui"
    ui.mkdir()
    (tmp_path / ".env").write_text(
        f"PROJECTS_DIR={tmp_path / 'code'}\nCENTRE_PORT=8401\nCENTRE_BIND_EXTRA=10.0.0.1\n")
    (ui / ".env").write_text("CENTRE_PORT=8402\n")
    with mock.patch.dict(os.environ, {}, clear=True), _isolated(ui):
        config = Config.from_env()

    assert config.port == 8402                       # ui/.env wins where both set it
    assert config.bind_extra == "10.0.0.1"           # the root .env alone configures the rest
    assert config.projects_root == tmp_path / "code"  # PROJECTS_DIR, the pipeline's setting


def test_projects_root_overrides_projects_dir(tmp_path):
    env = {"PROJECTS_DIR": str(tmp_path / "code"), "PROJECTS_ROOT": str(tmp_path / "ui-only")}
    with (
        mock.patch.dict(os.environ, env, clear=True),
        _isolated(tmp_path / "ui"),
    ):
        assert Config.from_env().projects_root == tmp_path / "ui-only"


def test_relative_intel_db_survives_setup_and_opens_same_store_from_ui(tmp_path, monkeypatch):
    checkout = Path(__file__).resolve().parents[2]
    pipeline = tmp_path / "pipeline"
    ui = pipeline / "ui"
    configs = pipeline / "configs"
    ui.mkdir(parents=True)
    configs.mkdir()
    shutil.copy(checkout / "configs/sources.example.json", configs)
    (pipeline / ".env").write_text("INTEL_DB=state/intel.sqlite3\n")
    subprocess.run([sys.executable, str(checkout / "wireline.py"), "setup",
                    "--root", str(pipeline), "--non-interactive", "--model-access", "omp"],
                   check=True, capture_output=True, timeout=5)
    store = pipeline / "state/intel.sqlite3"
    store.parent.mkdir()
    with sqlite3.connect(store) as db:
        db.execute("CREATE TABLE sample (name TEXT)")
        db.execute("INSERT INTO sample VALUES ('from the pipeline')")

    monkeypatch.chdir(ui)
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(config_module, "REPO_ROOT", ui),
        mock.patch.object(config_module, "PIPELINE_ROOT", pipeline),
    ):
        config = Config.from_env()

    assert config.intel_db == store
    with sqlite3.connect(f"{config.intel_db.as_uri()}?mode=ro", uri=True) as db:
        assert db.execute("SELECT name FROM sample").fetchone() == ("from the pipeline",)
