"""Configuration — one dataclass from the environment and the checkout's settings files.

Settings load through the pipeline's own loader (``src/intel/envfile.py``), so the UI and the
pipeline agree on parsing and precedence. Highest first: the process environment, then
``ui/.env``, then the checkout's ``configs/settings.env``, then the checkout's ``.env``. Variables
already set are never overwritten. All paths are absolute; tests inject their own Config rather
than monkeypatching the environment.

Every pipeline path defaults to the repository this UI ships in (``ui/`` sits inside the
pipeline checkout); ``WIRELINE_ROOT`` points the UI at a pipeline checkout elsewhere. Relative
pipeline paths are interpreted from the pipeline checkout, not from the UI's working directory.
"""

from __future__ import annotations

import importlib.util
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO_ROOT.parent

# The pipeline's own scheduled services (ops/systemd): watched on Ops and runnable from there.
DEFAULT_OPS_UNITS = (
    "wireline-collect",
    "wireline-collect-x",
    "wireline-inbox-analyze",
    "wireline-triage",
    "wireline-wiki",
)

# The pipeline's settings loader, loaded from this checkout's file. Config resolves before
# intel_bridge puts the intel package on sys.path (and that path may name another checkout), so
# the module is loaded by location under a private name instead of imported as ``intel.envfile``.
_ENVFILE_SPEC = importlib.util.spec_from_file_location(
    "_wireline_envfile", PIPELINE_ROOT / "src/intel/envfile.py")
envfile = importlib.util.module_from_spec(_ENVFILE_SPEC)
_ENVFILE_SPEC.loader.exec_module(envfile)


def load_settings() -> None:
    """Fill ``os.environ`` from ``ui/.env``, then the checkout's settings files; set variables win."""
    for key, value in envfile.read_env_file(REPO_ROOT / ".env").items():
        os.environ.setdefault(key, value)
    envfile.load_settings(PIPELINE_ROOT)


def _csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Config:
    """Everything the app needs, resolved once at startup."""

    secret_key: str  # session signing key
    port: int = 8300
    bind_extra: str = ""  # one more address to listen on beside 127.0.0.1 (CENTRE_BIND_EXTRA)
    centre_db: Path = REPO_ROOT / "state/centre.sqlite3"
    intel_db: Path = PIPELINE_ROOT / "state/intel.sqlite3"
    intel_state_dir: Path = PIPELINE_ROOT / "state"
    intel_src: Path = PIPELINE_ROOT / "src"
    # Where send-to-project discovers local checkouts: PROJECTS_ROOT, else the pipeline's
    # PROJECTS_DIR, else the pipeline's sibling directories.
    projects_root: Path = PIPELINE_ROOT.parent
    project_hosts_config: Path = PIPELINE_ROOT / "configs/project-hosts.json"
    # Active routing map + ``_dormant`` parked projects — Projects page and send-to-project pickers.
    projects_map_path: Path = PIPELINE_ROOT / "configs/projects.json"
    profile_path: Path = PIPELINE_ROOT / "configs/profile.md"
    # The source lanes (feeds, HN, GitHub repos, Telegram channels) — editable via /config.
    sources_config_path: Path = PIPELINE_ROOT / "configs/sources.json"
    # The wiki folder (``WIKI_DIR``); unset means ``wiki/`` in the state directory, as the
    # pipeline's ``intel.wiki_layout.wiki_dir`` resolves it. Read via ``wiki_dir``.
    wiki_path: Path | None = None
    poll_interval: int = 60  # seconds between ops snapshots
    journal_lines: int = 8  # journal tail per failing unit
    extra_units: tuple[str, ...] = ()  # user units to watch beside ops_units and wireline-ui
    ops_units: tuple[str, ...] = DEFAULT_OPS_UNITS  # the pipeline's units; Ops can start these
    demo: bool = False  # CENTRE_DEMO=1 (`wireline.py demo --ui`): Ops never starts a unit

    @property
    def about_me_path(self) -> Path:
        """The shared "about me" context: a sibling of profile.md, like preferences-learned.md."""
        return self.profile_path.with_name("about-me.md")

    @property
    def wiki_dir(self) -> Path:
        """``WIKI_DIR``, else ``wiki/`` in the state directory."""
        return self.wiki_path or self.intel_state_dir / "wiki"

    @property
    def preferences_path(self) -> Path:
        """The scorer's learned preferences: a sibling of profile.md."""
        return self.profile_path.with_name("preferences-learned.md")

    @classmethod
    def from_env(cls) -> "Config":
        load_settings()
        secret = os.getenv("CENTRE_SECRET", "").strip()
        if not secret:
            # ephemeral fallback: form tokens go stale on every restart; set CENTRE_SECRET in .env
            secret = secrets.token_hex(32)
        root = PIPELINE_ROOT / Path(os.getenv("WIRELINE_ROOT") or ".").expanduser()

        def path(env: str, default: Path, *, relative_to: Path = root) -> Path:
            return relative_to / Path(os.getenv(env) or default).expanduser()

        return cls(
            secret_key=secret,
            port=int(os.getenv("CENTRE_PORT", "8300")),
            bind_extra=os.getenv("CENTRE_BIND_EXTRA", "").strip(),
            centre_db=path("CENTRE_DB", REPO_ROOT / "state/centre.sqlite3", relative_to=REPO_ROOT),
            # As intel.paths resolves them, against WIRELINE_ROOT: INTEL_DB, else the store in
            # INTEL_STATE_DIR.
            intel_state_dir=(state := path("INTEL_STATE_DIR", root / "state")),
            intel_db=path("INTEL_DB", state / "intel.sqlite3"),
            intel_src=path("INTEL_SRC", root / "src"),
            projects_root=path("PROJECTS_ROOT", Path(os.getenv("PROJECTS_DIR") or root.parent)),
            project_hosts_config=path("PROJECT_HOSTS_CONFIG", root / "configs/project-hosts.json"),
            projects_map_path=path("CENTRE_PROJECTS_MAP", root / "configs/projects.json"),
            profile_path=path("CENTRE_PROFILE_PATH", root / "configs/profile.md"),
            sources_config_path=path("CENTRE_SOURCES_CONFIG", root / "configs/sources.json"),
            wiki_path=path("WIKI_DIR", root) if os.getenv("WIKI_DIR", "").strip() else None,
            poll_interval=int(os.getenv("CENTRE_POLL_INTERVAL", "60")),
            extra_units=_csv(os.getenv("CENTRE_EXTRA_UNITS", "")),
            ops_units=_csv(os.getenv("CENTRE_OPS_UNITS", "")) or DEFAULT_OPS_UNITS,
            demo=os.getenv("CENTRE_DEMO", "").strip() == "1",
        )
