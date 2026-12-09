"""Where the pipeline keeps its state, resolved the same way by every script, the MCP server and
the UI.

- ``INTEL_STATE_DIR``: the state directory (store, locks, ledgers, usage log, default wiki);
  default ``state/`` in the checkout.
- ``INTEL_DB``: the store file; default ``intel.sqlite3`` in the state directory.

A relative value is taken from the Wireline checkout, not the working directory, so a timer, a
shell and the UI agree on one store and one lock.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_NAME = "intel.sqlite3"


def checkout_path(value: str, root: Path = REPO_ROOT) -> Path:
    """A configured path; a relative one is taken from ``root`` (the checkout), not the cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def state_dir() -> Path:
    """``INTEL_STATE_DIR``, else ``state/`` in the checkout."""
    configured = os.getenv("INTEL_STATE_DIR", "").strip()
    return checkout_path(configured) if configured else REPO_ROOT / "state"


def db_path() -> Path:
    """``INTEL_DB``, else ``intel.sqlite3`` in the state directory."""
    configured = os.getenv("INTEL_DB", "").strip()
    return checkout_path(configured) if configured else state_dir() / DB_NAME
