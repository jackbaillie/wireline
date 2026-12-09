#!/usr/bin/env python3
"""CLI/stdout entrypoint for the read-only local intel MCP server.

Loads the checkout's settings first (``configs/settings.env`` and ``.env``), so ``INTEL_DB``, ``INTEL_STATE_DIR``,
``PROJECTS_MAP`` and ``PROJECTS_DIR`` match what the pipeline scripts use.
"""
from __future__ import annotations

import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))

from intel.envfile import load_settings  # noqa: E402

load_settings(STACK_ROOT)

from intel.mcp_server import cli_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cli_main())
