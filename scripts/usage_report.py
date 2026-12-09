#!/usr/bin/env python3
"""Summarize model calls from the usage meter (see src/intel/usage_report.py). Read-only.

    python3 scripts/usage_report.py [--days N | --hours N | --all] [--by day|role|purpose|model|backend|billing|purpose-model] [--json] [--live]
"""
from __future__ import annotations

import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)


if __name__ == "__main__":
    load_settings(STACK_ROOT)
    from intel.usage_report import cli_main  # noqa: E402
    raise SystemExit(cli_main())
