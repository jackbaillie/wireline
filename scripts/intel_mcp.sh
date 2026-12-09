#!/usr/bin/env bash
# Serve the read-only intelligence MCP over the local store. intel_mcp.py loads the checkout's
# .env and picks the store (INTEL_DB, else intel.sqlite3 in INTEL_STATE_DIR).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 "$ROOT/scripts/intel_mcp.py" serve
