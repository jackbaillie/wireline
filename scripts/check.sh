#!/usr/bin/env bash
# Usage: scripts/check.sh [--fast]
set -uo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

# Hooks export the caller's index/worktree. Tests create temporary Git repositories; inheriting
# these variables makes their `git add` mutate the commit's index instead of the fixture.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_PREFIX

fast=0
if [[ ${1-} == "--fast" ]]; then
    fast=1
    shift
fi
if (( $# != 0 )); then
    printf 'check: unsupported argument: %s\n' "$1" >&2
    exit 2
fi

output="$(mktemp)"
trap 'rm -f "$output"' EXIT
failures=0
total=0

run() {
    local label=$1
    local status
    shift
    total=$((total + 1))
    printf '%-32s ... ' "$label"
    if "$@" >"$output" 2>&1; then
        printf 'OK\n'
    else
        status=$?
        printf 'FAIL\n'
        cat "$output"
        failures=$((failures + 1))
        printf '  (exit %d)\n' "$status"
    fi
}

# One `bash -n` per file: given several files, it checks the first and treats the rest as arguments.
run "shell syntax" bash -c 'for f in scripts/*.sh scripts/hooks/*; do bash -n "$f" || exit 1; done'
run "sources config" env PYTHONPATH=src python3 -c 'from intel.sources import load_config, EXAMPLE_CONFIG_PATH; load_config(EXAMPLE_CONFIG_PATH)'
run "intelligence schema JSON" python3 -m json.tool schemas/intelligence_item.schema.json
run "lesson guards" python3 scripts/lesson_guards.py
run "Python tests" env PYTHONPATH=src python3 -m unittest discover -s tests

if (( fast == 0 )); then
    run "UI tests" bash -c 'cd ui && PYTHONPATH=src uv run python -m pytest tests/ -q'
fi

if (( failures == 0 )); then
    printf 'check: all %d gates passed\n' "$total"
    exit 0
fi

printf 'check: %d of %d gates FAILED\n' "$failures" "$total"
exit 1
