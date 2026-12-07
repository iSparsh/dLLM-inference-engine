#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
log=$(mktemp)
trap 'rm -f "$log"' EXIT
bash tools/fetch_golden.sh
uv run pytest tests/test_ops.py -k 'silu_mul or add_rmsnorm or select_commit' -v -rs | tee "$log"
if grep -Eq 'SKIPPED|[0-9]+ skipped' "$log"; then exit 1; fi
uv run pytest tests/test_select_live.py -v -rs | tee "$log"
if grep -Eq 'SKIPPED|[0-9]+ skipped' "$log"; then exit 1; fi
