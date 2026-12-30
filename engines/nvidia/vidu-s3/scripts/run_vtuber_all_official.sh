#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi
exec "$PY" "$ROOT/benchmarks/official/run_vtuber_official_compare.py" \
  --run-2x-ids "ex1_char1_anime,ex2_char1_hanfu" \
  --skip-existing \
  "$@"
