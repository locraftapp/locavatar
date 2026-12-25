#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT="${PORT:-8894}"
BENCH_DIR="${LOCAVATAR_BENCHMARK_DIR:-$ROOT/../official_benchmark}"

exec "$ROOT/.venv/bin/python" "$ROOT/apps/web/server/edit_live.py" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --dist "$ROOT/apps/web/dist" \
  --benchmark-dir "$BENCH_DIR" "$@"
