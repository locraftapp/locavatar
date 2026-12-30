#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi
PORT="${LOCAVATAR_PORT:-8894}"
exec "$PY" "$ROOT/apps/web/server/vtuber_live.py" --host 0.0.0.0 --port "$PORT"
