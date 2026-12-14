#!/usr/bin/env bash
# Launch the LocAvatar live demo defaulting to SoulX-FlashHead-1.3B Lite,
# with Vidu S3 and SenseNova-Realita (H3) switchable in the Web UI when present.
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ENGINE_TYPE="${ENGINE_TYPE:-flashhead}"
exec "$dir/run-demo.sh" --size "${SIZE:-512}" "$@"
