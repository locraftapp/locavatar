#!/usr/bin/env bash
# Launch the LocAvatar live demo defaulting to SenseNova-Realita-V1.0 (H3), with Vidu S3 switchable in UI.
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ENGINE_TYPE="${ENGINE_TYPE:-h3}"
exec "$dir/run-demo.sh" "$@"
