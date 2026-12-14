#!/usr/bin/env bash
# Launch the LocAvatar live demo on macOS Apple Silicon (MLX) with Vidu-S3 or H3 SenseNova-Realita.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
engine_type="${ENGINE_TYPE:-vidu-s3}"
build="${BUILD:-$root/build-mlx}"
python_bin="${PYTHON:-$root/../workspace/pi-h3-dwd-runtime/bin/python}"
models="${MODELS:-$root/../models/Vidu-S3}"

cd "$root"

if [[ "$engine_type" == "h3" ]]; then
  engine_bin="${ENGINE:-$build/bin/h3_live_worker}"
  models="${MODELS:-$root/../models/MiniMax-H3}"
else
  engine_bin="${ENGINE:-$build/bin/vidu_generate}"
fi

exec "$python_bin" apps/web/server/vidu_live.py \
  --engine "$engine_bin" \
  --models "$models" \
  --image "${IMAGE:-assets/demo/avatar_example_image.png}" \
  --work "${WORK:-$root/runs/web-mlx}" \
  "$@"
