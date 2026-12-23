#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLX_PYTHON="${LOCAVATAR_MLX_PYTHON:-/Users/amadeuzou/Workspace/locraft/workspace/pi-h3-dwd-runtime/bin/python}"
MLX_PP="${LOCAVATAR_MLX_PYTHONPATH:-/Users/amadeuzou/Workspace/locraft/workspace/vidu-s3-transformers-runtime:/Users/amadeuzou/Workspace/locraft/workspace/vidu-s3-avatar-mini-runtime}"

echo "=== 1. Building macOS MLX wrappers (build-mlx/bin) ==="
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build-mlx" \
  -DLOCAVATAR_BACKEND=mlx \
  -DLOCAVATAR_MLX_PYTHON="$MLX_PYTHON" \
  -DLOCAVATAR_MLX_PYTHONPATH="$MLX_PP"
cmake --build "$REPO_ROOT/build-mlx"

echo "=== 2. Staging MLX wrappers into Tauri resources/macos-mlx ==="
STAGE_DIR="$REPO_ROOT/apps/desktop/src-tauri/resources/macos-mlx"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -a "$REPO_ROOT/build-mlx/bin/." "$STAGE_DIR/"
chmod +x "$STAGE_DIR/"*

echo "=== 3. Building React frontend ==="
cd "$REPO_ROOT/apps/desktop"
npm run build

echo "=== 4. Building macOS Tauri 2 Desktop App (.app) ==="
if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
mkdir -p src-tauri/target/release/build/examples src-tauri/target/release/build/deps
npx tauri build --config src-tauri/tauri.macos.conf.json

APP_BUNDLE="$REPO_ROOT/apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app"
echo "=== DONE: $APP_BUNDLE ==="
ls -ld "$APP_BUNDLE"
