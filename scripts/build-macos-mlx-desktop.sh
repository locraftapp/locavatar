#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWIFT_PKG="$REPO_ROOT/engines/swift-mlx"
METALLIB_SRC="${LOCAVATAR_MLX_METALLIB:-/Users/amadeuzou/Workspace/locraft/locraft-app/Packages/LocraftKit/.build/out/Products/Release/mlx.metallib}"

echo "=== 1. Building Pure Swift MLX native engine (locavatar-mlx, ZERO Python) ==="
cd "$SWIFT_PKG"
swift build --build-system native -c release
BIN_SRC="$SWIFT_PKG/.build/arm64-apple-macosx/release/locavatar-mlx"
if [ ! -f "$BIN_SRC" ]; then
  echo "ERROR: Missing compiled binary $BIN_SRC" >&2
  exit 1
fi

if [ ! -f "$METALLIB_SRC" ]; then
  # Fallback: check alongside previously built binary
  if [ -f "$SWIFT_PKG/.build/arm64-apple-macosx/release/mlx.metallib" ]; then
    METALLIB_SRC="$SWIFT_PKG/.build/arm64-apple-macosx/release/mlx.metallib"
  else
    echo "ERROR: Missing precompiled mlx.metallib (set LOCAVATAR_MLX_METALLIB)" >&2
    exit 1
  fi
fi

echo "=== 2. Populating build-swift-mlx/bin CLI symlinks ==="
CLI_BIN_DIR="$REPO_ROOT/build-swift-mlx/bin"
rm -rf "$CLI_BIN_DIR"
mkdir -p "$CLI_BIN_DIR"
cp -f "$BIN_SRC" "$CLI_BIN_DIR/locavatar-mlx"
cp -f "$METALLIB_SRC" "$CLI_BIN_DIR/mlx.metallib"
chmod +x "$CLI_BIN_DIR/locavatar-mlx"
for cmd in vidu_generate h3_live_worker h3_generate wearact_native wearact_convert_mlx loxi_native loxi_convert_mlx nanovsr_upscale; do
  ln -sf locavatar-mlx "$CLI_BIN_DIR/$cmd"
done

echo "=== 3. Staging Pure Swift MLX binary + mlx.metallib into Tauri resources/macos-mlx ==="
STAGE_DIR="$REPO_ROOT/apps/desktop/src-tauri/resources/macos-mlx"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -f "$BIN_SRC" "$STAGE_DIR/locavatar-mlx"
cp -f "$METALLIB_SRC" "$STAGE_DIR/mlx.metallib"
chmod +x "$STAGE_DIR/locavatar-mlx"
ls -lh "$STAGE_DIR"

echo "=== 4. Building React frontend ==="
cd "$REPO_ROOT/apps/desktop"
npm run build

echo "=== 5. Building macOS Tauri 2 Desktop App (.app) ==="
if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
mkdir -p src-tauri/target/release/build/examples src-tauri/target/release/build/deps
npx tauri build --config src-tauri/tauri.macos.conf.json

APP_BUNDLE="$REPO_ROOT/apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app"
echo "=== DONE: $APP_BUNDLE ==="
ls -lh "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/"
otool -L "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/locavatar-mlx"
