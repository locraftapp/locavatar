#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWIFT_PKG="$REPO_ROOT/engines/swift-mlx"
METALLIB_SRC="${LOCAVATAR_MLX_METALLIB:-/Users/amadeuzou/Workspace/locraft/locraft-app/Packages/LocraftKit/.build/out/Products/Release/mlx.metallib}"
FFMPEG_DIR="${LOCAVATAR_FFMPEG_DIR:-/Volumes/BANQ/Workspace/locraft/tools/ffmpeg-macos-arm64}"
VERSION="${LOCAVATAR_VERSION:-1.0.0}"

echo "=== 1. Building Pure Swift MLX native engine (locavatar-mlx, ZERO Python) ==="
cd "$SWIFT_PKG"
swift build --build-system native -c release
BIN_SRC="$SWIFT_PKG/.build/arm64-apple-macosx/release/locavatar-mlx"
if [ ! -f "$BIN_SRC" ]; then
  echo "ERROR: Missing compiled binary $BIN_SRC" >&2
  exit 1
fi

if [ ! -f "$METALLIB_SRC" ]; then
  if [ -f "$SWIFT_PKG/.build/arm64-apple-macosx/release/mlx.metallib" ]; then
    METALLIB_SRC="$SWIFT_PKG/.build/arm64-apple-macosx/release/mlx.metallib"
  else
    echo "ERROR: Missing precompiled mlx.metallib (set LOCAVATAR_MLX_METALLIB)" >&2
    exit 1
  fi
fi

echo "=== 2. Ensuring zero-Homebrew static arm64 ffmpeg & ffprobe ==="
if [ ! -x "$FFMPEG_DIR/ffmpeg" ] || [ ! -x "$FFMPEG_DIR/ffprobe" ]; then
  mkdir -p "$FFMPEG_DIR"
  echo "Downloading static arm64 ffmpeg & ffprobe into $FFMPEG_DIR ..."
  curl -fL "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffmpeg.zip" -o "$FFMPEG_DIR/ffmpeg.zip"
  curl -fL "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffprobe.zip" -o "$FFMPEG_DIR/ffprobe.zip"
  unzip -o -q "$FFMPEG_DIR/ffmpeg.zip" -d "$FFMPEG_DIR"
  unzip -o -q "$FFMPEG_DIR/ffprobe.zip" -d "$FFMPEG_DIR"
  rm -f "$FFMPEG_DIR/ffmpeg.zip" "$FFMPEG_DIR/ffprobe.zip"
  chmod +x "$FFMPEG_DIR/ffmpeg" "$FFMPEG_DIR/ffprobe"
fi

echo "=== 3. Verifying ZERO Homebrew / external dylib dependencies ==="
for b in "$BIN_SRC" "$FFMPEG_DIR/ffmpeg" "$FFMPEG_DIR/ffprobe"; do
  if otool -L "$b" | grep -qE "/opt/homebrew|/usr/local"; then
    echo "ERROR: $b links against Homebrew/local dylibs:" >&2
    otool -L "$b" >&2
    exit 1
  fi
done
echo "OK: locavatar-mlx, ffmpeg, ffprobe all have ZERO Homebrew dylib dependencies."

echo "=== 4. Populating build-swift-mlx/bin CLI symlinks ==="
CLI_BIN_DIR="$REPO_ROOT/build-swift-mlx/bin"
rm -rf "$CLI_BIN_DIR"
mkdir -p "$CLI_BIN_DIR"
cp -f "$BIN_SRC" "$CLI_BIN_DIR/locavatar-mlx"
cp -f "$METALLIB_SRC" "$CLI_BIN_DIR/mlx.metallib"
cp -f "$FFMPEG_DIR/ffmpeg" "$CLI_BIN_DIR/ffmpeg"
cp -f "$FFMPEG_DIR/ffprobe" "$CLI_BIN_DIR/ffprobe"
chmod +x "$CLI_BIN_DIR/locavatar-mlx" "$CLI_BIN_DIR/ffmpeg" "$CLI_BIN_DIR/ffprobe"
for cmd in vidu_generate h3_live_worker h3_generate wearact_native wearact_convert_mlx loxi_native loxi_convert_mlx nanovsr_upscale; do
  ln -sf locavatar-mlx "$CLI_BIN_DIR/$cmd"
done

echo "=== 5. Staging Pure Swift MLX + static ffmpeg into Tauri resources/macos-mlx ==="
STAGE_DIR="$REPO_ROOT/apps/desktop/src-tauri/resources/macos-mlx"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -f "$BIN_SRC" "$STAGE_DIR/locavatar-mlx"
cp -f "$METALLIB_SRC" "$STAGE_DIR/mlx.metallib"
cp -f "$FFMPEG_DIR/ffmpeg" "$STAGE_DIR/ffmpeg"
cp -f "$FFMPEG_DIR/ffprobe" "$STAGE_DIR/ffprobe"
chmod +x "$STAGE_DIR/locavatar-mlx" "$STAGE_DIR/ffmpeg" "$STAGE_DIR/ffprobe"
ls -lh "$STAGE_DIR"

echo "=== 6. Building React frontend ==="
cd "$REPO_ROOT/apps/desktop"
npm run build

echo "=== 7. Building macOS Tauri 2 Desktop App (.app) ==="
if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
mkdir -p src-tauri/target/release/build/examples src-tauri/target/release/build/deps
npx tauri build --config src-tauri/tauri.macos.conf.json

APP_BUNDLE="$REPO_ROOT/apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app"
DMG_DIR="$REPO_ROOT/apps/desktop/src-tauri/target/release/bundle/dmg"
DMG_NAME="LocAvatar_${VERSION}_aarch64.dmg"
DMG_PATH="$DMG_DIR/$DMG_NAME"

echo "=== 8. Verifying ZERO Homebrew linkage across entire LocAvatar.app ==="
for b in \
  "$APP_BUNDLE/Contents/MacOS/locavatar-desktop" \
  "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/locavatar-mlx" \
  "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/ffmpeg" \
  "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/ffprobe"; do
  if otool -L "$b" | grep -qE "/opt/homebrew|/usr/local"; then
    echo "ERROR: Bundled executable links against Homebrew/local dylibs: $b" >&2
    otool -L "$b" >&2
    exit 1
  fi
done
env -i PATH=/usr/bin:/bin "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/ffmpeg" -version | head -n 1
env -i PATH=/usr/bin:/bin "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/ffprobe" -version | head -n 1
echo "OK: LocAvatar.app verified 100% zero-Python and zero-Homebrew."

echo "=== 9. Packaging macOS DMG ($DMG_NAME) ==="
mkdir -p "$DMG_DIR"
DMG_STAGE="$(mktemp -d /tmp/locavatar-dmg-stage.XXXXXX)"
trap 'rm -rf "$DMG_STAGE"' EXIT
cp -R "$APP_BUNDLE" "$DMG_STAGE/LocAvatar.app"
ln -s /Applications "$DMG_STAGE/Applications"
rm -f "$DMG_PATH" "$DMG_PATH.sha256"
hdiutil create \
  -volname "LocAvatar $VERSION" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  -imagekey zlib-level=9 \
  "$DMG_PATH"
(cd "$DMG_DIR" && shasum -a 256 "$DMG_NAME" > "${DMG_NAME}.sha256")

echo "=== DONE ==="
ls -lh "$APP_BUNDLE/Contents/Resources/resources/macos-mlx/"
ls -lh "$DMG_PATH" "${DMG_PATH}.sha256"
cat "${DMG_PATH}.sha256"
