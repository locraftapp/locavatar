#!/usr/bin/env bash
# One-command build + benchmark script for WearAct-480p pure C++/CUDA engine on RTX 4090 (sm_89) or RTX 5090 (sm_120).
# Usage:
#   WEARACT_FP8_DIR=/path/to/wearact-480p-fp8 \
#   WEARACT_BASE_DIR=/path/to/Wan2.2-TI2V-5B \
#   WEARACT_INPUT_VIDEO=/path/to/dance_01/video.mp4 \
#   WEARACT_REF_IMAGE=/path/to/dance_01/garment.png \
#   engines/nvidia/wearact/scripts/run_wearact_4090_bench.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/wearact-bench}"
mkdir -p "$OUT_DIR"

# Auto-detect GPU SM architecture (89=RTX 4090, 90=H100, 120=RTX 5090)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')
CUDA_ARCH="${CUDA_ARCH:-$GPU_CC}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-wearact-sm${CUDA_ARCH}}"

echo "=== WearAct-480p Native C++/CUDA Build & Benchmark ==="
echo "GPU       : ${GPU_NAME} (sm_${CUDA_ARCH})"
echo "Build dir : ${BUILD_DIR}"

CUDNN_ROOT="${LOCAVATAR_CUDNN_ROOT:-$($PYTHON_BIN -c 'import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])')}"
export LD_LIBRARY_PATH="${CUDNN_ROOT}/lib:${LD_LIBRARY_PATH:-}"

if [[ ! -x "${BUILD_DIR}/bin/wearact_native" ]]; then
  cmake -S "$REPO_ROOT/engines/nvidia/wearact/native" -B "$BUILD_DIR" \
    -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DLOCAVATAR_CUDNN_ROOT="$CUDNN_ROOT"
  cmake --build "$BUILD_DIR" --target wearact_native -j "$(nproc)"
fi

FP8_DIR="${WEARACT_FP8_DIR:-$REPO_ROOT/models/wearact-480p-fp8}"
if [[ ! -f "$FP8_DIR/wearact-480p-fp8-e4m3.safetensors" ]]; then
  echo "Downloading locraftapp/wearact-480p-fp8 -> $FP8_DIR ..."
  huggingface-cli download locraftapp/wearact-480p-fp8 \
    --local-dir "$FP8_DIR" --exclude "demos/*"
fi

COND_FILE="${WEARACT_COND:-$OUT_DIR/cond.safetensors}"
PROMPT="${WEARACT_PROMPT:-Replace the person's top with the jacket in [image1], preserving the person's face, hairstyle, pose, and background.}"
if [[ ! -f "$COND_FILE" ]]; then
  if [[ -z "${WEARACT_BASE_DIR:-}" ]]; then
    echo "ERROR: Set WEARACT_COND (pre-encoded cond.safetensors) or WEARACT_BASE_DIR (Wan2.2-TI2V-5B) to encode prompt." >&2
    exit 1
  fi
  "$PYTHON_BIN" "$REPO_ROOT/engines/nvidia/wearact/encode_prompt.py" \
    --base-dir "$WEARACT_BASE_DIR" --prompt "$PROMPT" --out "$COND_FILE"
fi

INPUT_VIDEO="${WEARACT_INPUT_VIDEO:-}"
REF_IMAGE="${WEARACT_REF_IMAGE:-}"
if [[ -z "$INPUT_VIDEO" || -z "$REF_IMAGE" ]]; then
  echo "ERROR: Set WEARACT_INPUT_VIDEO and WEARACT_REF_IMAGE." >&2
  exit 1
fi

for RES in "480 832" "384 672"; do
  read -r W H <<< "$RES"
  echo ""
  echo ">>> Running wearact_native @ ${W}x${H} (125 frames, 2-stream async, sm_${CUDA_ARCH}) ..."
  "${BUILD_DIR}/bin/wearact_native" \
    --dit "$FP8_DIR/wearact-480p-fp8-e4m3.safetensors" \
    --vae-enc "$FP8_DIR/wan22_vae_encoder_bf16.safetensors" \
    --vae-dec "$FP8_DIR/lightvae_wan22_64ch_decoder.safetensors" \
    --cond "$COND_FILE" \
    --input-video "$INPUT_VIDEO" \
    --ref-image "$REF_IMAGE" \
    --width "$W" --height "$H" --max-frames 125 --fps 22 \
    --out-mp4 "$OUT_DIR/wearact_sm${CUDA_ARCH}_${W}x${H}.mp4"
done
