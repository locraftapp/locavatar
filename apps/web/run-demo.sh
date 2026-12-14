#!/usr/bin/env bash
# Launch the LocAvatar live demo supporting both SenseNova-Realita (H3, default) and Vidu S3.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${VENV:-$root/.venv}"
models="${MODELS:-$root/models/avatar-mini-int4}"
if [[ -n "${H3_MODELS:-}" ]]; then
  h3_models="$H3_MODELS"
elif [[ -d "$root/models/h3-realtime" ]]; then
  h3_models="$root/models/h3-realtime"
elif [[ -d "$root/models/SenseNova-Realita-V1.0-Comfyui" ]]; then
  h3_models="$root/models/SenseNova-Realita-V1.0-Comfyui"
else
  h3_models="$root/models/h3-realtime"
fi
if [[ -n "${FLASHHEAD_MODELS:-}" ]]; then
  flashhead_models="$FLASHHEAD_MODELS"
elif [[ -d "$root/models/SoulX-FlashHead-1_3B-Lite" ]]; then
  flashhead_models="$root/models/SoulX-FlashHead-1_3B-Lite"
elif [[ -d "$root/../models/SoulX-FlashHead-1_3B-Lite" ]]; then
  flashhead_models="$root/../models/SoulX-FlashHead-1_3B-Lite"
else
  flashhead_models="$root/models/SoulX-FlashHead-1_3B-Lite"
fi
engine_type="${ENGINE_TYPE:-h3}"

cd "$root"

# PyTorch and the ONNX Runtime CUDA provider load libraries from the NVIDIA wheels.
shopt -s nullglob
nvidia_libs=("$venv"/lib/python*/site-packages/nvidia/*/lib)
if ((${#nvidia_libs[@]})); then
  cuda_lib_path=$(IFS=:; printf '%s' "${nvidia_libs[*]}")
  export LD_LIBRARY_PATH="$cuda_lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

bin_dir="${BIN_DIR:-$root/build/bin}"
s3_engine="${S3_ENGINE:-${ENGINE:-$bin_dir/vidu_generate}}"
h3_engine="${H3_ENGINE:-$bin_dir/h3_stream_daemon}"

exec "$venv/bin/python" apps/web/server/vidu_live.py \
  --engine-type "$engine_type" \
  --engine "$h3_engine" \
  --h3-engine "$h3_engine" \
  --s3-engine "$s3_engine" \
  --models "$models" \
  --h3-models "$h3_models" \
  --flashhead-models "$flashhead_models" \
  --h3-variant "${H3_VARIANT:-nvfp4-auto}" \
  --h3-attention "${H3_ATTENTION:-sage-int8}" \
  --asr "${ASR:-$models/asr/sensevoice-small-int8}" \
  --moss "${MOSS:-$models/tts/moss-tts-nano-onnx}" \
  --vad "${VAD:-$models/vad/silero_vad.onnx}" \
  --image "${IMAGE:-assets/demo/avatar_example_image.png}" \
  --work "${WORK:-$root/runs/web}" \
  "$@"
