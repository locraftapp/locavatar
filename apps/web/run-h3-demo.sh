#!/usr/bin/env bash
# Launch the LocAvatar live demo backed by SenseNova-Realita-V1.0 (H3).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${VENV:-$root/.venv}"
# Speech assets (SenseVoice ASR, MOSS-TTS-Nano, Silero VAD) live in the avatar bundle.
models="${MODELS:-$root/models/avatar-mini-int4}"
# H3 / SenseNova-Realita-V1.0 ComfyUI-layout model bundle.
h3_models="${H3_MODELS:-/mnt/WujieAITeam/private/zgp/locraft/locavatar/SenseNova-Realita-V1.0-Comfyui}"

cd "$root"

shopt -s nullglob
nvidia_libs=("$venv"/lib/python*/site-packages/nvidia/*/lib)
if ((${#nvidia_libs[@]})); then
  cuda_lib_path=$(IFS=:; printf '%s' "${nvidia_libs[*]}")
  export LD_LIBRARY_PATH="$cuda_lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "$venv/bin/python" apps/web/server/vidu_live.py \
  --engine-type h3 \
  --engine "${ENGINE:-$root/build/bin/h3_stream_daemon}" \
  --models "$models" \
  --h3-models "$h3_models" \
  --h3-variant "${H3_VARIANT:-nvfp4-dwd}" \
  --asr "${ASR:-$models/asr/sensevoice-small-int8}" \
  --moss "${MOSS:-$models/tts/moss-tts-nano-onnx}" \
  --vad "${VAD:-$models/vad/silero_vad.onnx}" \
  --image "${IMAGE:-assets/demo/avatar_example_image.png}" \
  --work "${WORK:-$root/runs/web-h3}" \
  "$@"
