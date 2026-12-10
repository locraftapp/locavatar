#!/usr/bin/env bash
# Launch the Vidu Avatar live demo against a locally built engine.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${VENV:-$root/.venv}"
models="${MODELS:-$root/models/avatar-mini-int4}"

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

exec "$venv/bin/python" apps/web/server/vidu_live.py \
  --engine "${ENGINE:-$root/build/bin/vidu_generate}" \
  --models "$models" \
  --asr "${ASR:-$models/asr/sensevoice-small-int8}" \
  --moss "${MOSS:-$models/tts/moss-tts-nano-onnx}" \
  --vad "${VAD:-$models/vad/silero_vad.onnx}" \
  --image "${IMAGE:-assets/demo/avatar_example_image.png}" \
  --work "${WORK:-$root/runs/web}" \
  "$@"
