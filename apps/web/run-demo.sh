#!/usr/bin/env bash
# Launch the Vidu Avatar live demo against a locally built engine.
#
# The CUDA shared libraries ship inside the toolchain venv's `nvidia` wheels rather than in
# the system linker path, so every one of their lib directories goes on LD_LIBRARY_PATH:
# LibTorch needs cudnn/nvrtc/nvjitlink, and onnxruntime's CUDA provider additionally needs
# cufft, curand, cusparse and cublas or it silently falls back to the CPU.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${VENV:-/root/locraft/benchmarks/rtx5090/toolchain/venv}"
export LD_LIBRARY_PATH="$(ls -d "$venv"/lib/python*/site-packages/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$root"
exec "$venv/bin/python" apps/web/server/vidu_live.py \
  --engine "${ENGINE:-/root/locraft/benchmarks/rtx5090/build-sm120/bin/vidu_generate}" \
  --models "${MODELS:-/root/locraft/models/avatar-mini-int4}" \
  --asr "${ASR:-/root/locraft/models/avatar-mini-int4/asr/sensevoice-small-int8}" \
  --moss "${MOSS:-/root/locraft/models/avatar-mini-int4/tts/moss-tts-nano-onnx}" \
  --vad "${VAD:-/root/locraft/models/avatar-mini-int4/vad/silero_vad.onnx}" \
  --image "${IMAGE:-assets/demo/avatar_example_image.png}" \
  --work "${WORK:-/root/locraft/web-work}" \
  "$@"
