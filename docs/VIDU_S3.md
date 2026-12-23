# Vidu S3 Native CUDA Engine Guide

This guide covers downloading models, building the native C++20/CUDA Vidu S3 engine (`vidu_generate` / `vidu_validate`), running CLI generation, multi-GPU modes, and launching the interactive Web Voice Demo.

---

## 1. Prerequisites (Ubuntu / Linux)

- **GPU**: NVIDIA RTX 5090 (`sm_120`, 32 GB), RTX 4090 (`sm_89`, 24 GB), RTX 3090 (`sm_86`, 24 GB), or RTX 2080 Ti (`sm_75`, 11 GB / multi-GPU)
- **CUDA Toolkit**: `12.1+` for RTX 4090 / 3090 / 2080 Ti; `12.8+` for RTX 5090 (Blackwell MXFP8 / NVFP4)
- **Build tools**: CMake `3.25+`, Ninja (recommended), C++20 compiler, `build-essential`, `libssl-dev`, `ffmpeg` / `ffprobe`
- **Python**: `3.10+` with CUDA-enabled PyTorch `2.8.0` (provides LibTorch & cuDNN 9 headers/libraries)
- **Web Demo (optional)**: Node.js `22+` for building the React frontend

---

## 2. Download Model Bundle

Download the unified model bundle from [`locraftapp/vidu-s3-avatar-mini-int4`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4) (includes Vidu S3 Avatar Mini Backbone/Refiner, Wan2.2/LightVAE/Audio VAE, T5Gemma-9B INT4, wav2vec2, NanoVSR, and shared `tts/`, `asr/`, `vad/`):

```bash
huggingface-cli download locraftapp/vidu-s3-avatar-mini-int4 \
  --local-dir models/avatar-mini-int4

# Optional: skip the 12.63 GiB Blackwell NVFP4 weights on non-Blackwell GPUs (RTX 4090 / 3090 / 2080 Ti)
huggingface-cli download locraftapp/vidu-s3-avatar-mini-int4 \
  --local-dir models/avatar-mini-int4 \
  --exclude "diffusion_models/*_nvfp4.*"
```

---

## 3. Build (`vidu_generate` & `vidu_validate`)

```bash
cuda_arch=120 # use 89 for RTX 4090, 86 for RTX 3090, 75 for RTX 2080 Ti
cuda_root=/usr/local/cuda-12.8
build="$PWD/build-sm$cuda_arch"
models="$PWD/models/avatar-mini-int4"

python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128

torch_root=$(.venv/bin/python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cudnn_root="$torch_root/../nvidia/cudnn"

cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  -DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=OFF \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build "$build" --target vidu_generate vidu_validate -j "$(nproc)"
```

> Tip: Set `-DLOCAVATAR_BUILD_H3=ON` to build both Vidu S3 and SenseNova-Realita H3 in the same build directory.

---

## 4. CLI Generation

```bash
nv="$torch_root/../nvidia"
export LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Inspect model bundle
"$build/bin/vidu_validate" "$models" inspect

# RTX 5090 (MXFP8 + SageAttention + 2x NanoVSR -> 768x1280 @ 40.66 fps / 960x1600 @ 26.99 fps)
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
  --weight-cache runs/weight-cache \
  --cache-backbone-mxfp8 --cache-refiner-mxfp8 --cache-text-bf16 --sage-attention all \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output output.mp4

# Optional: Blackwell NVFP4 mode on RTX 5090 (CUDA 12.8+, auto-loads pre-exported *_nvfp4.safetensors)
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
  --cache-backbone-nvfp4 --cache-refiner-nvfp4 --sage-attention all \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output output-nvfp4.mp4
```

- **RTX 4090 (`sm_89`, 24 GB) cache flags (important)**:
  - **CLI / two-stage `--batch-daemon`**: never pass `--cache-refiner-bf16` (~19 GiB, OOMs even at `384`) or `--cache-text-bf16` (~17 GiB). Use `--cache-backbone-bf16 --sage-attention all` for `<=384` (up to **24.29–24.72 fps** at `288×2`), and omit `--cache-backbone-bf16` (using packed INT4 Backbone `--sage-attention all`) for `>=480` so all resolutions up to `768×1344` run OOM-free.
  - **Interactive `--live-worker` / Web Demo**: **omit `--cache-backbone-bf16`** and pass `--sage-attention all` only. Keeping BF16 Backbone (~14 GiB) + INT8 Refiner (~9.5 GiB) > 23.5 GiB forces Unified Memory PCIe thrashing every turn (cutting FPS in half: `288×2` `24.57 → 13.61 fps`, `384×2` `15.63 → 8.88 fps`), whereas compact INT4 Backbone (~5.5 GiB) + INT8 Refiner (~9.5 GiB) stays hot in HBM (~15 GiB total) for **24.57 fps** at `288×2` and **15.63 fps** at `384×2`.
- **Fast warm reloads (`--weight-cache`)**: persists folded AdaLN & pre-packed weights on local SSD/NVMe, cutting Backbone + Refiner load time from ~60 s down to **~4.7 s** (`PSNR = inf` bit-exact parity).
- **RTX 5090 Dual-Resident Live Worker**: `vidu_generate --live-worker` automatically keeps both MXFP8/NVFP4 Backbone and Refiner resident in native HBM on `>= 28 GiB` GPUs with an async pinned-memory pipe writer, reaching **29.7 fps** at `480×640 → 960×1280` (`480×2` SR).
- **Low-Resolution Background Stability Note (`<= 480`)**: Vidu S3 runs its Backbone at **half** the `--avatar-size` (Refiner upscales 2×), whereas official presets (`384` / `512`) specify Backbone pixel area (Refiner output `~576–768` short side). At `--avatar-size` short side `288` / `384` / `480`, the Backbone operates on tiny latent grids (`9×12` / `12×16` / `15×20` tokens) with unscaled integer spatial RoPE, which can cause whole-frame/background wobble or occasional background hallucinations past the 7-chunk (3.0 s, `f=73`) KV-cache eviction boundary (verified identically in the official PyTorch `Vidu-S3` reference). Both Web and Desktop live modes use a single-seed 3.0 s `pingpong` idle loop to eliminate cross-seed idle seams; for rock-solid backgrounds at `<= 480` real-time, prefer **SenseNova-Realita H3**, and use **Vidu S3** at `>= 640` / `768` when background stability is critical.

### Multi-GPU & Single RTX 2080 Ti (`sm_75`)

- **2-GPU / 4-GPU concurrent pipeline (`--pipeline`)**: keeps Backbone resident on GPU(s) `0` (or `0,1`) and Refiner + VAE + NanoVSR on GPU(s) `1` (or `2,3`) with overlapped streaming.
- **2, 3, 4, or 8 GPUs (layer-sharded sequential)**: pass `--no-pipeline` and set `LOCAVATAR_BACKBONE_DEVICES` / `LOCAVATAR_REFINER_DEVICES`.
- **Single RTX 2080 Ti (11 GB, offline)**: supports up to `384×640` + 2× NanoVSR (`768×1280`) via automatic Unified Memory (`--fast-math --no-pipeline`).

See [docs/LINUX_NVIDIA.md](LINUX_NVIDIA.md) and [docs/BENCHMARKS.md](BENCHMARKS.md) for the full multi-GPU matrix and benchmark methodology.

---

## 5. Interactive Web Voice Demo

```bash
# Install Python bridge dependencies (ensure onnxruntime-gpu is installed for CUDA TTS)
.venv/bin/python -m pip install -r apps/web/server/vidu_live_requirements.txt

# Build React frontend (Node.js 22+)
(cd apps/web && npm ci && npm run build)

# Launch Web Demo (defaults to Vidu S3; auto-detects RTX 5090 / 4090 profile)
ENGINE="$build/bin/vidu_generate" MODELS="$models" VENV="$PWD/.venv" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894 --weight-cache runs/weight-cache
```

- Open `http://localhost:8894` (or use `--allowed-origin https://your-proxy-host` behind a reverse proxy).
- Switch resolutions live (`288x2`, `384`, `384x2`, `480`, `480x2`, `512`, `640`, `768`), upload any portrait, clone a voice, or connect any OpenAI-compatible LLM.
