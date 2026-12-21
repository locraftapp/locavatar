# SenseNova-Realita V1.0 (H3) Native CUDA Engine Guide

LocAvatar natively integrates **SenseNova-Realita V1.0** (MiniMax-H3 architecture) alongside **Vidu S3** via a standalone C++20/CUDA engine under [`engines/nvidia/h3`](../engines/nvidia/h3).

---

## 1. Key Capabilities & Optimizations

- **Unified Multimodal Avatar Modes**:
  - **RefA2V** (`--image` + `--driving-audio`): Portrait + driving speech audio → real-time audio-driven talking avatar (Web Voice Demo & dialogue showcase).
  - **RefA2VA** (`--image` + `--reference-audio`): Portrait + reference voice → lip-synced talking avatar with simultaneous voice-cloned speech generation.
  - **I2VA / FL2VA / T2VA**: Image-to-video-audio and first/last-frame conditioning with multi-segment `motion_segments` control.
- **Blackwell SM120 & Ada SM89 Quantized DiT**:
  - **RTX 5090 (`sm_120`, CUDA 12.8+)**: `SVDQuant-r32 SmoothQuant NVFP4` (`11.5 GiB`) executing on native hardware `CUDA_R_4F_E2M1` **W4A4 FP4 Tensor Cores** + rank-32 BF16 low-rank bypass (`sm120_svdquant_r32_h16_nvfp4_tc`).
  - **RTX 4090 (`sm_89`, CUDA 12.1–12.8)**: `ConvRot-256 NVFP4` (`11.67 GiB`, `nvfp4-base`) via vectorized 128-bit GPU unpack → **INT8 Tensor Core W4A8**, plus seamless native fallback for `SVDQuant-r32` checkpoints (`sm89_svdquant_r32_h16_int8_tc`).
  - **3-Tier Weight Residency & `linear_2slot` Async DMA**: GPU hot cache + Tier-2 pinned host RAM (`H3_DIT_PINNED_CACHE_MIB=12288`, zero host RAM wasted when DiT fits in VRAM) + `mmap` cold tier, delivering a **3.65×** speedup (`3.14 → 11.64 fps`) under 24 GB VRAM overflow.
- **4-bit NVFP4 Qwen3-VL-32B Multimodal Encoder**:
  - `qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors` (**15.3 GiB**, down from 25.3 GiB INT8) runs on both SM89 and SM120 via INT8 Tensor Cores (~44% faster condition encoding), with persistent disk session caching (`condition_cache_dir`).
- **Three Native FP8+Sage Video VAE Decoders** (`--vae fast8|sol24|full`):
  - **`fast8` (8L FastH3)**: Fastest streaming decoder (`0.71–1.21 s` per 5 s clip, GPU FidelityFX CAS `0.42`, **28.7 fps** steady at `384`, **23.5 fps** steady at `480`).
  - **`sol24` (24L Sol-H3-VAE, non-causal)**: Full-frame shifted `5×16×16` windowed attention + 8-warp zero-barrier global attention + FP8 E4M3 weights (`1.62 GiB` VRAM), matching official PyTorch `NonCausalViTDecoder` at **64.19 dB PSNR**. **2.0–2.4× faster** than 36L Full VAE and **+22% sharper** than FAST8 (**27.6 fps** steady at `384`, **29.5 fps** steady at `480×640`, **21.7 fps** steady at `480×864`).
  - **`full` (36L MiniMax-H3 VAE)**: Full 36-layer FP8+Sage tiled decoder (`tile=16`, CAS `0.28`) for reference quality.
- **Low-Priority Async Dual-Stream VAE & 17-Frame Causal KV-Cache Streaming (`h3_stream_daemon`)**:
  - Overlaps background VAE decoding on a low-priority CUDA stream with DiT denoising, emitting seamless 17-frame (0.71 s) RGB24 chunks with halo-free FidelityFX CAS and smooth tail blending.

---

## 2. Prerequisites & Model Download

### Prerequisites (Ubuntu / Linux)
- **GPU**: NVIDIA RTX 5090 (`sm_120`, 32 GB) or RTX 4090 (`sm_89`, 24 GB)
- **CUDA Toolkit**: `12.8+` for RTX 5090; `12.1–12.8` for RTX 4090
- **Build tools**: CMake `3.25+`, Ninja, C++20 compiler, `libssl-dev`, `ffmpeg` / `ffprobe`
- **Python**: `3.10+` with `numpy`, `pillow`, `tokenizers` (plus `torch` for GPU NanoVSR 2× upscaling, and `apps/web/server/vidu_live_requirements.txt` for the Web Demo)

### Download Model Bundle (`locraftapp/h3-realtime`)

```bash
# Recommended fast download (skips legacy 25.3 GiB INT8 Qwen3-VL, uses 15.3 GiB 4-bit NVFP4 Qwen3-VL)
huggingface-cli download locraftapp/h3-realtime \
  --local-dir models/h3-realtime \
  --exclude "text_encoders/*int8_convrot*"

# Full bundle (includes legacy INT8 Qwen3-VL)
huggingface-cli download locraftapp/h3-realtime \
  --local-dir models/h3-realtime
```

Expected layout (override default root with `--models` or `LOCAVATAR_H3_MODELS`):

```text
models/h3-realtime/
├── diffusion_models/
│   ├── minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors  # 11.95 GiB (RTX 5090 default; SM89 fallback supported)
│   ├── minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors   # 11.67 GiB (RTX 4090 default, nvfp4-base)
│   └── minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors         # 12.27 GiB (Original MiniMax-H3 + Pi-H3 1.5 2-step DWD)
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors                   # 15.33 GiB (4-bit NVFP4, 4090 & 5090)
├── tokenizer/
│   └── tokenizer.json
├── vae/
│   ├── fast-8L/decoder.safetensors (+ config.json)                        # 1.02 GiB (FAST8 streaming VAE, --vae fast8)
│   ├── fast_h3_vae_noncausal_24l_bf16.safetensors                         # 3.02 GiB (Sol-H3 24L VAE, --vae sol24)
│   ├── minimax_h3_video_vae_fp16.safetensors                              # 4.85 GiB (Condition encoder & Full 36L VAE, --vae full)
│   └── minimax_h3_audio_vae_fp32.safetensors                              # 0.56 GiB (32 kHz stereo audio VAE)
└── upscale_models/
    └── nanovsr_644k_x4.safetensors                                        # 2.75 MiB (2x/4x GPU upscaler)
```

Inspect resolved bundle paths at any time:

```bash
.venv/bin/python engines/nvidia/h3/scripts/h3_bundle.py \
  --models models/h3-realtime --variant nvfp4-auto --vae sol24 --inspect
```

---

## 3. Build (`h3_stream_daemon`, `h3_generate`, `h3_decode`)

Building the H3 engine standalone does **not** require LibTorch:

```bash
cuda_arch=120 # use 89 for RTX 4090
cuda_root=/usr/local/cuda-12.8
build="$PWD/build-sm${cuda_arch}-h3"

cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  -DLOCAVATAR_BUILD_VIDU_S3=OFF -DLOCAVATAR_BUILD_H3=ON -DLOCAVATAR_BUILD_TESTS=OFF
cmake --build "$build" --target h3_stream_daemon h3_generate h3_decode -j "$(nproc)"
```

All binaries are written to `"$build/bin/"`.

---

## 4. CLI Usage (`h3_run.py`)

### 1) Real-Time Streaming Audio-Driven Avatar (RefA2V, 4-Step Renoise)

```bash
# Default FAST8 VAE (highest FPS) or pass --vae sol24 for 24L Sol-H3-VAE (36L-class sharpness)
.venv/bin/python engines/nvidia/h3/scripts/h3_run.py \
  --models models/h3-realtime \
  --mode streaming \
  --variant nvfp4-auto \
  --vae sol24 --force-vae \
  --schedule euler --sampler renoise --steps 4 --video-shift 5.0 \
  --image assets/demo/avatar_example_image.png \
  --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> Fixed tripod close-up portrait speaking naturally to the camera, natural blinks, subtle head motion, no subtitles." \
  --width 480 --height 640 --frames 124 \
  --out runs/h3-refa2v-stream
```

### 2) Reference Portrait + Reference Voice (RefA2VA — Joint Speech & Video)

```bash
.venv/bin/python engines/nvidia/h3/scripts/h3_run.py \
  --models models/h3-realtime \
  --mode streaming \
  --variant nvfp4-auto \
  --vae sol24 --force-vae \
  --schedule euler --sampler renoise --steps 4 --video-shift 5.0 \
  --image assets/demo/avatar_example_image.png \
  --reference-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> A young woman smiling and speaking warmly: <d>Hello! Welcome to LocAvatar running SenseNova-Realita locally.</d>" \
  --width 480 --height 864 --frames 124 \
  --out runs/h3-refa2va-stream
```

---

## 5. Interactive Web Voice Demo (with Shared ASR / TTS / VAD)

The H3 Web Demo reuses the local speech stack (`tts/`, `asr/`, `vad/`) from `models/avatar-mini-int4` (or any directory containing those 3 folders):

```bash
export H3_INT8_WEIGHT_CACHE=0
export LD_LIBRARY_PATH="$(.venv/bin/python -c 'import glob, site; print(":".join(sorted(glob.glob(site.getsitepackages()[0] + "/nvidia/*/lib"))))'):/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu"

.venv/bin/python apps/web/server/vidu_live.py \
  --engine build-sm120-h3/bin/h3_stream_daemon \
  --s3-engine build-sm120/bin/vidu_generate \
  --h3-engine build-sm120-h3/bin/h3_stream_daemon \
  --engine-type h3 \
  --models models/avatar-mini-int4 \
  --h3-models models/h3-realtime \
  --h3-variant nvfp4-auto \
  --image assets/demo/avatar_example_image.png \
  --work runs/web-live \
  --weight-cache runs/weight-cache \
  --size 480 \
  --host 0.0.0.0 \
  --port 8894
```

> Or use the convenience wrapper: `apps/web/run-h3-demo.sh --host 0.0.0.0 --port 8894`.

---

## 6. RTX 5090 & RTX 4090 Benchmarks & Quantization Scripts

- **Full 18-case × 12-size Official Benchmark Suite & RTX 4090 Guide**: See [docs/RTX4090_SYNC_AND_BENCHMARK.md](RTX4090_SYNC_AND_BENCHMARK.md) and [`benchmarks/official/`](../benchmarks/official/).
- **Offline Quantization Tools** (under `engines/nvidia/h3/scripts/`):
  - `quantize_realita_nvfp4.py`: INT8 ConvRot → NVFP4 ConvRot-256 DiT (supports `--merge-adapter` for Pi-H3 DWD folding).
  - `quantize_realita_svdquant_nvfp4.py`: SmoothQuant + Hadamard-16 + rank-32 SVDQuant NVFP4 DiT.
  - `quantize_qwen_nvfp4.py`: Qwen3-VL-32B INT8 → 4-bit NVFP4 ConvRot-256 (25.3 GiB → 15.3 GiB).
