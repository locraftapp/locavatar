<div align="center">

# LocAvatar

**Real-Time Local Interactive AI Avatars Powered by Vidu S3 & SenseNova-Realita (H3)**

[![Product](https://img.shields.io/badge/Website-locraft.app%2Flocavatar-087db7.svg)](https://locraft.app/locavatar/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20(CUDA)-blue.svg)](docs/LINUX_NVIDIA.md)
[![Windows](https://img.shields.io/badge/Windows-Coming%20Soon-lightgrey.svg)](docs/ARCHITECTURE.md)
[![macOS](https://img.shields.io/badge/macOS-Coming%20Soon-lightgrey.svg)](docs/ARCHITECTURE.md)
[![Models](https://img.shields.io/badge/HuggingFace-vidu--s3--avatar--mini--int4-yellow.svg)](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)
[![License](https://img.shields.io/badge/License-Vidu%20S3%20Community-green.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

</div>

---

## Why LocAvatar?

Running interactive, lip-synced video avatars typically depends on cloud GPU clusters, incurring high streaming costs, unpredictable network latency, and privacy concerns. **LocAvatar** brings the entire real-time voice-to-video avatar stack onto a single local GPU:

- **100% Local & Privacy-Preserving**: Speech detection (Silero VAD), speech recognition (SenseVoice-Small-INT8), speech synthesis (MOSS-TTS-Nano-100M), video generation (Vidu S3 Avatar Mini INT4), and 2×/4× super-resolution (NanoVSR) all run locally.
- **Above Real-Time Generation**: Native C++20/CUDA inference reaches **40.66 fps** (1.69× real time) at **768×1280** (`384×640` base + 2× NanoVSR) on RTX 5090, and **24.39 fps** at **576×960** (`288×480` base + 2× NanoVSR) on RTX 4090.
- **Custom Portraits & Any Aspect Ratio**: Upload any portrait image, pick a short-side resolution (`288×2` up to `768`), and automatically fit to the engine's 32-pixel grid via center crop or mirrored blurred padding.
- **Flexible Dialogue**: Works out of the box with zero-config built-in replies, or connect multiple OpenAI-compatible Chat Completions LLMs directly from the Web UI.

---

## Live Demo

<p align="center">
  <a href="https://files.locraft.app/locavatar/demo-en.mp4">
    <img src="docs/images/demo-en.png" alt="Play the English LocAvatar demo" width="880" />
  </a>
</p>

[▶ Play the English demo (26 s)](https://files.locraft.app/locavatar/demo-en.mp4)

---

## Performance

All video throughput numbers are measured with `vidu_generate --benchmark` (5 s driving audio, 120 frames at 24 fps, seed 42). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full methodology and reproducibility commands.

### RTX 5090 (`sm_120`, 384×640 → 768×1280 w/ 2× NanoVSR)

| Configuration | Warm Time (5 s clip) | Throughput | Speedup |
| --- | ---: | ---: | ---: |
| Baseline (BF16 projection cache) | 6.99 s | 17.17 fps | 1.00× |
| **MXFP8 caches + SageAttention + fused kernels** | **2.95 s** | **40.66 fps** | **2.37×** |
| + `VIDU_FAST_CUDNN=1` (non-deterministic) | 2.85 s | 42.19 fps | 2.46× |

### RTX 5090 Throughput by Resolution

| Base Size | Base FPS (Real-time) | With 2× NanoVSR | Output Size | 2× Real-time |
| --- | ---: | ---: | --- | ---: |
| `384×640` | — | **40.66 fps** | `768×1280` | **1.69×** |
| `480×800` | 33.09 fps (1.38×) | **26.99 fps** | `960×1600` | **1.12×** |
| `512×864` | 27.47 fps (1.14×) | 22.90 fps | `1024×1728` | 0.95× |
| `640×1056` | 17.66 fps (0.74×) | 14.67 fps | `1280×2112` | 0.61× |
| `768×1280` | 11.45 fps (0.48×) | 9.68 fps | `1536×2560` | 0.40× |

```mermaid
xychart-beta
    title "RTX 5090 Throughput by Base Size (FPS, 24 FPS = Real-Time)"
    x-axis ["384x640 (2x)", "480x800 (2x)", "512x864 (2x)", "640x1056 (2x)", "768x1280 (2x)"]
    y-axis "FPS" 0 --> 45
    bar [40.66, 26.99, 22.90, 14.67, 9.68]
```

### RTX 4090 (`sm_89`, 288×480 → 576×960 w/ 2× NanoVSR)

| Configuration | Warm Time (5 s clip) | Throughput |
| --- | ---: | ---: |
| Before optimization | 5.69 s | 21.10 fps |
| BF16 projection cache + fused kernels + channels-last VAE | **4.92 s** | **24.39 fps** |
| + `--sage-attention all` | **4.85 s** | **24.72 fps** |

### Weight Footprint, NVFP4 (Blackwell) & Persistent Weight Cache

| Format / Mode | Backbone | Refiner | Combined | Cold Load → Warm Cache Load | Notes |
| --- | ---: | ---: | ---: | :---: | :--- |
| Original (`int4` + `int8`) | 16.00 GiB | 15.60 GiB | 31.60 GiB | ~31 s + ~29 s (no cache) | Includes 15.2 GiB of AdaLN `modulate_proj` weights folded at load time |
| **Packed + `--weight-cache`** (RTX 4090) | **6.90 GiB** | **9.60 GiB** | **16.50 GiB** | **`2.25 s` + `2.48 s`** (**12–20× faster**) | Bit-exact output (`PSNR = inf` vs uncached); folds AdaLN & pre-packs weights |
| **Blackwell NVFP4** (`sm_120`, cuBLAS 12.8+) | **7.46 GiB** | **5.17 GiB** | **12.63 GiB** | Auto-loads pre-exported `*_nvfp4.safetensors` | 60% smaller; both models + VAE + MOSS-TTS fit simultaneously in 32 GB RTX 5090 (100% byte-exact E2M1/`SWIZZLE_32_4_4` verified; RTX 5090 GEMM FPS benchmark pending) |

### RTX 2080 Ti (`sm_75`, `multigpu` branch)

| Setup | Base → Output | Clip | Warm / Stage Time | Throughput |
| --- | --- | --- | --- | ---: |
| **4× RTX 2080 Ti (`--pipeline`)** | `288×480` → `576×960` (2×) | 5 s (120 f) | `pipeline_4gpu` **6.52 s** / total **7.42 s** | **16.17 fps** |
| **4× RTX 2080 Ti (`--no-pipeline`)** | `288×480` → `576×960` (2×) | 5 s (120 f) | total 25.56 s | 4.69 fps |
| **1× RTX 2080 Ti (offline max)** | `384×640` → `768×1280` (2×) | 1 s (24 f) | Backbone 2.73 s / Refiner 323.74 s | offline |

### Speech Pipeline (RTX 5090)

- **ASR (`SenseVoice-Small-INT8`, ONNX CPU 4 threads)**: **71.4 ms** for 4.8 s audio (~67× real time, bilingual `zh`/`en`).
- **TTS (`MOSS-TTS-Nano-100M`, ONNX CUDA EP)**: **~4.5× real time** (2.24 s audio in 0.50 s; 6.96 s audio in 1.58 s; native 48 kHz stereo output).

---

## Platform Support

| Platform | Backend | Status |
| --- | --- | --- |
| **Linux** | NVIDIA CUDA (`sm_75` / `sm_89` / `sm_120`) | **Supported** (CLI, Web Demo, & Multi-GPU) |
| **Windows** | NVIDIA CUDA / AMD | *Coming Soon* |
| **macOS** | Apple Silicon (MLX) | *Coming Soon* |

### TODO

- [x] Multi-GPU support (`--pipeline` 2-GPU & 4-GPU concurrent modes + `2/3/4/8`-GPU layer sharding; 4× RTX 2080 Ti verified, 2-GPU & 3090/4090/5090 code-ready pending verification)
- [x] Blackwell NVFP4 (`E2M1` + `1×16` UE4M3 `SWIZZLE_32_4_4`) backend & pre-exported weights (`12.63 GiB` total) + persistent weight cache (`--weight-cache`)
- [x] **SenseNova-Realita-V1.0 (H3)** native CUDA engine (`engines/nvidia/h3`): RefA2VA / RefA2V, NVFP4 ConvRot-256 + offline Pi-H3 1.5 DWD folding, 17-frame causal KV-cache streaming (`h3_stream_daemon`), FAST8 VAE, and Web Live Demo integration (`apps/web/run-h3-demo.sh`). See [docs/H3_REALITA.md](docs/H3_REALITA.md).
- [ ] Windows desktop app
- [ ] macOS desktop app

---

## Getting Started

### 1. Download Models

Download the unified model bundle from Hugging Face ([`locraftapp/vidu-s3-avatar-mini-int4`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)), which includes Vidu S3 Avatar Mini (`diffusion_models`, `vae`, `text_encoders`, `audio_encoders`, `upscale_models`), pre-exported Blackwell NVFP4 weights (`diffusion_models/*_nvfp4.safetensors`, `12.63 GiB`), and `tts/`, `asr/`, `vad/`:

```bash
hf download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4

# Optional: skip the 12.63 GiB Blackwell NVFP4 weights on non-Blackwell GPUs (RTX 4090 / 3090 / 2080 Ti)
hf download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4 \
  --exclude "diffusion_models/*_nvfp4.*"
```

---

### 2. Pure CLI Runtime (Build & Run)

#### Prerequisites (Ubuntu / Linux)
- CUDA Toolkit (`12.1+` for RTX 4090, `12.8+` for RTX 5090)
- CMake `3.25+`, C++20 compiler, Rust & Cargo, `build-essential`, `libssl-dev`, `ffmpeg` / `ffprobe`
- Python `3.10+` with CUDA-enabled PyTorch `2.8.0` (provides LibTorch & cuDNN headers/libs)

#### Build

```bash
cuda_arch=120 # use 89 for RTX 4090
cuda_root=/usr/local/cuda-12.8
build="$PWD/build-sm$cuda_arch"
models="$PWD/models/avatar-mini-int4"

python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128

torch_root=$(.venv/bin/python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cudnn_root="$torch_root/../nvidia/cudnn"

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build "$build" -j 4
```

#### Run CLI Generation

```bash
nv="$torch_root/../nvidia"
export LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Inspect model bundle
"$build/bin/vidu_validate" "$models" inspect

# Generate 5s 768x1280 (384x640 + 2x NanoVSR) video on RTX 5090 (MXFP8)
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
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

> - **RTX 4090 (`sm_89`)**: replace `--cache-backbone-mxfp8 --cache-refiner-mxfp8` with `--cache-backbone-bf16` and use `--avatar-size 288 480`.
> - **Fast warm reloads (`--weight-cache`)**: pass `--weight-cache /path/to/fast-ssd` (or set `LOCAVATAR_WEIGHT_CACHE`) to persist folded AdaLN & packed weights on local SSD/NVMe, cutting Backbone + Refiner load time from ~60 s down to ~4.7 s (`PSNR = inf` bit-exact parity).
> - **Manual NVFP4 export & verification**: run `"$build/bin/vidu_validate" "$models" export-nvfp4 "$out_dir"` to export NVFP4 safetensors from `avatar-mini-int4`, or `"$build/bin/vidu_validate" --nvfp4-selftest` / `--probe` to check GPU capability.

#### Multi-GPU & Single RTX 2080 Ti (`sm_75`, `multigpu` branch)

- **2-GPU concurrent pipeline (`--pipeline` on 2 GPUs, or `LOCAVATAR_PIPELINE_GPUS=2`)**: keeps Backbone resident on GPU `0` and Refiner + VAE + NanoVSR on GPU `1` with overlapped streaming (ideal for 2× RTX 3090 / 4090 / 5090; eliminates per-turn Unified Memory swapping).
- **4× RTX 2080 Ti (`--pipeline`, 4-GPU concurrent)**: auto-enabled on `>= 4` GPUs with `< 20 GiB` VRAM (GPUs `0,1` Backbone, `2,3` Refiner + VAE/NanoVSR); on 4× 3090/4090/5090 (`>= 24 GB`), pass `--pipeline` explicitly:
  ```bash
  "$build/bin/vidu_generate" --model-root "$models" --avatar-size 288 480 \
    --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
    --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration \
    --fast-math --pipeline --seed 42 --benchmark \
    --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 --output output.mp4
  ```
- **2, 3, 4, or 8 GPUs (layer-sharded sequential)**: pass `--no-pipeline` and set `LOCAVATAR_BACKBONE_DEVICES` / `LOCAVATAR_REFINER_DEVICES` (e.g. `0,1` or `0..7`; required on `>= 24 GB` cards which otherwise default to GPU `0`). On 8-GPU hosts, `--pipeline` uses GPUs `0..3` only (launch a second process with `CUDA_VISIBLE_DEVICES=4,5,6,7` for data parallelism).
- **Single RTX 2080 Ti (11 GB, offline)**: supports up to **`384×640` + 2× NanoVSR (`768×1280`)** via automatic Unified Memory (`CudaWeightSet`) for the 16.7 GB INT8 Refiner:
  ```bash
  CUDA_VISIBLE_DEVICES=0 "$build/bin/vidu_generate" --model-root "$models" --avatar-size 384 640 \
    --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
    --prompt-file assets/demo/avatar_example_prompt.json --duration 1 --exact-duration \
    --fast-math --no-pipeline --seed 42 \
    --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 --output output-1gpu.mp4
  ```

See [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md#multi-gpu-configuration-multigpu-branch) for the full multi-GPU matrix.

---

### 3. Web Demo (Setup & Run)

#### Install Web & Voice Dependencies

```bash
# Install Python bridge dependencies (ensure onnxruntime-gpu is used, not CPU onnxruntime)
.venv/bin/python -m pip install -r apps/web/server/vidu_live_requirements.txt

# Build React frontend (Node.js 22+)
(cd apps/web && npm ci && npm run build)
```

#### Launch

Use [apps/web/run-demo.sh](apps/web/run-demo.sh) (it automatically adds all `nvidia/*/lib` directories from the venv to `LD_LIBRARY_PATH` so `onnxruntime-gpu` finds `libcufft.so.11` and runs TTS on CUDA):

```bash
ENGINE="$build/bin/vidu_generate" MODELS="$models" VENV="$PWD/.venv" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894
# Optional: pass --weight-cache /path/to/fast-ssd for ~5 s warm model reload, or --size 288x2|384x2|480x2
```

- **Auto GPU profile**: `vidu_live.py` automatically probes the local GPU via `vidu_validate --probe` to select MXFP8 + `480x2` on `>= 28 GiB` Blackwell, BF16 backbone cache + `288x2` on `>= 20 GiB` Ada/Ampere (RTX 4090/3090), or `--fast-math` + `288x2` on Turing/low-VRAM cards.

- **Local access**: Open `http://localhost:8894`
- **Remote HTTPS proxy**: Pass `--allowed-origin https://your-proxy.example.com:port` to switch the media bridge from WebRTC to WebSocket so microphone permissions and media work over HTTPS proxies.

#### Voice Cloning (Web UI & CLI)

In the Web UI, click **Clone Voice** next to the **Voice** selector to upload or record a 1–15 s clean speech clip (clips longer than 15 s are automatically trimmed), test it with custom text, name it, and activate it immediately without restarting the video worker.

You can also clone and load voices from the command line using `apps/web/server/vidu_live_tts.py`:

```bash
# 1. Clone a reference clip (auto-trimmed to 15 s), save voice JSON, and synthesize a test WAV
.venv/bin/python apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --clone reference.wav --name "My Voice" \
  --save-voice runs/web/voices/my-voice.json \
  --text "Hello, this is my cloned voice." \
  --output cloned_test.wav

# 2. Load a saved cloned voice JSON from the CLI to synthesize more speech
.venv/bin/python apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --voice-file runs/web/voices/my-voice.json \
  --text "Testing the saved cloned voice." \
  --output cloned_again.wav
```

Any `*.json` voice file saved in `$WORK/voices/` (default `runs/web/voices/`) is automatically loaded into the Web UI voice selector on startup.

---

## Optimization Details

1. **MXFP8 Projection Caches & SageAttention (Blackwell / RTX 5090)**: Caches quantized MXFP8 weights for both the Vidu backbone and Refiner (`--cache-backbone-mxfp8`, `--cache-refiner-mxfp8`) together with `--sage-attention all` and fused CUDA kernels, lifting `384×640` + `2× NanoVSR` from `17.17 fps` to `40.66 fps` (2.37×).
2. **Channels-Last LightVAE & Fused H3 Convolutions**: Eliminates layout transposes inside the LightVAE decoder and fuses causal H3 convolution stages.
3. **NanoVSR Integer 2× Weight Folding**: Folds the 2× downsampling directly into the final pixel-shuffle convolution weights of the ×4 NanoVSR network, processing in strip tiles to minimize peak VRAM.
4. **BF16 Cache Fallback (Ada / RTX 4090)**: Uses `--cache-backbone-bf16` + `--sage-attention all` to clear 24 fps real-time generation (`24.72 fps`) at `288×480` → `576×960` within 24 GB VRAM.
5. **Blackwell NVFP4 (`E2M1` + `1×16` UE4M3 `SWIZZLE_32_4_4`)**: Packs Backbone (`7.46 GiB`) and Refiner (`5.17 GiB`) into `12.63 GiB` total (-60% vs INT4+INT8) with pre-folded AdaLN tables and native Blackwell cuBLASLt 12.8+ `CUDA_R_4F_E2M1` GEMM (`--cache-backbone-nvfp4`, `--cache-refiner-nvfp4`), automatically loading pre-exported `diffusion_models/*_nvfp4.safetensors` when present.
6. **Persistent Weight Cache & Fast NanoVSR First Pass**: `--weight-cache` caches folded AdaLN & packed weights to local SSD (cutting Backbone + Refiner load from ~60 s to ~4.7 s with bit-exact parity), while heuristic-first cuDNN selection + `N=1` feature extraction reduces NanoVSR's first-pass compile time from `24.1 s` to `5.5 s` with zero warm-speed regression.

---

## Real-Time Pipeline & Engineering Highlights

```mermaid
flowchart LR
    Browser[Browser Mic & UI] -->|WebRTC / WebSocket| Bridge[Python Media Bridge]
    Bridge --> VAD[Silero VAD 0.4s Endpoint]
    VAD --> ASR[SenseVoice-Small-INT8]
    ASR --> LLM[Built-in or Speculative LLM]
    LLM --> TTS[MOSS-TTS-Nano CUDA]
    TTS -->|48kHz Stereo WAV| Worker[vidu_generate --live-worker]
    Worker -->|0.5s RGB+PCM Windows| Bridge
    Bridge -->|5-Frame Crossfade| Browser
```

Key real-time engineering problems solved in `locavatar`:

- **Instant Barge-In & Cooperative Cancellation**: Speaking while the avatar is replying sends `{"cancel": id}` over stdin to `vidu_generate`, stopping the in-flight render at the next 0.5 s window boundary without desynchronizing stdin/stdout or deleting temporary driving WAV files prematurely.
- **Fast Voice Switching Without Restarting the Engine**: Switching TTS voices keeps the `vidu_generate` worker and idle motion loop resident in VRAM, re-rendering only the introductions (~17 s) instead of restarting CUDA/TRT warmup (~110 s+).
- **Non-Blocking Warmup**: After applying a new portrait or resolution, the server reaches `ready` right after generating the idle loop and introductions, while common quick replies and acknowledgements warm up in the background whenever no conversation is active.
- **ORT CUDA EP Library Discovery**: `run-demo.sh` exports every `nvidia/*/lib` directory in the venv to `LD_LIBRARY_PATH`, preventing `onnxruntime-gpu` from silently falling back to CPU when `libcufft.so.11` is not on the system linker path.

---

## References & Credits

- **Vidu S3**: [shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3)
- **MOSS-TTS-Nano-100M**: [OpenMOSS-Team/MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M)
- **SenseVoice-Small**: [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- **Silero VAD**: [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (MIT)
- **Wan2.2 VAE / LightVAE**: [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (Apache-2.0)
- **T5Gemma**: [google/t5gemma-9b-9b-prefixlm-it](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)
- **wav2vec2-base-960h**: [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) (Apache-2.0)

---

## License

This product is based on Vidu S3.

LocAvatar is distributed under the [Vidu S3 Community Model License Agreement](LICENSE), which includes the Acceptable Use Policy. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [NOTICE](NOTICE) for the terms and attributions that apply to the bundled code and the model components.

---

## Community

<p>
  <img src="assets/demo/locavatar%E4%BA%A4%E6%B5%81%E7%BE%A4.png" width="200" alt="Scan to join the LocAvatar WeChat community group" />
</p>
