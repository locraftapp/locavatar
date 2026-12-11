# SenseNova-Realita-V1.0 (H3) Native Engine

LocAvatar supports **SenseNova-Realita-V1.0** (MiniMax H3 architecture) alongside **Vidu S3** via the native C++20/CUDA engine under [`engines/nvidia/h3`](../engines/nvidia/h3).

## Key Capabilities

- **Unified Multimodal Avatar Modes**:
  - **RefA2VA** (`--image` + `--reference-audio`): Portrait + reference voice audio → lip-synced talking avatar with cloned voice & natural audio generation.
  - **RefA2V** (`--image` + `--driving-audio`): Portrait + driving speech audio → audio-driven talking avatar (used for real-time interactive voice avatars).
  - **I2VA / FL2VA / T2VA**: Image-to-video-audio and first/last-frame conditioning.
- **Native NVFP4 ConvRot-256 + Offline LoRA Folding**:
  - Compresses the 19.53 GiB INT8 DiT down to **12.27 GiB** (`nvfp4-dwd`, with Pi-H3 1.5 2-step DWD LoRA + DWD pixel head embedded) or **11.67 GiB** (`nvfp4-base`).
  - Runs on **RTX 4090 (`sm_89`)** via vectorized 128-bit NVFP4→FP8 E4M3 unpack + zero-host-sync ConvRot-256 FP8 activation quantization + cuBLASLt **660 TFLOPS FP8 Tensor Core GEMM** (`sm89_nvfp4_unpack_fp8_tc`), exceeding **24 fps real-time** at `288×480` (**27.0–27.2 fps steady**, every 17-frame chunk >24 fps, **0.92 s warm TTFF**).
  - Automatically upgrades to **RTX 5090 (`sm_120`, CUDA 12.8+)** hardware `CUDA_R_4F_E2M1` Tensor Cores (`sm120_hw_nvfp4_tc`) when compiled with `-DCMAKE_CUDA_ARCHITECTURES=120`.
- **17-Frame Causal FP8 KV-Cache Streaming (`h3_stream_daemon`)**:
  - Persistent VRAM DiT weight cache + DWD pixel head cache + session portrait/Qwen3-VL condition cache.
  - Emits 17-frame (0.71 s) RGB24 chunks directly over stdout (`stream_chunks: true`) for low-latency live playback.
- **LocAvatar Live WebRTC/WebSocket Bridge Integration**:
  - `engines/nvidia/h3/scripts/h3_live_worker.py` speaks LocAvatar's `--live-worker` protocol (`ready` / `frames` RGB24 + 48 kHz stereo PCM / `done` / `cancelled`), enabling `apps/web/server/vidu_live.py --engine-type h3` and `apps/web/run-h3-demo.sh`.

## Model Bundle Layout (`SenseNova-Realita-V1.0-Comfyui`)

By default, all H3 scripts read from `/mnt/WujieAITeam/private/zgp/locraft/locavatar/SenseNova-Realita-V1.0-Comfyui` (override with `--models` or `LOCAVATAR_H3_MODELS`):

```text
SenseNova-Realita-V1.0-Comfyui/
├── diffusion_models/
│   ├── minimax_h3_sensenova_realita_v1_pi15_dwd_nvfp4_convrot.safetensors  # default (nvfp4-dwd, 12.27 GiB)
│   ├── minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors    # base NVFP4 (nvfp4-base, 11.67 GiB)
│   └── minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors     # INT8 ConvRot (int8, 19.53 GiB)
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors                     # Qwen3-VL-32B INT8 (25.28 GiB)
├── tokenizer/
│   └── tokenizer.json
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors                               # condition encoder & full video VAE
│   ├── minimax_h3_audio_vae_fp32.safetensors                               # 32 kHz stereo audio VAE
│   └── fast-8L/
│       ├── config.json
│       └── decoder.safetensors                                             # FAST8 video decoder (1.02 GiB)
├── loras/
│   ├── pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors                # Pi-H3 1.5 2-step DWD adapter
│   ├── pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors                # Pi-H3 1.5 4-step DWD adapter
│   ├── pi_h3_1_5_2step_adapter/
│   │   ├── config.json
│   │   └── diffusion_pytorch_model.safetensors                             # Pi-H3 1.5 2-step non-DWD LoRA
│   └── pika_h3_flex_turbo_2step_draft_ref2va.safetensors                   # Pika 2-step Ref2VA LoRA
└── upscale_models/
    ├── minimax_h3_latent_upscaler_3d_v1_fp16.safetensors                   # H3 3D latent upscaler
    └── nanovsr_644k_x4.safetensors                                         # NanoVSR 2x/4x pixel SR
```

Inspect the bundle at any time:

```bash
python3 engines/nvidia/h3/scripts/h3_bundle.py --inspect
```

## Build

The root CMake project builds both **Vidu S3** and **H3** by default (`-DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=ON`):

```bash
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" \
  -DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=ON -DLOCAVATAR_BUILD_TESTS=ON
cmake --build "$build" -j "$(nproc)"
ctest --test-dir "$build" --output-on-failure
```

To build **only** the H3 engine (no LibTorch required):

```bash
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLOCAVATAR_BUILD_VIDU_S3=OFF -DLOCAVATAR_BUILD_H3=ON
cmake --build "$build" -j "$(nproc)"
```

All binaries are placed in `"$build/bin/"`: `h3_stream_daemon`, `h3_generate`, `h3_decode`, `h3_media`, `h3_upscale` (alongside `vidu_generate` and `vidu_validate`).

## CLI Usage (`h3_run.py`)

### 1. Audio-Driven Streaming Avatar (RefA2V, 17-frame Causal NVFP4+DWD)

```bash
python3 engines/nvidia/h3/scripts/h3_run.py \
  --mode streaming \
  --variant nvfp4-dwd \
  --image assets/demo/avatar_example_image.png \
  --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> A realistic portrait of a woman speaking naturally to the camera in a softly lit room." \
  --width 288 --height 480 --frames 68 --steps 2 \
  --out runs/h3-refa2v-stream
```

### 2. Image + Reference Voice Avatar (RefA2VA)

```bash
python3 engines/nvidia/h3/scripts/h3_run.py \
  --mode streaming \
  --variant nvfp4-dwd \
  --image assets/demo/avatar_example_image.png \
  --reference-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> A young woman smiling and speaking warmly: <d>Hello! Welcome to LocAvatar running SenseNova-Realita locally.</d>" \
  --width 512 --height 288 --frames 68 --steps 2 \
  --out runs/h3-refa2va-stream
```

### 3. Zero-Drift 4-Step Renoise Causal Streaming (Base NVFP4 + FAST8 VAE)

```bash
python3 engines/nvidia/h3/scripts/h3_run.py \
  --mode streaming \
  --variant nvfp4-base \
  --vae fast8 --force-vae \
  --schedule flow --sampler renoise --steps 4 --video-shift 5.0 \
  --image assets/demo/avatar_example_image.png \
  --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> A realistic portrait speaking naturally to the camera." \
  --width 512 --height 288 --frames 73 \
  --out runs/h3-renoise-stream
```

### 4. Offline Full-Window Generation (`h3_generate`)

```bash
python3 engines/nvidia/h3/scripts/h3_run.py \
  --mode offline \
  --variant int8 --lora pi-2step-dwd \
  --image assets/demo/avatar_example_image.png \
  --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> A realistic portrait speaking naturally to the camera." \
  --width 288 --height 480 --frames 73 --steps 2 \
  --out runs/h3-offline
```

## Live Web Demo with SenseNova-Realita-V1.0 (H3)

```bash
ENGINE="$build/bin/h3_stream_daemon" \
H3_MODELS="/mnt/WujieAITeam/private/zgp/locraft/locavatar/SenseNova-Realita-V1.0-Comfyui" \
MODELS="$s3_models_with_asr_tts_vad" \
VENV="$venv" \
  apps/web/run-h3-demo.sh --host 0.0.0.0 --port 8894
```

## Verified RTX 4090 (`sm_89`) Performance

Measured directly from `/mnt/WujieAITeam/private/zgp/locraft/locavatar/SenseNova-Realita-V1.0-Comfyui` (`nvfp4-dwd`, 2-step Pi-Flow + embedded DWD head + full clean KV-cache commit, `288×480` portrait):

| Backend / Mode | Frames | DiT Resident VRAM | Text Encode | Prefill | TTFF (Chunk 0) | Middle Chunk (17 f) | Steady Chunk FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before (`sm89_nvfp4_unpack_bf16_tc`, warm) | 48 f (3×17 f) | 11.68 GiB | 0.00 s | 0.44 s | 1.40 s | 0.96–0.98 s (17.3–17.7 fps) | 20.13 fps |
| **`sm89_nvfp4_unpack_fp8_tc` + `flash-bf16` (warm)** | 68 f (4×17 f) | 11.68 GiB | **0.00 s** | **0.26 s** | **0.93 s** | **0.67–0.71 s (24.0–25.4 fps)** | **27.00 fps (1.13× RT)** |
| **`sm89_nvfp4_unpack_fp8_tc` + `sage-int8` (warm)** | 68 f (4×17 f) | 11.68 GiB | **0.00 s** | **0.26 s** | **0.92 s** | **0.66–0.70 s (24.2–25.7 fps)** | **27.19 fps (1.13× RT)** |

