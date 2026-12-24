# macOS Apple Silicon (Pure Swift MLX · Zero Python · Zero Homebrew) Guide

LocAvatar runs natively on Apple Silicon via **pure Swift + `mlx-swift` Metal** (**zero Python, zero PyTorch, zero CUDA, and zero Homebrew at runtime**), supporting all **4 core models** — **Vidu-S3 Avatar Mini**, **H3 SenseNova-Realita-V1.0** (with **FAST8** 8-layer ViT Video VAE), **WearAct-480p** (Live Virtual Try-On), and **Loxi-Edit** (Live Character Swap) — plus **NanoVSR** 2×/4× super-resolution and static arm64 `ffmpeg`/`ffprobe` bundled into **`LocAvatar.app`** (`221 MiB`) / **`LocAvatar_1.0.0_aarch64.dmg`** (`87 MiB`).

## Supported Native Swift MLX Engines (`engines/swift-mlx`)

All engines compile into a single arm64 Mach-O binary (`locavatar-mlx` + `mlx.metallib`) dispatching via subcommand or symlink (`build-swift-mlx/bin/*`):

| Engine | Subcommand / Symlink | Architecture | Key Swift MLX Optimizations |
| --- | --- | --- | --- |
| **Vidu-S3 Avatar Mini** | `locavatar-mlx vidu_generate` | T5Gemma 9B Q4 + DAC/Wav2Vec2 + Wan2.2 Enc + 24L Backbone + 24L Refiner + LightVAE + NanoVSR | Load-time / offline AdaLN folding (drops 11.6 GB `modulate_proj`), MLX affine Q4/Q8 (`g64`), GPU BF16 sink/window KV cache, native `--live-worker` |
| **H3 SenseNova-Realita-V1.0** | `locavatar-mlx h3_generate`, `h3_live_worker` | Qwen3-VL 32B Q4 + H3 FP16 Cond Enc + 50L Single-Stream DiT + FAST8 8L ViT VAE + 32 kHz Audio VAE + NanoVSR | Zero-copy `loadAllFast`, on-demand `token_refiner` offload (-1.6 GB), INT8/INT4 quantized GPU KV cache, `.safetensors` disk condition cache, `tile_size=16` FAST8 VAE |
| **WearAct-480p** (Live Try-On) | `locavatar-mlx wearact_native`, `wearact_convert_mlx` | Wan2.2 5B 30L Causal DiT + Streaming Wan2.2 VAE Encoder + LightVAE 64-ch Decoder | FP8 E4M3 → MLX affine INT4 (`g64`, `3.50 GiB`), sliding KV cache with sink pinning, streaming chunked VAE |
| **Loxi-Edit** (Live Character Swap) | `locavatar-mlx loxi_native`, `loxi_convert_mlx` | Dual-Expert 1.3B (High/Low) 30L Causal DiT + Wan2.1 VAE / LightVAE 24-ch + CoreGraphics Bicubic + MLX FidelityFX CAS | FP8 E4M3 → MLX affine INT8 (`g64`, `1.36 GiB` × 2), large-M Q8 matmul chunking, Visual-ID 3D RoPE, lossless compressed Cross-Attention |
| **NanoVSR 644K** | `locavatar-mlx nanovsr_upscale` | RepVGG-fused 12-block bidirectional recurrent VSR | Fused 3×3/1×1/BN RepVGG weights, folded 2× RGB PixelShuffle |

## Prerequisites & Build

1. Apple Silicon Mac (macOS 14+, 24 GB+ unified memory recommended; 16 GB works with S3 Q4 at `288×480` and WearAct-480p INT4).
2. **Prebuilt DMG (`v1.0.0`)**: Download [`LocAvatar_1.0.0_aarch64.dmg`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) (`87 MiB`) — requires **zero Python and zero Homebrew** (bundles `locavatar-mlx`, `mlx.metallib`, and static arm64 `ffmpeg`/`ffprobe`). If Gatekeeper warns on first launch, run `xattr -cr /Applications/LocAvatar.app`.
3. **Build from source**: Requires Swift 6+ (`swift build`), Rust/Cargo, and Node.js 20+ (no Python and no Homebrew `ffmpeg` required — the build script fetches static arm64 `ffmpeg`/`ffprobe` and checks `otool -L` for zero `/opt/homebrew` linkage):

```bash
# Builds engines/swift-mlx (locavatar-mlx + mlx.metallib), stages static arm64 ffmpeg/ffprobe,
# verifies zero Homebrew dylib linkage, and packages LocAvatar.app + LocAvatar_1.0.0_aarch64.dmg:
./scripts/build-macos-mlx-desktop.sh
open apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app
```

CLI symlinks in `build-swift-mlx/bin/` (all pointing to `locavatar-mlx`):
- `vidu_generate` — Vidu-S3 CLI and `--live-worker`
- `h3_generate` — H3 SenseNova-Realita-V1.0 RefA2V / RefA2VA CLI
- `h3_live_worker` — H3 SenseNova-Realita-V1.0 `--live-worker` adapter
- `wearact_native` / `wearact_convert_mlx` — WearAct-480p Live Try-On CLI & FP8→INT4 quantizer
- `loxi_native` / `loxi_convert_mlx` — Loxi-Edit Live Character Swap CLI & FP8→INT8 quantizer
- `nanovsr_upscale` — Standalone NanoVSR 2×/4× video upscaler

> Legacy Python MLX reference scripts remain in `engines/mlx/` for offline conversion helpers (`vidu_convert_mlx`, `h3_convert_mlx`).

### Pure Swift MLX Live App Benchmarks (Apple M5 Pro, 24 GB Unified Memory, Zero Python)

| Feature / Model | Command / Preset | Output Resolution | Measured Speed | Peak Memory |
| --- | --- | --- | ---: | ---: |
| **Vidu-S3 Avatar Mini** | `vidu_generate --prefer-q4` (`288×480`, `2×` NanoVSR) | `576×960` (`48 f`) | **2.39 fps** (`2.63 fps` live `288×512`) | **11.38 GiB** |
| **SenseNova-Realita H3** | `h3_generate` (`288×480`, FAST8, `2×` NanoVSR) | `576×960` (`39 f`) | **0.81 fps** (`1.43 fps` live `288×512`) | **19.52 GiB** |
| **WearAct-480p** | `wearact_native` (`dance_01`, INT4 `g64`) | `480×832` (`21 f`) | **1.43 fps** steady (`1.13 fps` e2e) | **8.67 GiB** |
| **Loxi-Edit** | `loxi_native` (`05_fashion_walk`, INT8 `g64`, `cas=0.38`) | `384×672 → 480×832` (`21 f`) | **1.33 fps** steady (`0.97 fps` e2e) | **14.15 GiB** |

## Model Preparation & Pre-Quantized HF MLX Repositories

`LocAvatar.app` on macOS ships SHA-256 pinned manifests (`apps/desktop/src-tauri/resources/*-macos-mlx.json`) pointing directly to the 4 dedicated Apple Silicon MLX Hugging Face repositories under `locraftapp`:

| Model | Hugging Face MLX Repository | Quantization | Total Size |
| --- | --- | --- | ---: |
| **Vidu-S3 Avatar Mini** | [`locraftapp/vidu-s3-avatar-mini-mlx`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-mlx) | MLX INT4 (`g64`) Folded + T5Gemma Q4 + LightVAE + MOSS-TTS / ASR / VAD / NanoVSR | `21.35 GB` |
| **SenseNova-Realita H3** | [`locraftapp/h3-realtime-mlx`](https://huggingface.co/locraftapp/h3-realtime-mlx) | MLX INT4 (`g64`) DiT + Qwen3-VL 32B Q4 + FP16/FAST8 Video VAE + Audio VAE | `35.60 GB` |
| **WearAct-480p** | [`locraftapp/wearact-480p-mlx`](https://huggingface.co/locraftapp/wearact-480p-mlx) | MLX INT4 (`g64`) DiT + Wan2.2 VAE Enc + LightVAE 64-ch Dec | `4.34 GB` |
| **Loxi-Edit** | [`locraftapp/loxi-edit-mlx`](https://huggingface.co/locraftapp/loxi-edit-mlx) | MLX INT8 (`g64`) High/Low DiT + Wan2.1 VAE / LightVAE 24-ch | `3.19 GB` |

### Offline Conversion (Optional)

### 1. Vidu-S3 Avatar Mini

Recommended compact MLX weights on internal SSD (for 24 GB Macs, **Q4 folded** avoids swap even at `480×800 (+2×)` and allows co-resident Backbone + Refiner in live-worker mode):

```bash
# Extract 299 MB Wan2.2 encoder from Wan2.2_VAE.pth (0.16 s load vs 93 s zip read)
./build-mlx/bin/vidu_convert_mlx extract-wan22-encoder \
  --src /path/to/Wan2.2_VAE.pth \
  --out /path/to/Vidu-S3/local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors

# Compact Backbone (AdaLN-folded Q4, 8.07 GB)
./build-mlx/bin/vidu_convert_mlx compact-backbone \
  --src /path/to/Vidu-S3/avatar-mini/backbone/mlx_int8_g64 \
  --out /path/to/Vidu-S3/avatar-mini/backbone/mlx_int4_g64_folded \
  --bits 4 --group-size 64

# Compact Refiner (AdaLN-folded Q8 10.24 GB or Q4 5.55 GB)
./build-mlx/bin/vidu_convert_mlx compact-refiner \
  --src /path/to/Vidu-S3/refiner/avatar/quantized \
  --out /path/to/Vidu-S3/refiner/avatar/mlx_int4_g64_folded \
  --bits 4 --group-size 64
```

### 2. H3 SenseNova-Realita-V1.0 (with FAST8 VAE)

Convert the pruned INT8 ConvRot-256 diffusion checkpoint (`Comfy-Org/SenseNova-Realita`) to native MLX affine Q4 (`12.53 GB` on disk; `10.18 GiB` resident after on-demand `token_refiner` release):

```bash
./build-mlx/bin/h3_convert_mlx \
  --src /path/to/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors \
  --out /path/to/MiniMax-H3/diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors \
  --bits 4 --group-size 64
```

### 3. WearAct-480p (Live Try-On)

Convert `locraftapp/wearact-480p-fp8` (`wearact-480p-fp8-e4m3.safetensors`, `5.66 GB`) to native MLX affine INT4 (`3.50 GiB`, converts in `~12 s`):

```bash
./build-mlx/bin/wearact_convert_mlx \
  --src /Volumes/BANQ/Workspace/locraft/models/WearAct-480p/wearact-480p-fp8-e4m3.safetensors \
  --out /Volumes/BANQ/Workspace/locraft/models/WearAct-480p/wearact-480p-mlx-int4-g64.safetensors \
  --bits 4 --group-size 64
```

### 4. Loxi-Edit (Live Character Swap)

Convert `locraftapp/loxi-edit-fp8` (`loxi_high_fp8_e4m3.safetensors` & `loxi_low_fp8_e4m3.safetensors`) to native MLX affine INT8 (`1.36 GiB` each):

```bash
./build-mlx/bin/loxi_convert_mlx \
  --src /Volumes/BANQ/Workspace/locraft/models/Loxi-Edit/loxi_high_fp8_e4m3.safetensors \
  --out /Volumes/BANQ/Workspace/locraft/models/Loxi-Edit/loxi_high_mlx_int8_g64.safetensors \
  --bits 8 --group-size 64

./build-mlx/bin/loxi_convert_mlx \
  --src /Volumes/BANQ/Workspace/locraft/models/Loxi-Edit/loxi_low_fp8_e4m3.safetensors \
  --out /Volumes/BANQ/Workspace/locraft/models/Loxi-Edit/loxi_low_mlx_int8_g64.safetensors \
  --bits 8 --group-size 64
```

## Usage

### Vidu-S3 CLI

```bash
# Recommended on 24 GB Mac: Q4 folded (--prefer-q4) at 288x480 + 2x NanoVSR -> 576x960
./build-mlx/bin/vidu_generate \
  --prefer-q4 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --avatar-size 288 480 --duration 5.0 --upscale 2 --seed 42 \
  --output out_s3_288.mp4
```

### H3 SenseNova-Realita-V1.0 CLI

```bash
# RefA2V (portrait + driving speech) with FAST8 VAE + 2x NanoVSR + disk condition cache
./build-mlx/bin/h3_generate \
  --image assets/demo/avatar_example_image.png \
  --driving-audio assets/demo/avatar_example_audio.wav \
  --width 288 --height 480 --frames 124 \
  --vae fast8 --steps 4 --schedule euler --sampler renoise \
  --video-shift 5.0 --audio-shift 3.0 --upscale 2 --seed 42 \
  --condition-cache /tmp/h3_cond_cache \
  --output out_h3_288.mp4
```

### Web Demo (macOS MLX)

```bash
# Vidu-S3 MLX Web Demo
./apps/web/run-mlx-demo.sh --engine s3

# H3 SenseNova-Realita MLX Web Demo
./apps/web/run-mlx-demo.sh --engine h3
```

---

## Benchmarks — Apple M5 Pro (24 GB Unified Memory, `17.76 GiB` Recommended GPU Working Set)

All tests use `assets/demo/avatar_example_image.png` and `assets/demo/avatar_example_audio.wav` (seed 42). Vidu-S3 generates 5.00 s (120 frames @ 24 fps) + **2× NanoVSR**; H3 SenseNova-Realita generates 5.17 s (124 frames = `17×7 + 5` aligned @ 24 fps, 4-step Renoise, FAST8 VAE `tile_size=16`, cached portrait + Qwen3-VL condition) + **2× NanoVSR**.

### 1. Vidu-S3 Avatar Mini (Optimized MLX Q4 Folded vs Q8)

Optimizations included: zero-copy native `mx.load()` (20× faster cold load: `16.8 s → 0.81 s`), split-slice Refiner modulation (zero `[Nv, hidden]` FP32 allocation), `@mx.compile` fused RoPE/RMSNorm/SwiGLU/NanoVSR recurrent chains.

| Precision | Base → Output (+2×) | Video Gen Time | Throughput | Cold E2E Wall | Backbone | Refiner | LightVAE (+Re-enc) | NanoVSR 2× | Peak Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Q4 Folded (Opt)** | `288×480` → `576×960` | **34.63 s** | **3.47 fps** | **41.84 s** | 11.81 s | 10.86 s | 4.14 s | 7.82 s | **11.13 GiB** |
| **Q4 Folded (Opt)** | `384×640` → `768×1280` | **58.13 s** | **2.06 fps** | **65.42 s** | 17.77 s | 21.01 s | 6.86 s | 12.50 s | **13.02 GiB** |
| **Q4 Folded (Opt)** | `480×800` → `960×1600` | **96.50 s** | **1.24 fps** | **104.51 s** | 28.37 s | 37.98 s | 10.52 s | 19.63 s | **15.19 GiB** |
| Q4 Folded (Pre-opt) | `288×480` → `576×960` | 39.89 s | 3.01 fps | 73.32 s | 13.46 s | 13.44 s | 4.40 s | 8.59 s | 11.98 GiB |
| Q8 (`20.42` / `10.24 GB`) | `288×480` → `576×960` | 61.21 s | 1.96 fps | 107.10 s | 30.84 s | 15.32 s | 6.62 s | 8.45 s | 17.84 GiB |
| Q8 | `384×640` → `768×1280` | 96.55 s | 1.24 fps | 142.10 s | 45.48 s | 28.04 s | 8.63 s | 14.39 s | 19.69 GiB |
| Q8 | `480×800` → `960×1600` | 362.13 s | 0.33 fps | 414.11 s | 276.67 s* | 47.27 s | 14.19 s | 24.01 s | 21.95 GiB* |

> \* At `480×800`, Q8 Backbone exceeds the 17.76 GiB GPU working set (`21.95 GiB` peak) and hits unified-memory paging. **Q4 Folded (Opt)** stays at `15.19 GiB` peak (**3.75× faster** than Q8) with indistinguishable visual quality.

### 2. H3 SenseNova-Realita-V1.0 (Optimized MLX Q4 DiT + FAST8 VAE + NanoVSR 2×, 124 Frames)

Optimizations included: split video/audio AdaLN without `[Lq, 6, 5376]` materialization, `@mx.compile` fused norm/RoPE/SwiGLU/NanoVSR, merged static KV prefixes (`prefix_gr` / `prefix_grp`), INT8/INT4 quantized GPU KV cache, and `--reuse-last-step-kv` (4 DiT forwards/chunk instead of 5).

| Mode | Base → Output (+2×) | KV Cache | Video Gen Time | Throughput | Prefill | Denoise | KV Commit | FAST8 VAE | NanoVSR 2× | TTFF | Steady Active RAM |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Opt + `--reuse-last-step-kv`** | `288×480` → `576×960` | INT8 | **64.83 s** | **1.91 fps** | 2.36 s | 47.05 s | 0.13 s | 6.39 s | 8.90 s | **17.17 s** | **14.02 GiB** |
| **Opt (Full 4+1 KV)** | `288×480` → `576×960` | INT8 | **78.33 s** | **1.58 fps** | 2.99 s | 48.52 s | 11.54 s | 6.49 s | 8.79 s | 21.26 s | **14.06 GiB** |
| **Opt + `--reuse-last-step-kv`** | `384×640` → `768×1280` | INT8 | **119.84 s** | **1.03 fps** | 2.37 s | 91.41 s | 0.19 s | 6.72 s | 19.17 s | **27.10 s** | **14.77 GiB** |
| **Opt + `--reuse-last-step-kv`** | `480×800` → `960×1600` | INT4 | **227.00 s** | **0.55 fps** | 2.40 s | 181.51 s | 0.25 s | 13.01 s | 29.83 s | **44.11 s** | **13.73 GiB** |
| Pre-opt (Full 4+1 KV) | `288×480` → `576×960` | INT8 | 99.46 s | 1.25 fps | 6.83 s | 59.01 s | 14.22 s | 6.63 s | 12.78 s | 27.81 s | 13.43 GiB |
| Pre-opt (Full 4+1 KV) | `384×640` → `768×1280` | INT8 | 229.95 s | 0.54 fps | 6.91 s | 162.76 s | 25.95 s | 6.84 s | 27.48 s | 44.25 s | 14.18 GiB |
| Pre-opt (Full 4+1 KV) | `480×800` → `960×1600` | INT4 | 339.48 s | 0.37 fps | 6.90 s | 238.72 s | 41.88 s | 13.18 s | 38.81 s | 70.73 s | 13.44 GiB |

### 3. WearAct-480p (Live Try-On, MLX INT4 `g64`, `3.50 GiB`) & Loxi-Edit (Live Character Swap, MLX INT8 `g64`, `1.36 GiB` × 2)

Measured on the same Apple M5 Pro (24 GB Unified Memory) with built-in presets (`dance_01` and `05_fashion_walk`):

| Model | Precision | Resolution | Frames | Load Time | E2E Time | Steady FPS | Peak Memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **WearAct-480p** | MLX INT4 (`g64`) | `480×832` | 21 | 0.15 s | 16.08 s | **1.92 fps** | **12.45 GiB** |
| **WearAct-480p** | MLX INT4 (`g64`) | `384×672` | 17 | 0.15 s | 9.18 s | **2.40 fps** | **9.54 GiB** |
| **WearAct-480p + NanoVSR 2×** | MLX INT4 + FP16 | `384×672 → 768×1344` | 13 | 0.15 s | 6.50 s | **3.25 fps** | **9.35 GiB** |
| **Loxi-Edit (`480p_rt`)** | MLX INT8 (`g64`) | `384×672 → 480×832` (`cas=0.38`) | 21 | 1.36 s | 21.24 s | **1.36 fps** | **13.90 GiB** |

### 4. Reference Comparison — `locraft-app` C++/Metal H3 FL2VA Q8 + pi-H3 2-Step LoRA + FAST8 (124 Frames, `video.i2va`, 1× Base)

For architectural comparison on the same M5 Pro 24 GB machine (`locraft-h3-dev`, full-clip non-streaming I2VA with 2 Euler forwards, Sol-Attn ~25–28% exact blocks, M5 NAX `attn_steel_nax`, layer-streamed 33 GB Q8, no NanoVSR 2×):

| Base Resolution (1×) | Cold Total | Warm Denoise (2-step)\* | FAST8 Decode | Warm Gen (`denoise+vae`) | Warm Throughput (1×) | Peak Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `288×480` | 52.33 s | ~28.69 s (step2: 14.34 s) | 5.43 s | **~34.1 s** | **3.63 fps** | **5.13 GiB** |
| `384×640` | 67.54 s | ~44.78 s (step2: 22.39 s) | 5.48 s | **~50.3 s** | **2.47 fps** | **5.14 GiB** |
| `480×800` | 95.48 s | ~67.20 s (step2: 33.60 s) | 10.57 s | **~77.8 s** | **1.59 fps** | **5.13 GiB** |

> \* Step 1 includes a one-time ~7.8 s Metal GEMM autotune (`dit_forwards[0] - dit_forwards[1] ≈ 7.8 s`); `locraft-app` I2VA runs only **2** full-clip DiT forwards (66 GB total weight traffic) vs SenseNova-Realita's **32** causal streaming forwards (4 steps × 8 chunks = 349 GB weight traffic) needed for external audio lip-sync and low-TTFF streaming.
