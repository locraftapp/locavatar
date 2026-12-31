<div align="center">

# LocAvatar

**Local video generation · S3, H3 & Joi C1 voice avatars, WearAct virtual try-on and Loxi-Edit character swap**

[![Product](https://img.shields.io/badge/Website-locraft.app%2Flocavatar-087db7.svg)](https://locraft.app/locavatar/)
[![Release](https://img.shields.io/badge/Release-Win%20NV%20v1.0.1%20(cu128)%20%C2%B7%20AMD%2FMac%20v1.0.0-e11d48.svg)](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%26%20Windows%20(CUDA%20%2F%20ROCm)%20%26%20macOS%20(MLX)-blue.svg)](#desktop-app)
[![Windows](https://img.shields.io/badge/Windows-NVIDIA%20v1.0.1%20(cu128)%20%26%20AMD%20v1.0.0-0078d4.svg)](#desktop-app)
[![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon%20v1.0.0-blue.svg)](#macos-apple-silicon-desktop-app-v100--zero-homebrew-swift-mlx-dmg)
[![Joi C1-Avatar](https://img.shields.io/badge/HF-joi--c1--avatar--turbo-f43f5e.svg)](https://huggingface.co/locraftapp/joi-c1-avatar-turbo)
[![Vidu S3](https://img.shields.io/badge/HF-vidu--s3--avatar--mini--int4-yellow.svg)](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)
[![H3 Realtime](https://img.shields.io/badge/HF-h3--realtime-purple.svg)](https://huggingface.co/locraftapp/h3-realtime)
[![WearAct-480p](https://img.shields.io/badge/HF-wearact--480p--fp8-10b981.svg)](https://huggingface.co/locraftapp/wearact-480p-fp8)
[![Loxi-Edit](https://img.shields.io/badge/HF-loxi--edit--fp8-2563eb.svg)](https://huggingface.co/locraftapp/loxi-edit-fp8)
[![License](https://img.shields.io/badge/License-BUSL--1.1%20(Engine)-green.svg)](#license)

**English** | [简体中文](README.zh-CN.md)

</div>

<p align="center">
  <a href="docs/videos/overview-en.mp4"><img src="docs/images/overview-en.gif" width="720" alt="S3 · H3 · WearAct · Loxi-Edit" /></a>
  <br />
  <a href="docs/videos/overview-en.mp4"><strong>▶ Watch the four demo interfaces side by side · 22 s</strong></a>
</p>

---

## What's New · Release Timeline

| Date | Update | Quick Jump |
| --- | --- | --- |
| **2026-12-31** | **NEW · Joi C1-Avatar Turbo** — Single-GPU RTX 4090 **540p real-time (`26.9–43.8 fps`, `11.6–13.6 GiB`)** + pure C++20/CUDA **720p quality-first (`Full-44L + Full-36L VAE + ReCaVSR-5B FP8`)**, Web Demo (`12` official presets), & HF weight pack | [Demos & Benchmarks](#joi-c1-avatar-turbo) · [Deploy & Build](#joi-c1-avatar-deploy) · [HF Pack](https://huggingface.co/locraftapp/joi-c1-avatar-turbo) |
| **2026-12-27** | **Windows NVIDIA Desktop App `v1.0.1` (CUDA 12.8)** — Native RTX 50 Blackwell support & Live Try-On streaming | [Desktop App](#desktop-app) · [Release v1.0.1](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) |
| **2026-12-24** | **Cross-Platform Desktop App `v1.0.0`** — Zero-Python installers for Windows NVIDIA, Windows AMD RDNA 3/3.5, and macOS Apple Silicon (Swift MLX) | [Desktop App](#desktop-app) · [macOS MLX](#macos-apple-silicon-desktop-app-v100--zero-homebrew-swift-mlx-dmg) |
| **2026-12-19** | **Loxi-Edit Character Swap** — Pure C++20/CUDA FP8 dual-stage video editing (`20.8 fps`, `11.8 GiB`) | [Showcase & Deploy](#video-character-swap--loxi-edit) |
| **2026-12-17** | **WearAct-480p Real-Time Virtual Try-On** — Pure C++20/CUDA FP8 (`35.5 fps` RTX 5090 / `24.5–40.3 fps` RTX 4090, `10.6 GiB`) | [Showcase & Benchmarks](#real-time-virtual-try-on-wearact-480p) · [Quick Start](#quick-start) |
| **2026-12-14** | **SenseNova-Realita H3 + Sol-24L VAE + RTX 4090 3-Tier DMA** — 24L non-causal VAE (`27.6 fps` 5090) & 3-engine side-by-side comparison | [3-Engine Comparison](#three-engine-side-by-side-comparison-rtx-5090--rtx-4090) · [Performance](#performance) |
| **2026-12-08** | **Vidu S3 Avatar Mini** — Pure C++20/CUDA voice-to-video avatar (`40.66 fps` RTX 5090 / `24.6–26.7 fps` RTX 4090) | [Voice Avatars](#voice-avatars) · [Quick Start](#quick-start) |

---

## Why LocAvatar?

**LocAvatar** brings the entire real-time voice-to-video interactive avatar stack onto a **single local NVIDIA GPU** — with native C++20/CUDA engines for both **Vidu S3** and **SenseNova-Realita V1.0 (MiniMax-H3)**:

- **100% Local & Privacy-Preserving**: Silero VAD, SenseVoice-Small-INT8 (ASR), MOSS-TTS-Nano-100M (TTS + zero-shot voice cloning), video generation (**Vidu S3** or **SenseNova-Realita H3**), and 2×/4× **NanoVSR** super-resolution all run locally.
- **Above Real-Time Generation**: Up to **40.66 fps** (`384×2 → 768×1280`) and **29.7 fps** (`480×2 → 960×1280` streaming) with Vidu S3, and **29.0 fps** (`480×640` 1×) / **27.6 fps** (`384` Sol-24L VAE) with SenseNova-Realita H3 on a single RTX 5090; **24.57–26.68 fps** (`288×2` / `288` Vidu S3) and **21.5 fps** (`288` Sol-24L Realita H3) on a single RTX 4090.
- **Dual-Engine Flexibility**: Switch live between **Vidu S3** (ultra-sharp 2-stage Backbone+Refiner) and **SenseNova-Realita H3** (17-frame causal KV-cache streaming, RefA2V & RefA2VA, FAST8 / 24L Sol-H3 / Full 36L Video VAEs).
- **Custom Portraits & OpenAI-Compatible LLMs**: Upload any portrait ratio (`288×2` up to `768`), chat out of the box or connect any local/cloud OpenAI-compatible LLM.
- **Real-Time Virtual Try-On (`WearAct-480p`)**: Pure C++20/CUDA native engine (zero Python, zero LibTorch) running **35.4–36.5 fps** steady (`33.76 fps` e2e) at `480×832` in **10.69 GiB VRAM** on RTX 5090, and **24.53 fps** steady (`480×832`, **10.57 GiB**) / **40.25 fps** steady (`384×672`, **9.30 GiB**) on a single **RTX 4090 (`sm_89`)** — built directly into the LocAvatar Web Demo (`Live Try-On · WearAct`).

---

## Voice avatars

| Model | Showcase |
| --- | --- |
| **Joi C1-Avatar Turbo (NEW)** | [▶ 540p Real-Time UI Showcase · EN (27 s, RTX 4090)](https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_en.mp4) · [ZH](https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_zh.mp4) · [Jump to section](#joi-c1-avatar-turbo) |
| Vidu S3 Avatar Mini | [▶ Voice Avatar UI showcase · 26 s](docs/videos/demo-en.mp4) |
| SenseNova-Realita H3 | [▶ Voice Avatar UI showcase · 6 cases](docs/videos/h3-avatar-showcase-en.mp4) · [Web dialogue · 36 s](https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_realita_h3_en_480x2_ui.mp4) |

---

<a id="joi-c1-avatar-turbo"></a>
## Joi C1-Avatar Turbo (540p Real-Time & Pure C++ 720p)

LocAvatar now supports Tencent's [**Joi C1-Avatar Turbo**](https://huggingface.co/tencent/Joi-C1-Avatar) (44-layer pruned MiniMax-H3 W4A8 ConvRot) with both **540p real-time streaming on a single RTX 4090** (`sr528`: `26.9–43.8 fps`, `11.6–13.6 GiB`) and our **pure C++20/CUDA end-to-end 720p quality-first engine** (`joi_native`: lossless unpacked `joi_44l_w4a8.safetensors` + `Full-36L VAE (tile=16)` + our FP8 E4M3 re-quantized `ReCaVSR-5B 720p` + `FlashDecoder-S`, weights published at [**`locraftapp/joi-c1-avatar-turbo`**](https://huggingface.co/locraftapp/joi-c1-avatar-turbo)).

<!-- GITHUB_INLINE_VIDEO: Drag joi_demo_540p_en.mp4 into GitHub editor and paste the user-attachments URL here for native inline playback -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_en.mp4">
    <img src="docs/images/joi-demo-en.jpg" alt="Play the LocAvatar Joi C1-Avatar Turbo 540p Real-Time UI Showcase (EN, RTX 4090)" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_en.mp4"><strong>▶ Watch Joi C1-Avatar Turbo 540p Real-Time UI Showcase — EN (RTX 4090, 4 Official Cases, 1600×960)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_zh.mp4"><strong>▶ Watch ZH UI Showcase</strong></a>
</p>

### RTX 4090 (`sm_89`, 24 GB) Verified Benchmarks (`joi.qq.com/#tiers` & Official Demos)

Measured on a single **RTX 4090** with identical 1080p frame-0 portraits, original 32 kHz audio, and official prompts (`sr528` = real-time 540p matching official 4090 540p; `hq720` = pure C++20/CUDA `Full-44L + Full-36L VAE + ReCaVSR-5B FP8` matching official 5090 720p):

| Official Case (`joi.qq.com`) | Aspect / Duration | 540p Real-Time (`sr528` · FPS / TTFF / VRAM) | 720p Quality-First (`joi_native` · S1 / SR / E2E FPS) | 720p VRAM (`S1 / SR`) |
| --- | :---: | :---: | :---: | :---: |
| `hanfu_02_star_eyes` (Star Eyes Hanfu) | `1:1` · 5.17 s | `528×528` · **43.48 fps** / `0.71 s` / `11.63 GiB` | `720×720` · `18.52` / **42.00** / `12.85 fps` | `15.09 / 7.83 GiB` |
| `catgirl_01_devil` (Imp Horns Catgirl) | `1:1` · 5.17 s | `528×528` · **43.80 fps** / `0.71 s` / `11.64 GiB` | `720×720` · `18.51` / **53.19** / `13.73 fps` | `15.09 / 7.83 GiB` |
| `puppy_05_hearts_wink` (Wink & Paw Wave) | `1:1` · 5.17 s | `528×528` · **43.40 fps** / `0.71 s` / `11.64 GiB` | `720×720` · `18.49` / **53.42** / `13.74 fps` | `15.09 / 7.83 GiB` |
| `G_singing_06` (Live Stage Singing) | `16:9` · 10.12 s | `960×528` · **26.97 fps** / `0.91 s` / `13.62 GiB` | `1280×720` · `11.82` / **34.07** / `8.78 fps` | `18.31 / 9.18 GiB` |
| `G_emotion_01` (Expressive Close-Up) | `16:9` · 10.12 s | `960×528` · **26.91 fps** / `0.87 s` / `13.62 GiB` | `1280×720` · `11.82` / **34.32** / `8.79 fps` | `18.31 / 9.18 GiB` |
| `G_open_film_06` (Cinematic Dialogue) | `16:9` · 10.12 s | `960×528` · **26.88 fps** / `0.88 s` / `13.62 GiB` | `1280×720` · `11.61` / **34.29** / `8.67 fps` | `18.31 / 9.18 GiB` |
| `joi_shenlubai_room0` (Vertical Long Shot) | `9:16` · 8.00 s | `528×960` · **26.97 fps** / `0.87 s` / `13.58 GiB` | `720×1280` · `27.0` / **45.16** / `17.04 fps` (`TAEH3`) | `13.6 / 8.56 GiB` |

- Also includes pure C++ **`Full-36L + Overlapped NanoVSR 2×`** (`704×704` co-resident on 24 GB RTX 4090 at `18.86 GiB`, `SR 41–43 fps`).

<a id="joi-c1-avatar-deploy"></a>
### Deploy & Build Joi C1-Avatar Turbo (CLI & Web Demo)

```bash
# 1. Download our pre-packaged pure C++/FP8 weights from Hugging Face
hf download locraftapp/joi-c1-avatar-turbo --local-dir models/joi-c1-avatar-turbo --exclude "demos/*"

# 2. Build the pure C++20/CUDA engine (arch=89 for RTX 4090, arch=120 for RTX 5090)
arch=89
cmake -S engines/nvidia/joi/native -B build-joi-sm$arch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
cmake --build build-joi-sm$arch --target joi_native recavsr720_native -j$(nproc)

# 3. Launch Web Demo (12 built-in official presets + 540p/720p synchronized split-slider reports)
PORT=8894 apps/web/run-joi-demo.sh
# Open http://127.0.0.1:8894/?mode=joi
# 540p RT & 720p HQ multi-tier report: http://127.0.0.1:8894/api/joi/report/tiers/index.html
```

Full build, 540p real-time CLI, and 720p pure C++ commands are documented in [**docs/JOI_AVATAR.md**](docs/JOI_AVATAR.md).

---

## Three-Engine Side-by-Side Comparison (RTX 5090 & RTX 4090)

Same anime portrait (`locavatar-char-01`, 3:4), identical 3-turn local MOSS-TTS 48 kHz voice dialogue, comparing **Vidu S3** vs **SenseNova-Realita H3 (Sol-24L VAE)** vs **Original H3 (Pi-H3 1.5 2-step DWD)** on RTX 5090:

<!-- GITHUB_INLINE_VIDEO: Drag char01_compare_3in1_en_480x2.mp4 into GitHub editor and paste the user-attachments URL here for native inline playback -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_en_480x2.mp4">
    <img src="docs/images/char01-compare-en.jpg" alt="Play the 3-Engine Side-by-Side Comparison (EN, 480x2)" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_en_480x2.mp4"><strong>▶ Watch RTX 5090 3-Engine Comparison (480×2 → 960×1280, 1080p)</strong></a>
</p>

Same 3-engine comparison measured on a single **RTX 4090 (`sm_89`, 22.5 GiB)** at **`384×2` (`384×512` → `768×1024`)** and **`288×2` (`288×384` → `576×768`)**:

<!-- GITHUB_INLINE_VIDEO: Drag char01_compare_3in1_en_384x2_4090.mp4 into GitHub editor and paste the user-attachments URL here for native inline playback -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_en_384x2_4090.mp4">
    <img src="docs/images/char01-compare-4090-en.jpg" alt="Play the RTX 4090 3-Engine Side-by-Side Comparison (EN, 384x2)" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_en_384x2_4090.mp4"><strong>▶ Watch RTX 4090 3-Engine Comparison (384×2 → 768×1024, 1080p)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_en_288x2_4090.mp4"><strong>▶ Watch RTX 4090 Real-Time 288×2 Comparison (576×768)</strong></a>
</p>

---

## Real-Time Virtual Try-On (`WearAct-480p`)

LocAvatar now includes a **pure C++20/CUDA 12.8 native streaming virtual try-on engine (`wearact_native`)** powered by our pre-quantized FP8 E4M3 DiT + cuDNN 9 + 64-channel LightVAE pack ([`locraftapp/wearact-480p-fp8`](https://huggingface.co/locraftapp/wearact-480p-fp8)), integrated directly into the Web Demo (`Live Try-On · WearAct` mode).

<!-- GITHUB_INLINE_VIDEO: Drag wearact_demo_showcase_en.mp4 into GitHub editor and paste the user-attachments URL here for native inline playback -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_en.mp4">
    <img src="docs/images/wearact-demo-en.jpg" alt="Play the LocAvatar WearAct-480p Real-Time Virtual Try-On Demo Showcase (EN, 6 Official Cases)" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_en.mp4"><strong>▶ Watch Full LocAvatar Real-Time Try-On UI Showcase — EN (6 Official Cases, 1600×960)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_zh.mp4"><strong>▶ Watch ZH UI Showcase</strong></a>
</p>

### WearAct-480p Single-GPU RTX 5090 Performance (`480×832`, 6 Official Cases)

All 6 official WearAct cases (bundled `dance_01`/`dance_02` + `WearAct-Bench` diversity, bottoms, garment interaction, and full outfit) reproduced with identical inputs, prompts, and seed — **outperforming the upstream 5-GPU `35.2 fps` cluster setup on a single RTX 5090** with zero artifact frames (`584/584` frames verified):

| Official Case | Category | Frames | Official PyTorch BF16 (Steady / E2E) | Pure C++/CUDA Native (Steady / E2E) | Speedup | Peak VRAM (Official → Native) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dance_01` (Pink Tweed Jacket) | Official Bundled · Top | 125 | 8.39 / 7.50 fps (`16.68 s`) | **35.51 / 33.76 fps** (`3.70 s`) | **4.23×** | `28.4 GiB` → **`10.69 GiB`** |
| `dance_02` (Navy Ruffled Cardigan) | Official Bundled · Top | 125 | 8.38 / 7.78 fps (`16.06 s`) | **35.50 / 33.74 fps** (`3.71 s`) | **4.24×** | `28.4 GiB` → **`10.69 GiB`** |
| `short_diversity_000002` (Puffer Vest) | WearAct-Bench · Diversity | 71 | 7.84 / 7.21 fps (`9.84 s`) | **36.03 / 30.40 fps** (`2.34 s`) | **4.60×** | `28.4 GiB` → **`10.69 GiB`** |
| `short_diversity_000003` (Cargo Skirt) | WearAct-Bench · Bottoms | 81 | 8.27 / 7.63 fps (`10.61 s`) | **35.63 / 31.50 fps** (`2.57 s`) | **4.31×** | `28.4 GiB` → **`10.69 GiB`** |
| `interaction_expected_000001` (Striped Tee) | WearAct-Bench · Interaction | 57 | 7.87 / 7.11 fps (`8.02 s`) | **36.50 / 30.42 fps** (`1.87 s`) | **4.64×** | `28.4 GiB` → **`10.69 GiB`** |
| `long_video_000015` (Sequin Mini Dress) | WearAct-Bench · Full Outfit | 125 | 8.59 / 7.96 fps (`15.70 s`) | **35.41 / 33.66 fps** (`3.71 s`) | **4.12×** | `28.4 GiB` → **`10.69 GiB`** |

### WearAct-480p RTX 4090 (`sm_89`) & RTX 5090 (`sm_120`) Resolution Scaling (`125 frames / 16 chunks`)

Verified on local single-GPU hardware with `wearact_native` (pure C++20/CUDA FP8 E4M3 + cuDNN 9 + 2-Stream Async Overlap, zero artifacts):

| GPU (Arch) | Resolution | Steady FPS | E2E FPS | 125-Frame Wall Time | Mean 8f Chunk | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 5090** (`sm_120`, 32 GB) | `480×832` | **35.51 fps** | **33.76 fps** | `3.70 s` | `225.3 ms` | `10.69 GiB` |
| **RTX 5090** (`sm_120`, 32 GB) | `384×672` | **55.08 fps** | **51.90 fps** | `2.41 s` | `145.2 ms` | `9.42 GiB` |
| **RTX 4090** (`sm_89`, 24 GB) | `480×832` | **24.53 fps** | **23.26 fps** | `5.38 s` | `326.1 ms` | `10.57 GiB` |
| **RTX 4090** (`sm_89`, 24 GB) | `384×672` | **40.25 fps** | **37.90 fps** | `3.30 s` | `198.7 ms` | `9.30 GiB` |

- **Engine Stack**: Fused QKV FP8 E4M3 cuBLASLt GEMM (with automatic `sm_89` epilogue fallback) + FlashAttention-2 (`hdim=128`) + cuDNN 9 64-ch LightVAE (`31.6 ms / 8f`, **15.3×** faster decode, per-shape math-type autotuning) + 2-Stream Async Overlap (`0` Python / LibTorch runtime overhead).

---

## Video character swap · Loxi-Edit

The Swap demo reels show the target character reference in the sidebar and play the source video and swapped result in sync. The sidebar shows the active case, measured speed and GPU memory.

| Showcase · RTX 5090 | Cases | Steady FPS | E2E FPS | VRAM |
| --- | ---: | ---: | ---: | ---: |
| [▶ Genjutsu · Sports, dance and more](docs/videos/loxi-genjutsu-en.mp4) | 14 | 20.83 | 20.33 | 12.18 GiB |
| [▶ Loxi-Edit · Official examples](docs/videos/loxi-compare-en.mp4) | 8 | 20.20 | 19.10 | 11.79–11.80 GiB |

Both reels use native 480×832 or 832×480 C++/CUDA FP8 with a 24-channel LightVAE encoder and decoder. FPS values are arithmetic means across cases. VRAM is the reported range. The Genjutsu run includes person detection to pass empty frames through.

[![Swap preview](docs/images/loxi-genjutsu-en.jpg)](docs/videos/loxi-genjutsu-en.mp4)

[**Case metrics and playback notes**](docs/LOXI_RESULTS.md) · [**RTX 4090 setup**](docs/RTX4090_SYNC_AND_BENCHMARK.md#loxi-edit)

### Run a swap · CLI & Web Demo

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and run the commands from the LocAvatar repository root. The [FP8 pack](https://huggingface.co/locraftapp/loxi-edit-fp8) contains both DiT stages and both VAEs (2.83 GiB). The [engine guide](engines/nvidia/loxi-edit/README.md#export-from-the-upstream-weights) also covers exporting from the upstream weights. Building the engine requires CUDA 12.8, cuDNN 9 development files, CMake 3.25+, Ninja and FFmpeg. Set `arch=89` for RTX 4090.

```bash
arch=120
hf download locraftapp/loxi-edit-fp8 --local-dir models/Loxi-Edit-FP8 --exclude "demos/*"
export LOXI_FP8_DIR="$PWD/models/Loxi-Edit-FP8"
cmake -S engines/nvidia/loxi-edit/native -B build-loxi-sm$arch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
cmake --build build-loxi-sm$arch --target loxi_native -j4
export LOXI_NATIVE_BIN="$PWD/build-loxi-sm$arch/bin/loxi_native"

"$LOXI_NATIVE_BIN" --high "$LOXI_FP8_DIR/loxi_high_fp8_e4m3.safetensors" \
  --low "$LOXI_FP8_DIR/loxi_low_fp8_e4m3.safetensors" \
  --vae "$LOXI_FP8_DIR/lightvaew2_1_bf16.safetensors" \
  --input-video driving.mp4 --ref-image target.png --width 480 --height 832 \
  --max-frames 125 --out-mp4 swapped.mp4
```

For the web demo, keep the exported paths above and use Node.js 22+ and Python 3.10+. The optional person gate uses NumPy, PyTorch and torchvision.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install aiohttp
(cd apps/web && npm ci && npm run build)
LOCAVATAR_PYTHON="$PWD/.venv/bin/python" apps/web/run-loxi-demo.sh --host 127.0.0.1 --port 8894
```

Open [Live Swap · Loxi-Edit](http://127.0.0.1:8894/?mode=swap), upload the driving video and target image, and select **480×832 (Native 480p · Light 24-ch)** to match the CLI. The default web preset renders at 384×672 and upscales to 480×832 with CAS.

---

## Desktop App

> [!IMPORTANT]
> **Choose the right release before downloading:**
> - **Windows · NVIDIA (RTX 30 / 40 / 50)** → Download **[Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1)** (**CUDA 12.8**, requires NVIDIA Driver **570+**, native RTX 50 Blackwell `sm_120a` fix + Live Try-On Streaming). Do **not** use the legacy `v1.0.0` (`cu124`) Windows NVIDIA build.
> - **Windows · AMD (RDNA 3 / 3.5) & macOS · Apple Silicon** → Download **[Release `v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0)**.

**LocAvatar Desktop App** ships **zero-Python native installers** across all three desktop platforms:

| Edition | Platform & Hardware | Package & Size | Latest Download |
| --- | --- | --- | --- |
| **Windows · NVIDIA CUDA (`v1.0.1`)** | Windows 10/11 x64 · RTX 30/40/50 (`sm_80`–`sm_120a` native, Driver 570+) | Installer `414.3 MiB` + CUDA 12.8 Runtime (`1,836.8` + `892.2 MiB`) | [Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) · [`Setup EXE`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe) · [`CUDA ZIP`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip) · [`Torch ZIP`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip) · [`Install PS1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA.ps1) |
| **Windows · AMD ROCm (`v1.0.0`)** | Windows 10/11 x64 · RDNA 3 / 3.5 (`gfx1100`–`gfx1151`, Adrenalin) | All-in-one Installer `168.1 MB` | [`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe.sha256) |
| **macOS · Apple Silicon (`v1.0.0`)** | macOS 14+ `arm64` · M-series (24 GB+ Unified Memory rec.) | Zero-Homebrew DMG `87.2 MB` | [`LocAvatar_1.0.0_aarch64.dmg`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg.sha256) |

### NVIDIA CUDA Windows Desktop App (`v1.0.1` · CUDA 12.8 · Native RTX 50 Blackwell)

On **Windows 10/11 (x64) with NVIDIA RTX 30 / 40 / 50 series GPUs**, **LocAvatar NVIDIA ([`v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1))** ships as a **zero-Python NSIS installer ([`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe), 414.3 MiB)** paired with a verified **CUDA 12.8.1 / cuDNN 9.10.2.21 / LibTorch 2.7.1+cu128** companion runtime split into two archives ([`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip), 1,836.8 MiB + [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip), 892.2 MiB) — running all 4 core models **100% locally with zero Python, zero CUDA Toolkit, and zero FFmpeg setup** on target machines:

- **All 4 Models Native on NVIDIA CUDA (Zero Python)**: **Vidu S3** (`vidu_generate.exe` + `vidu_worker.dll`), **SenseNova-Realita H3** (pure-Rust `h3_native` + `h3_stream_daemon.exe`, **zero Python**), **WearAct-480p** (`wearact_native.exe` with persistent `--live-worker` streaming + **OBS Clean Feed** & live garment hot-swap), **Loxi-Edit** (`loxi_native.exe`), plus **NanoVSR 2×/4×** super-resolution and offline local speech (**MOSS-TTS**, **SenseVoice ASR**, **Silero VAD**).
- **Native Multi-Architecture CUDA 12.8 Fat Binaries (`sm_80;sm_86;sm_89;sm_90;sm_120a` + `compute_120` PTX)**: Fixes [Issue #4](https://github.com/locraftapp/locavatar/issues/4) (`no kernel image` & cuDNN 9.1 crash on RTX 50 / Blackwell). Single build natively targets **Ampere (`sm_80`/`sm_86`, RTX 3090/3080)**, **Ada Lovelace (`sm_89`, RTX 4090/4080/4070)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_120a`, RTX 5090/5080/5070 Ti)** with native NVFP4 instructions, static `ffmpeg.exe`/`ffprobe.exe`, WebView2 offline installer, and VC++ x64 runtimes included.
- **Startup Hardware & Runtime Probe (`nv_gpu_probe.exe`)**: Automatically detects GPU model, compute capability (`sm_XX`), VRAM, NVIDIA driver version (CUDA 12.8+ / R570+), and companion `cu128` runtime readiness on startup — showing graded bilingual warnings for low VRAM (< 16 GB), Ampere FP8 limits, missing runtime packs, outdated drivers, or unsupported non-NVIDIA / pre-Ampere GPUs.
- **Built-in Higgsfield Demo Presets**: Ships with ready-to-run **WearAct (`01_higgsfield_black_tee` + `dance_01`)** and **Loxi-Edit (`05_fashion_walk`)** presets so you can test real-time virtual try-on and character swap immediately after linking or downloading model weights.

#### NVIDIA Windows App Live Screenshots (English)

| Live Avatar · Vidu S3 (`384×672 → 768×1344`, 2× SR) | Live Avatar · Realita H3 (Zero-Python Native Rust) |
| :---: | :---: |
| <img src="docs/images/desktop-win-avatar-en.png" alt="LocAvatar NVIDIA Windows App - Live Avatar Vidu S3 (EN)" width="440" /> | <img src="docs/images/desktop-win-h3-en.png" alt="LocAvatar NVIDIA Windows App - Live Avatar Realita H3 (EN)" width="440" /> |
| **Live Try-On (`WearAct-480p` · Higgsfield Preset · RTX 4090)** | **Live Swap (`Loxi-Edit` · Higgsfield Preset · RTX 4090)** |
| <img src="docs/images/desktop-win-tryon-en.png" alt="LocAvatar NVIDIA Windows App - Live Try-On WearAct (EN)" width="440" /> | <img src="docs/images/desktop-win-swap-en.png" alt="LocAvatar NVIDIA Windows App - Live Swap Loxi-Edit (EN)" width="440" /> |

| Model Management & NVIDIA GPU Detection (`Settings → Models`) |
| :---: |
| <img src="docs/images/desktop-win-models-en.png" alt="LocAvatar NVIDIA Windows App - Model Management and GPU Detection (EN)" width="580" /> |

<details>
<summary><strong>View Chinese UI Screenshots (NVIDIA Windows 桌面应用中文实测界面)</strong></summary>

| 实时数字人 · Vidu S3（`384×672 → 768×1344`，2× 超分） | 实时数字人 · Realita H3（纯 Rust 零 Python 原生引擎） |
| :---: | :---: |
| <img src="docs/images/desktop-win-avatar-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时数字人 Vidu S3（中文）" width="440" /> | <img src="docs/images/desktop-win-h3-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时数字人 Realita H3（中文）" width="440" /> |
| **实时换衣（`WearAct-480p` · Higgsfield 内置示例 · RTX 4090 实测）** | **实时换人（`Loxi-Edit` · Higgsfield 内置示例 · RTX 4090 实测）** |
| <img src="docs/images/desktop-win-tryon-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时换衣 WearAct（中文）" width="440" /> | <img src="docs/images/desktop-win-swap-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时换人 Loxi-Edit（中文）" width="440" /> |

| 模型管理与 NVIDIA 显卡架构检测（`设置 → 模型管理`） |
| :---: |
| <img src="docs/images/desktop-win-models-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 模型管理与显卡检测（中文）" width="580" /> |

</details>

#### How to Install & Use (NVIDIA Windows `v1.0.1`)

1. **Install the NVIDIA Driver**: Ensure Windows 10/11 (x64) has an official **NVIDIA Game Ready or Studio Driver 570+** (CUDA 12.8+). No Python, CUDA Toolkit, or FFmpeg installation is required.
2. **Download Release Assets**: From [GitHub Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1), download all 5 files into the same folder (the `cu128` companion runtime is split into `-cuda.zip` and `-torch.zip` to stay under GitHub Releases' 2 GiB per-file limit):
   - [`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe) (`414.3 MiB`, SHA-256: `A761765025F791E4E3826B33B48B969E150E9AA1E3E6F838678DF2E9A79D563F`)
   - [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip) (`1,836.8 MiB`, SHA-256: `AEEF5057993C5FA37B8603DF4E790EC6A44765526BD0F3A695FC018CA7C10CE1`)
   - [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip) (`892.2 MiB`, SHA-256: `9A12CDB1765D2B2B2B866A393592009007F32D49FB5979E62B7E43EFC1F2B630`)
   - [`Install-LocAvatar-NVIDIA.ps1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA.ps1) & [`Install-LocAvatar-NVIDIA-Runtime.ps1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA-Runtime.ps1)
3. **Install App + Companion Runtime** (unsigned direct build — if Windows SmartScreen prompts, verify SHA-256 and click **More info → Run anyway**):
   - **Option A — One-command verified install (PowerShell)** in the download folder:
     ```powershell
     .\Install-LocAvatar-NVIDIA.ps1 `
       -InstallerSha256 'A761765025F791E4E3826B33B48B969E150E9AA1E3E6F838678DF2E9A79D563F' `
       -CudaRuntimeSha256 'AEEF5057993C5FA37B8603DF4E790EC6A44765526BD0F3A695FC018CA7C10CE1' `
       -TorchRuntimeSha256 '9A12CDB1765D2B2B2B866A393592009007F32D49FB5979E62B7E43EFC1F2B630'
     ```
   - **Option B — GUI installer + runtime extraction**: Double-click `LocAvatar.NVIDIA_1.0.1_x64-setup.exe` (installs to `%LOCALAPPDATA%\LocAvatar NVIDIA` without touching system `PATH`), then extract both `-cuda.zip` and `-torch.zip` into `%LOCALAPPDATA%\LocAvatar NVIDIA\resources\win-nvidia\` via `.\Install-LocAvatar-NVIDIA-Runtime.ps1`.
4. **Launch & Provision Models**: Open **LocAvatar NVIDIA** from the Start Menu (uses local port `18894` and `%APPDATA%\LocAvatar NVIDIA`).
   - Startup automatically checks your NVIDIA GPU, compute capability, VRAM, driver, and `cu128` runtime pack.
   - First-time users can download weights directly from the startup dialog or **Settings → Models** (resumable SHA-256 verified downloads).
   - If you already downloaded weights locally, click **Later** and point **Settings → Models** to your existing `avatar-mini-int4`, `SenseNova-Realita-V1.0-Comfyui`, `wearact-480p-fp8`, and `Loxi-Edit-FP8` folders.
5. **Run All 4 Workspaces**:
   - **Live Avatar**: Switch freely between **Vidu S3 Avatar Mini** and **SenseNova-Realita (H3)**, upload any vertical portrait, select resolution (`288`/`384`/`480`/`640` + optional `2× SR` NanoVSR), and chat in **Text** or **Voice** mode (with 10 built-in EN/ZH MOSS-TTS voices + zero-shot voice cloning).
   - **Live Try-On (`WearAct-480p`)**: Click the built-in **Higgsfield · Lounge Black Graphic Tee** (or **Studio Dance**) preset — or upload your own MP4/MOV video and garment image — and click **Start Try-On** or **Start Live Stream** (+ **Clean Feed (OBS)** pop-out with live garment hot-swap, ~23–27 fps steady on RTX 4090 at `480×832`).
   - **Live Swap (`Loxi-Edit`)**: Click the built-in **Higgsfield · Urban Style Walk** preset — or upload any driving video and target character portrait — and click **Start Swap** (~24–28 fps steady on RTX 4090 at `480×832`).

### Prerequisites & Requirements

| Category | Requirements & Notes |
| --- | --- |
| **Operating System** | Windows 10 / Windows 11 (64-bit x64). WebView2 Evergreen offline installer and VC++ x64 runtime DLLs are bundled in the NSIS setup. |
| **GPU & Driver** | **NVIDIA RTX 4090 (24 GB, `sm_89`)** or **RTX 5090 (32 GB, `sm_120a` native)** recommended; **RTX 4070/4080/5070 Ti/5080 (12–16 GB)** and **RTX 3090 (`sm_86`)** are supported with startup advisories (WearAct/Loxi-Edit require hardware FP8 on `sm_89+`). Requires official NVIDIA driver **570+** (CUDA 12.8+). |
| **Disk Space** | Vidu S3 Avatar Mini INT4 + MOSS-TTS requires **~42.5 GB**; optional SenseVoice ASR + Silero VAD (~242 MB); optional **SenseNova-Realita H3** (~36 GB); **WearAct-480p FP8** (~6.2 GB); **Loxi-Edit FP8** (~2.8 GB). |
| **Zero-Python Packaged App** | End users installing `v1.0.1` need **no Python, no CUDA Toolkit, no LibTorch, and no FFmpeg**. |
| **Building from Source** | Building installers from source (`.\scripts\build-windows-nvidia-desktop.ps1 -BundleNsis`) requires **Node.js 20/22**, **Rust / Cargo 1.77+**, **VS 2022 C++ Build Tools**, **CUDA Toolkit 12.8+**, **LibTorch 2.7.1+cu128**, **cuDNN 9.10+**, **CMake 3.25+**, **Ninja**, and static **FFmpeg/FFprobe**. |

<details>
<summary><strong>Build from Source — NVIDIA Windows Desktop App & Installer (PowerShell)</strong></summary>

```powershell
# One-command multi-arch native CUDA 12.8 build + Vite frontend + NSIS v1.0.1 installer + split companion runtime ZIPs
.\scripts\build-windows-nvidia-desktop.ps1 -BundleNsis

# Or run in dev mode against locally built engines in build-win\bin\
$env:PATH = "D:\path\to\libtorch\lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;$env:PATH"
$env:LOCAVATAR_MODEL_ROOT = "D:\path\to\models\avatar-mini-int4"
cd apps\desktop
npm install
npm run tauri dev
```

For detailed packaging steps, verification gates, and uninstall instructions, see [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md), [AGENTS.md](AGENTS.md), and [apps/desktop/README.md](apps/desktop/README.md).

</details>

### AMD ROCm Windows Desktop App (`v1.0.0` · Zero-Python All-in-One Installer)

On **Windows 10/11 (x64) with AMD RDNA 3 / 3.5 GPUs**, **LocAvatar AMD (`v1.0.0`)** ships as a **single self-contained NSIS installer ([`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe), 168.1 MB)** that runs all 4 core models **100% locally with zero Python, zero ROCm SDK, and zero FFmpeg setup** on target machines:

- **All 4 Models Native on AMD HIP/ROCm**: **Vidu S3** (`vidu_generate.exe`), **SenseNova-Realita H3** (pure-Rust `h3_native` + `h3_stream_daemon.exe`, **zero Python**), **WearAct-480p** (`wearact_native.exe`), **Loxi-Edit** (`loxi_native.exe`), plus **NanoVSR 2×/4×** super-resolution.
- **Multi-Architecture RDNA 3 / 3.5 Fat Binary (`gfx1100;gfx1101;gfx1102;gfx1151`)**: Covers desktop & workstation **RX 7600–7900 XTX**, **Radeon PRO W7500–W7900**, and **Ryzen AI Max (Radeon 8050S / 8060S)**, with minimal ROCm 6.2 DLLs, RDNA 3/3.5 Tensile kernels, static FFmpeg/FFprobe, and VC++ runtimes bundled inside the installer.
- **Startup Hardware Probe & Graded Warnings**: Automatically detects GPU model, GCN architecture, VRAM, and HIP runtime readiness via `amd_gpu_probe.exe`, warning users cleanly on low-VRAM (< 16 GB) or unsupported hardware (RDNA 2, RDNA 4, NVIDIA, Intel, or missing Adrenalin driver).
- **Built-in Demo Presets**: Ships with ready-to-run **WearAct (`dance_01`)** and **Loxi-Edit (Higgsfield `05_fashion_walk`)** presets so you can test live try-on and character swap immediately after downloading model weights.

#### AMD Windows App Live Screenshots (English)

| Live Avatar (`Vidu S3 / Realita H3`) | Live Try-On (`WearAct-480p` · Real AMD 8060S Output) |
| :---: | :---: |
| <img src="docs/images/desktop-amd-avatar-en.png" alt="LocAvatar AMD Windows App - Live Avatar (EN)" width="440" /> | <img src="docs/images/desktop-amd-tryon-en.png" alt="LocAvatar AMD Windows App - Live Try-On WearAct (EN)" width="440" /> |
| **Live Swap (`Loxi-Edit` · Real AMD 8060S Output)** | **Model Management & AMD GPU Detection (`Settings → Models`)** |
| <img src="docs/images/desktop-amd-swap-en.png" alt="LocAvatar AMD Windows App - Live Swap Loxi-Edit (EN)" width="440" /> | <img src="docs/images/desktop-amd-models-en.png" alt="LocAvatar AMD Windows App - Model Management (EN)" width="440" /> |

<details>
<summary><strong>View Chinese UI Screenshots (AMD Windows 桌面应用中文实测界面)</strong></summary>

| 实时数字人（`Vidu S3 / Realita H3`） | 实时换衣（`WearAct-480p` · AMD 8060S 实测生成） |
| :---: | :---: |
| <img src="docs/images/desktop-amd-avatar-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时数字人（中文）" width="440" /> | <img src="docs/images/desktop-amd-tryon-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时换衣（中文）" width="440" /> |
| **实时换人（`Loxi-Edit` · AMD 8060S 实测生成）** | **模型管理与 AMD 显卡架构检测（`设置 → 模型管理`）** |
| <img src="docs/images/desktop-amd-swap-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时换人（中文）" width="440" /> | <img src="docs/images/desktop-amd-models-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 模型管理（中文）" width="440" /> |

</details>

#### Supported AMD Hardware & Compatibility Matrix

| Architecture | Representative GPUs | VRAM / Unified Memory | Startup Status & Recommended Models |
| --- | --- | --- | --- |
| **`gfx1151`** (RDNA 3.5) | Ryzen AI Max (`Radeon 8060S / 8050S`) | ≥ 16 GB GPU Pool (32–96 GB recommended) | **Supported** — All 4 models (`Vidu S3`, `Realita H3`, `WearAct-480p`, `Loxi-Edit`) |
| **`gfx1100`** (RDNA 3) | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7900 GRE (16 GB), PRO W7900 / W7800 | 16–48 GB | **Supported** — All 4 models |
| **`gfx1101`** (RDNA 3) | RX 7800 XT (16 GB), PRO W7700 (16 GB), RX 7700 XT (12 GB) | 12–16 GB | 16 GB: **Supported** · 12 GB: **Limited VRAM warning** (`Loxi-Edit` / `WearAct` recommended) |
| **`gfx1102`** (RDNA 3) | RX 7600 XT (16 GB), RX 7600 (8 GB) | 8–16 GB | 16 GB: **Supported** · 8 GB: **Limited VRAM warning** (`Loxi-Edit` ~8.2 GiB fits; S3/H3 may OOM) |
| **`gfx1030` / `gfx12xx` / Non-AMD** | RX 6000 (RDNA 2), RX 9000 (RDNA 4), NVIDIA / Intel | — | **Unsupported warning** shown at startup (RDNA 2 lacks WMMA; RDNA 4 needs ROCm 6.4+; NVIDIA uses CUDA edition) |

#### How to Install & Use (AMD Windows `v1.0.0`)

1. **Install the Driver**: Ensure Windows 10/11 (x64) has an up-to-date **AMD Software: Adrenalin Edition** driver installed. No ROCm SDK, Python, or FFmpeg installation is required.
2. **Run the Installer**: Download and double-click [`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe) (unsigned direct build — if Windows SmartScreen prompts, click **More info → Run anyway** after verifying SHA-256). Install finishes in `%LOCALAPPDATA%\LocAvatar AMD` without modifying system `PATH`.
3. **Download or Link Models**: Launch **LocAvatar AMD** from the Start Menu. First-time users can download required core weights from the startup screen or **Settings → Models** (resumable SHA-256 verified), or click **Later** and point **Settings → Models** to existing local folders.
4. **Use All 4 Local Workspaces**: Switch between **Vidu S3 / Realita H3** in **Live Avatar**, test the built-in **Studio Dance (`dance_01`)** preset in **Live Try-On (`WearAct-480p`)**, and test **Higgsfield · Urban Style Walk (`05_fashion_walk`)** in **Live Swap (`Loxi-Edit`)**.

<details>
<summary><strong>Build the AMD Windows NSIS Installer from Source (PowerShell)</strong></summary>

```powershell
# Builds all 4 multi-arch RDNA 3/3.5 engines (gfx1100;gfx1101;gfx1102;gfx1151),
# stages minimal ROCm 6.2 DLLs + Tensile kernels + static FFmpeg/FFprobe + VC++ DLLs,
# and produces apps\desktop\src-tauri\target\release\bundle\nsis\LocAvatar AMD_1.0.0_x64-setup.exe
.\scripts\build-windows-amd-desktop.ps1 -BundleNsis
```

For full Windows NSIS packaging notes, see [AGENTS.md](AGENTS.md).

</details>

### macOS Apple Silicon Desktop App (`v1.0.0` · Zero-Homebrew Swift MLX DMG)

On **macOS 14+ (Apple Silicon M-series)**, **LocAvatar (`LocAvatar_1.0.0_aarch64.dmg`, `87 MiB`)** runs all 4 core video models **100% natively in Swift + `mlx-swift` Metal** — with **zero Python, zero PyTorch, zero CUDA, and zero Homebrew dependencies** inside the app bundle:

- **Self-Contained Zero-Homebrew Bundle**: Ships a single 35 MB pure Swift MLX binary (`locavatar-mlx`) + 2.8 MB Metal shader library (`mlx.metallib`) + bundled static arm64 `ffmpeg`/`ffprobe` covering **Vidu S3 Avatar Mini**, **SenseNova-Realita V1.0 H3**, **WearAct-480p**, **Loxi-Edit**, and **NanoVSR 2×/4×**, paired with in-process Rust ONNX **MOSS-TTS Nano 100M**, **SenseVoice-Small INT8 ASR**, and **Silero VAD**.
- **Built-in Default Examples Ready Out of the Box**: Includes the default talking avatar portrait (**Vidu S3** & **Realita H3** live switcher), **WearAct-480p (`dance_01` · Studio Dance Top)**, and **Loxi-Edit (Higgsfield `05_fashion_walk` · Urban Style Walk)** presets so every workspace can be verified immediately.
- **24 GB Unified Memory Friendly**: Uses MLX affine INT4/INT8 (`g64`) weights, AdaLN folding (Vidu-S3), on-demand `token_refiner` offload + INT8/INT4 quantized GPU KV cache (Realita H3), and automatic GPU worker handoff between Live Avatar, Try-On, and Swap.

### Download & Install (`v1.0.0`)

| Package | Architecture & OS | Size | Download |
| --- | --- | ---: | --- |
| **LocAvatar macOS Installer (`.dmg`)** | Apple Silicon (`arm64`) · macOS 14+ · Zero Python & Zero Homebrew | `87 MiB` | [LocAvatar_1.0.0_aarch64.dmg](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg.sha256) |

1. Download [`LocAvatar_1.0.0_aarch64.dmg`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) from Release [`v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0), open the disk image, and drag **`LocAvatar.app`** into **`Applications`**.
2. Because this direct GitHub release build is not Apple-notarized yet, if macOS Gatekeeper warns on first launch, clear the quarantine flag once:
   ```bash
   xattr -cr /Applications/LocAvatar.app
   open /Applications/LocAvatar.app
   ```
3. Open **Settings → Models** inside `LocAvatar.app` to download our pre-quantized Apple Silicon MLX packs directly from Hugging Face (SHA-256 verified, resumable) or point to an existing local MLX directory (recommended: **24 GB+ Unified Memory**; 16 GB works with Vidu-S3 Q4 at `288×480` and WearAct-480p INT4):
   - **Vidu S3 Avatar Mini MLX (`21.35 GB`)**: [`locraftapp/vidu-s3-avatar-mini-mlx`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-mlx)
   - **SenseNova-Realita H3 MLX (`35.60 GB`)**: [`locraftapp/h3-realtime-mlx`](https://huggingface.co/locraftapp/h3-realtime-mlx)
   - **WearAct-480p MLX (`4.34 GB`)**: [`locraftapp/wearact-480p-mlx`](https://huggingface.co/locraftapp/wearact-480p-mlx)
   - **Loxi-Edit MLX (`3.19 GB`)**: [`locraftapp/loxi-edit-mlx`](https://huggingface.co/locraftapp/loxi-edit-mlx)

### macOS Apple Silicon App Live Screenshots (English)

| Live Avatar (`Vidu S3 / Realita H3` · Swift MLX) | Live Try-On (`WearAct-480p` · Real M5 Pro Output) |
| :---: | :---: |
| <img src="docs/images/desktop-macos-avatar-en.png" alt="LocAvatar macOS App - Live Avatar (EN)" width="440" /> | <img src="docs/images/desktop-macos-tryon-en.png" alt="LocAvatar macOS App - Live Try-On WearAct (EN)" width="440" /> |
| **Live Swap (`Loxi-Edit` · Real M5 Pro Output)** | **Model Management (`Settings → Models` · 18/18 Ready)** |
| <img src="docs/images/desktop-macos-swap-en.png" alt="LocAvatar macOS App - Live Swap Loxi-Edit (EN)" width="440" /> | <img src="docs/images/desktop-macos-models-en.png" alt="LocAvatar macOS App - Model Management (EN)" width="440" /> |

<details>
<summary><strong>View Chinese UI Screenshots (macOS Apple Silicon 桌面应用中文实测界面)</strong></summary>

| 实时数字人（`Vidu S3 / Realita H3` · Swift MLX） | 实时换衣（`WearAct-480p` · Apple M5 Pro 实测生成） |
| :---: | :---: |
| <img src="docs/images/desktop-macos-avatar-zh.png" alt="LocAvatar macOS 桌面应用 - 实时数字人（中文）" width="440" /> | <img src="docs/images/desktop-macos-tryon-zh.png" alt="LocAvatar macOS 桌面应用 - 实时换衣（中文）" width="440" /> |
| **实时换人（`Loxi-Edit` · Apple M5 Pro 实测生成）** | **模型管理（`设置 → 模型管理` · 18/18 已就绪）** |
| <img src="docs/images/desktop-macos-swap-zh.png" alt="LocAvatar macOS 桌面应用 - 实时换人（中文）" width="440" /> | <img src="docs/images/desktop-macos-models-zh.png" alt="LocAvatar macOS 桌面应用 - 模型管理（中文）" width="440" /> |

</details>

### Apple M5 Pro (24 GB Unified Memory) Pure Swift MLX Live Verification

All 4 core models verified end-to-end inside `LocAvatar.app` with **zero Python and zero Homebrew** (`otool -L` on `locavatar-desktop`, `locavatar-mlx`, `ffmpeg`, and `ffprobe` links only macOS system frameworks):

| Feature / Model | Quantization & Stack | Output Resolution | Measured Speed | Peak Unified Memory |
| --- | --- | --- | ---: | ---: |
| **Live Avatar · Vidu S3** | Swift MLX Q4 Folded + LightVAE + 2× NanoVSR | `288×512` live / `576×960` (`2×`) | **2.63 fps** live (`2.39 fps` `2×`) | **11.38 GiB** |
| **Live Avatar · Realita H3** | Swift MLX Q4 DiT + Qwen3-VL 32B Q4 + FAST8 + INT8 KV | `288×512` live / `576×960` (`2×`) | **1.43 fps** live (`0.81 fps` `2×`) | **19.52 GiB** |
| **Live Try-On · WearAct-480p** | Swift MLX INT4 (`g64`, `3.50 GiB`) + LightVAE 64-ch | `480×832` (`dance_01`) | **1.43 fps** steady (`1.13 fps` e2e) | **8.67 GiB** |
| **Live Swap · Loxi-Edit** | Swift MLX INT8 (`g64`) + LightVAE 24-ch + CAS `0.38` | `384×672 → 480×832` (`05_fashion_walk`) | **1.33 fps** steady (`0.97 fps` e2e) | **14.15 GiB** |

<details>
<summary><strong>Quick Start — Build macOS App & DMG from Source (Pure Swift MLX)</strong></summary>

```bash
# Dev build requires: Apple Silicon Mac (macOS 14+), Swift 6+, Rust, Node.js 20+
# Automatically fetches static arm64 ffmpeg/ffprobe, verifies zero Homebrew linkage,
# and packages LocAvatar.app + LocAvatar_1.0.0_aarch64.dmg (+ .sha256):
./scripts/build-macos-mlx-desktop.sh
open apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app
```

See [docs/MACOS_MLX.md](docs/MACOS_MLX.md) for Swift MLX CLI usage, offline weight quantization (`wearact_convert_mlx`, `loxi_convert_mlx`), and full M5 Pro benchmarks.

</details>

---

## Performance

### 1. Three-Engine Head-to-Head on RTX 5090 (`480×640` → `960×1280`, 2× NanoVSR)

Measured across the 6 dialogue turns of the showcase above (`locavatar-char-01`, 24 fps = real time):

| Engine | Quantization & Decoder Stack | `480×2` Throughput | `480` 1× Base | TTFF | Peak VRAM | Mode |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Vidu S3** | Avatar Mini INT4 · MXFP8 dual-resident + Sage + 2× NanoVSR | **29.7 fps** (`34.2 fps` CLI) | **33.1+ fps** | 2.30 s | 30.4 GiB (`18.1 GiB` CLI) | Streaming (`--live-worker`) |
| **SenseNova-Realita H3** | SVDQuant-r32 NVFP4 (W4A4 TC) + **Sol-H3 24L VAE** + 2× NanoVSR | **21.1 fps** | **29.0 fps** (steady **29.5**) | **1.25 s** | **24.3 GiB** | Causal 17f Streaming |
| **Original H3 (Pi-H3 2-step)** | Ref2VA NVFP4 + Pi-H3 1.5 2-step DWD + Sol-H3 24L + 2× NanoVSR | 10.5 fps | 12.1 fps | Full-clip | **22.2 GiB** | Non-causal Full-clip |

### 2. SenseNova-Realita H3 Video VAE Comparison on RTX 5090 (6 Official Cases Mean, 5 s / 124 f)

Strictly controlled A/B (same SVDQuant-r32 NVFP4 DiT, 4-bit Qwen3-VL-32B, seed & driving audio — swapping only the Video VAE):

| Short Side | Video VAE | 5 s Time | End-to-End / Steady FPS | VAE Decode | Peak VRAM (Mean) | Sharpness (Lap / Ten) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **384** | FAST8 (8L, CAS 0.42) | 4.41 s | 28.14 / **28.68 fps** | 0.71 s | 23.54 GiB | 637.7 / 581 |
| **384** | **Sol-H3 (24L non-causal, CAS 0.25)** | **4.60 s** | **26.95 / 27.56 fps** | **1.31 s** | 26.33 GiB | **747.5 / 689** |
| **384** | Full 36L (FP8+Sage, CAS 0.28) | 5.23 s | 23.70 / 24.16 fps | 2.89 s | 24.67 GiB | 821.0 / 639 |
| **480** | FAST8 (8L, CAS 0.42) | 5.45 s | 22.78 / **23.47 fps** | 1.21 s | 24.59 GiB | 514.2 / 462 |
| **480** | **Sol-H3 (24L non-causal, CAS 0.25)** | **5.87 s** | **21.14 / 21.71 fps** | **2.28 s** | 27.07 GiB | **629.3 / 569** |
| **480** | Full 36L (FP8+Sage, CAS 0.28) | 6.60 s | 18.78 / 19.22 fps | 4.47 s | 24.90 GiB | 650.7 / 527 |
| **512** | FAST8 (8L, CAS 0.42) | 6.20 s | 20.02 / 20.56 fps | 1.75 s | 25.37 GiB | 532.8 / 472 |
| **512** | **Sol-H3 (24L non-causal, CAS 0.25)** | **6.61 s** | **18.77 / 19.21 fps** | **2.63 s** | 28.09 GiB | **650.3 / 578** |
| **512** | Full 36L (FP8+Sage, CAS 0.28) | 8.11 s | 15.29 / 15.57 fps | 6.31 s | 25.93 GiB | 687.8 / 541 |

### 3. RTX 4090 (`sm_89`, 22.5 GiB) Full Official Benchmark Summary (648 / 648 OOM-Free)

Measured on a single **NVIDIA GeForce RTX 4090** (`sm_89`, 23,028 MiB) across all **18 official test cases × 12 sizes = 648 videos** (5 s clips, 0 OOM) plus the 6-case `384/480/512` VAE A/B and `locavatar-char-01` live showcase:

| Size | Vidu S3 (`216/216` Mean) | Realita H3 FAST8 (`216/216` Mean) | Orig H3 + Pi-H3 2-step DWD (`216/216` Mean) |
| --- | ---: | ---: | ---: |
| **`288`** / **`288+2x`** | **26.68** / **24.29 fps** (`17.1 GiB`) | steady **18.64** / ~16.5 fps (`19.1 GiB`) | **24.54** / **21.20 fps** (`14.8 GiB`) |
| **`384`** / **`384+2x`** | **16.61** / **14.83 fps** (`17.9 GiB`) | **12.23** / **10.70 fps** (`19.8 GiB`) | **15.09** / **12.83 fps** (`17.0 GiB`) |
| **`480`** / **`480+2x`** | 10.38 / 9.03 fps (`14.2–15.7 GiB`) | **11.29** / **9.36 fps** (`20.8 GiB`) | 9.40 / 8.02 fps (`19.0 GiB`) |
| **`512`** / **`512+2x`** | 9.43 / 8.05 fps (`14.7–16.4 GiB`) | **10.09** / **8.32 fps** (`21.5 GiB`) | 8.09 / 6.92 fps (`18.9 GiB`) |
| **`544`** / **`640`** / **`768`** | **8.18** / 5.69 / 3.82 fps (`15.2–17.0 GiB`) | steady **8.86** / **6.26** / **4.35 fps** (`22.4 GiB`) | 7.01 / 4.46 / 3.04 fps (`17.2–18.7 GiB`) |

- **RTX 4090 `locavatar-char-01` Live Showcase**:
  - `288×2` (`576×768`): Vidu S3 **24.57 fps** pure streaming (`18.69 fps` w/ raw RGB disk capture, TTFF `2.6–4.9s`, `21.5 GiB`); Realita H3 (Sol-24L) **21.5 fps** 1× steady / **12.82 fps** 2× (TTFF **1.99 s**, `20.0 GiB`).
  - `384×2` (`768×1024`): Vidu S3 **15.63 fps** pure streaming (`12.37 fps` w/ raw RGB disk capture, TTFF `4.2–6.5s`, `22.5 GiB`); Realita H3 (Sol-24L) **16.8 fps** 1× steady / **8.86 fps** 2× (TTFF **2.34 s**, `21.9 GiB`).
- **RTX 4090 Sol-H3 (24L) vs Full 36L VAE** (6 official cases mean): Sol-24L speeds up VAE decoding **2.03×–2.50×** (`384`: `2.78 s` vs `5.64 s`, `480`: `4.35 s` vs `9.06 s`, `512`: `4.65 s` vs `11.63 s`) with higher Tenengrad sharpness (`638/606/599` vs `580/571/563`).
- **24 GB `--cache-backbone-bf16` Note**: On 24 GB GPUs (RTX 4090), **do not pass `--cache-backbone-bf16`** in `--live-worker` (14 GiB BF16 Backbone + 9.5 GiB INT8 Refiner > 23.5 GiB causes Unified Memory PCIe thrashing and halves FPS: `288×2` `24.57 → 13.61 fps`, `384×2` `15.63 → 8.88 fps`) or at `>=480` in batch/CLI (OOM); use compact `--sage-attention all` instead (~15 GiB total). Never pass `--cache-refiner-bf16` (~19 GiB) on 24 GB cards. See [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md) & [docs/VIDU_S3.md](docs/VIDU_S3.md).
- **Vidu S3 Low-Resolution Stability (`<= 480`)**: Because Vidu S3's Backbone runs at half the `--avatar-size` (`144`/`192`/`240` short side for `288`/`384`/`480`, far below its `384`/`512` Backbone training area), low sizes may exhibit background wobble or Chunk-7 (`f=73`) background drift (identical to the official PyTorch Vidu-S3 reference). Live idle loops now use a single-seed 3.0 s `pingpong` cycle to eliminate cross-seed idle jumps; for `<= 480` real-time stability prefer **SenseNova-Realita H3**, and use **Vidu S3** at `>= 640 / 768` for rock-solid backgrounds.

### 4. Vidu S3 Resolution Scaling & Multi-GPU Highlights

| GPU & Engine | Base → Output Resolution | Warm Throughput | Notes |
| --- | --- | ---: | --- |
| **RTX 5090 · Vidu S3** | `384×640` → **`768×1280`** (2×) | **40.66 fps** (`1.69× RT`) | MXFP8 + Sage + NanoVSR (`42.19 fps` w/ `VIDU_FAST_CUDNN=1`) |
| **RTX 5090 · Vidu S3** | `480×800` → **`960×1600`** (2×) | **26.99 fps** (`1.12× RT`) | Base `33.09 fps`; `512×864` 2×: `22.90 fps` |
| **RTX 4090 · Vidu S3** | `288×384` → **`576×768`** (2×) | **24.57 fps** (`1.02× RT`) | Compact INT4/INT8 `--live-worker` + Sage (`24.29 fps` 18-case batch mean) |
| **RTX 4090 · Realita H3** | `288×384` (causal streaming) | **21.5 fps** (`Sol-24L`) / **18.6 fps** (`288×512`) | SM89 W4A8 INT8/FP8 TC + 3-tier pinned RAM async DMA (**3.65×** under overflow) |
| **4× RTX 2080 Ti · Vidu S3** | `288×480` → **`576×960`** (2×) | **16.17 fps** | `--pipeline` 4-GPU concurrent mode |

- **Speech Pipeline (RTX 5090)**: **ASR** (`SenseVoice-Small-INT8`, CPU 4t) **71.4 ms** for 4.8 s audio (~67× RT); **TTS** (`MOSS-TTS-Nano-100M`, CUDA) **~4.5× RT** native 48 kHz stereo.
- Full benchmark methodology & reproducibility: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md).

---

## Real-Time Pipeline

```mermaid
flowchart LR
    Browser["Browser Mic & Web UI"] -->|WebRTC / WebSocket| Bridge["Python Media Bridge"]
    Bridge --> VAD["Silero VAD (0.4s Endpoint)"]
    VAD --> ASR["SenseVoice-Small-INT8 (ASR)"]
    ASR --> LLM["Built-in / OpenAI-Compatible LLM"]
    LLM --> TTS["MOSS-TTS-Nano-100M (48kHz CUDA)"]
    TTS -->|Driving Audio| Engine{"Dual Video Engine"}
    Engine -->|Vidu S3| S3["vidu_generate --live-worker (0.5s Windows)"]
    Engine -->|Realita H3| H3["h3_stream_daemon (17f Causal KV-Cache)"]
    S3 --> SR["NanoVSR 2x GPU Super-Resolution"]
    H3 --> SR
    SR -->|RGB24 + 48kHz PCM| Bridge
    Bridge -->|Crossfade & Barge-In| Browser
```

- **Instant Barge-In & Cooperative Cancellation**: Speaking mid-reply cancels the active generation at the next streaming window boundary with seamless idle crossfade.
- **Fast Voice & Engine Switching**: Switching TTS voices keeps the video worker resident in VRAM; switching between **Vidu S3** and **SenseNova-Realita H3** is supported directly from the Web UI when both engines are built.

---

## Quick Start

Detailed installation, build, CLI flags, multi-GPU, and RTX 4090 sync guides live in dedicated docs so this README stays concise:

- **Vidu S3 Complete Guide**: [docs/VIDU_S3.md](docs/VIDU_S3.md) · [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md)
- **SenseNova-Realita (H3) Complete Guide**: [docs/H3_REALITA.md](docs/H3_REALITA.md) · [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md)
- **WearAct-480p Real-Time Virtual Try-On Guide**: [engines/nvidia/wearact/README.md](engines/nvidia/wearact/README.md) · [HF `locraftapp/wearact-480p-fp8`](https://huggingface.co/locraftapp/wearact-480p-fp8)

<details>
<summary><strong>Quick Start — Vidu S3 (Download, Build &amp; Run)</strong></summary>

```bash
# 1. Download Vidu S3 + shared ASR/TTS/VAD bundle
huggingface-cli download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4

# 2. Build (set cuda_arch=89 for RTX 4090, 120 for RTX 5090)
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
torch_root=$(.venv/bin/python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cmake -S . -B build-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=OFF \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$torch_root/../nvidia/cudnn"
cmake --build build-sm120 --target vidu_generate vidu_validate -j "$(nproc)"

# 3. Run 5s CLI generation (768x1280 @ 40.66 fps on RTX 5090)
build-sm120/bin/vidu_generate \
  --model-root models/avatar-mini-int4 --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration --seed 42 \
  --weight-cache runs/weight-cache --cache-backbone-mxfp8 --cache-refiner-mxfp8 --sage-attention all \
  --nanovsr models/avatar-mini-int4/upscale_models/nanovsr_644k_x4.safetensors --upscale 2 \
  --output output.mp4
```

See [docs/VIDU_S3.md](docs/VIDU_S3.md) for RTX 4090, Blackwell NVFP4, and multi-GPU options.

</details>

<details>
<summary><strong>Quick Start — SenseNova-Realita V1.0 H3 (Download, Build &amp; Run)</strong></summary>

```bash
# 1. Download H3 Realtime bundle (SenseNova-Realita V1.0 + Original H3 Pi2 DWD; skips legacy 25.3 GiB INT8 Qwen3-VL)
huggingface-cli download locraftapp/h3-realtime \
  --local-dir models/h3-realtime \
  --exclude "text_encoders/*int8_convrot*"

# 2. Build standalone H3 engine (no LibTorch required; cuda_arch=89 for RTX 4090, 120 for RTX 5090)
cmake -S . -B build-sm120-h3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_BUILD_VIDU_S3=OFF -DLOCAVATAR_BUILD_H3=ON -DLOCAVATAR_BUILD_TESTS=OFF
cmake --build build-sm120-h3 --target h3_stream_daemon h3_generate h3_decode -j "$(nproc)"

# 3. Run streaming RefA2V (pick --vae fast8 for max FPS or --vae sol24 for 24L 36L-class sharpness)
.venv/bin/python engines/nvidia/h3/scripts/h3_run.py \
  --models models/h3-realtime --mode streaming --variant nvfp4-auto \
  --vae sol24 --force-vae --schedule euler --sampler renoise --steps 4 --video-shift 5.0 \
  --image assets/demo/avatar_example_image.png --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> Fixed tripod close-up portrait speaking naturally to the camera, no subtitles." \
  --width 480 --height 640 --frames 124 --out runs/h3-stream
```

See [docs/H3_REALITA.md](docs/H3_REALITA.md) for RefA2VA, offline quantization, and RTX 4090 settings.

</details>

<details>
<summary><strong>Quick Start — Interactive Web Voice Demo (Both Engines)</strong></summary>

```bash
# Install web bridge deps & build frontend (Node.js 22+)
.venv/bin/python -m pip install -r apps/web/server/vidu_live_requirements.txt
(cd apps/web && npm ci && npm run build)

# Launch with Vidu S3:
ENGINE="$PWD/build-sm120/bin/vidu_generate" MODELS="$PWD/models/avatar-mini-int4" VENV="$PWD/.venv" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894 --weight-cache runs/weight-cache

# Or launch with SenseNova-Realita H3 (switchable in UI when both binaries & models are present):
ENGINE="$PWD/build-sm120-h3/bin/h3_stream_daemon" \
H3_MODELS="$PWD/models/h3-realtime" \
MODELS="$PWD/models/avatar-mini-int4" VENV="$PWD/.venv" \
  apps/web/run-h3-demo.sh --host 0.0.0.0 --port 8894
```

</details>

<details>
<summary><strong>Quick Start — WearAct-480p Real-Time Virtual Try-On (Build, CLI &amp; Web Demo)</strong></summary>

```bash
# 1. Download pre-quantized FP8 + LightVAE pack (5.8 GiB total)
huggingface-cli download locraftapp/wearact-480p-fp8 --local-dir models/wearact-480p-fp8

# 2. Build standalone pure C++20/CUDA 12.8 engine (zero Python, zero LibTorch; arch=89 for 4090, 120 for 5090)
cudnn_root=$(.venv/bin/python -c 'import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])')
cmake -S engines/nvidia/wearact/native -B build-wearact-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build build-wearact-sm120 --target wearact_native -j "$(nproc)"

# 3. Encode a try-on prompt once (requires Wan2.2-TI2V-5B UMT5-XXL tokenizer & weights)
.venv/bin/python engines/nvidia/wearact/encode_prompt.py \
  --base-dir models/Wan2.2-TI2V-5B \
  --prompt "Replace the person's top with the jacket in [image1], preserving face, pose, and background." \
  --out runs/wearact_cond.safetensors

# 4. Run 35.5 FPS streaming try-on CLI (480x832, 10.69 GiB VRAM on RTX 5090)
LD_LIBRARY_PATH="$cudnn_root/lib:$LD_LIBRARY_PATH" \
./build-wearact-sm120/bin/wearact_native \
  --dit models/wearact-480p-fp8/wearact-480p-fp8-e4m3.safetensors \
  --vae-enc models/wearact-480p-fp8/wan22_vae_encoder_bf16.safetensors \
  --vae-dec models/wearact-480p-fp8/lightvae_wan22_64ch_decoder.safetensors \
  --cond runs/wearact_cond.safetensors \
  --input-video input.mp4 --ref-image garment.png --out-mp4 output.mp4

# 5. Launch the interactive Live Try-On Web Demo (open http://127.0.0.1:8894/?mode=tryon)
(cd apps/web && npm ci && npm run build)
WEARACT_FP8_DIR="$PWD/models/wearact-480p-fp8" \
WEARACT_BASE_DIR="$PWD/models/Wan2.2-TI2V-5B" \
PORT=8894 apps/web/run-wearact-demo.sh
```

See [engines/nvidia/wearact/README.md](engines/nvidia/wearact/README.md) for FP8 re-quantization (`export_fp8.py`) and PyTorch/Triton parity tools.

</details>

---

## Platform Support

| Platform | Backend | Status |
| --- | --- | --- |
| **Linux** | NVIDIA CUDA (`sm_75` / `sm_89` / `sm_120`) | **Supported** (Vidu S3 + SenseNova-Realita H3 + WearAct-480p + Loxi-Edit, CLI, Web Demo & Multi-GPU) |
| **Windows (NVIDIA)** | NVIDIA CUDA (`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_120a`) | **Supported (`v1.0.1` App)** — Zero-Python NSIS installer ([`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) + CUDA 12.8 runtime packs, native RTX 50 Blackwell & Live Try-On Streaming) running Vidu S3, Realita H3, WearAct-480p, Loxi-Edit, and NanoVSR locally; see [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md) |
| **Windows (AMD)** | AMD ROCm / HIP (`gfx1100` / `gfx1101` / `gfx1102` / `gfx1151`) | **Supported (`v1.0.0` App)** — All-in-one zero-Python NSIS installer (`LocAvatar.AMD_1.0.0_x64-setup.exe`) with bundled minimal ROCm 6.2 + RDNA 3/3.5 kernels running all 4 models locally; see [AGENTS.md](AGENTS.md) |
| **macOS** | Apple Silicon (Pure Swift MLX · Zero Python & Zero Homebrew) | **Supported (`v1.0.0` App)** — Self-contained `LocAvatar_1.0.0_aarch64.dmg` with unified Swift MLX binary `locavatar-mlx` for Vidu S3, SenseNova-Realita H3, WearAct-480p, Loxi-Edit, and NanoVSR; see [docs/MACOS_MLX.md](docs/MACOS_MLX.md) |

---

## Documentation

- [docs/JOI_AVATAR.md](docs/JOI_AVATAR.md) — Joi C1-Avatar Turbo 540p real-time & pure C++20/CUDA 720p ReCaVSR-5B FP8 build, CLI, and Web Demo guide
- [docs/VIDU_S3.md](docs/VIDU_S3.md) — Vidu S3 download, build, CLI, multi-GPU, and Web Demo guide
- [docs/H3_REALITA.md](docs/H3_REALITA.md) — SenseNova-Realita V1.0 (H3) build, Sol-24L/FAST8 VAE, CLI, and Web Demo guide
- [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md) — RTX 4090 (`sm_89`, 24 GB) sync, 3-tier DMA, and 18-case benchmark suite
- [docs/windows-nvidia-engine.md](docs/windows-nvidia-engine.md) · [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md) · [AGENTS.md](AGENTS.md) — Windows x64 NVIDIA (`v1.0.1` · CUDA 12.8) / AMD (`v1.0.0`) native builds, desktop runtime, and NSIS packaging guides
- [docs/MACOS_MLX.md](docs/MACOS_MLX.md) — macOS Apple Silicon pure Swift MLX engines, `v1.0.0` zero-Homebrew DMG, and M5 Pro benchmarks
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md)

---

## Upstream Models & References

LocAvatar builds on and draws inspiration from the following open-source models, inference engines, and quantization works:

| Category | Project / Model | Role in LocAvatar |
| --- | --- | --- |
| **Video Avatar Models** | [Joi C1-Avatar Turbo](https://github.com/Tencent/Joi-C1-Avatar) ([HF](https://huggingface.co/tencent/Joi-C1-Avatar)) | 44L pruned H3 W4A8 ConvRot + TAEH3 + ReCaVSR-5B 720p (`locraftapp/joi-c1-avatar-turbo`, pure C++/CUDA FP8) |
| | [Vidu S3](https://github.com/shengshu-ai/Vidu-S3) ([HF](https://huggingface.co/GensPI/Vidu-S3)) | 2-stage Avatar Mini backbone + Refiner + LightVAE (`locraftapp/vidu-s3-avatar-mini-int4`) |
| | [SenseNova-Realita V1.0](https://github.com/OpenSenseNova/SenseNova-Realita) ([HF](https://huggingface.co/sensenova/SenseNova-Realita-V1.0)) | 4-step causal streaming H3 avatar DiT (`locraftapp/h3-realtime`) |
| | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) & [Pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3) | Base H3 architecture, 36L Video/Audio VAEs, and 2-step DWD adapter |
| **Character swap** | [Loxi-Edit](https://github.com/Soul-AILab/Loxi-Edit) · [HF](https://huggingface.co/Soul-AILab/Loxi-Edit) · [LightVAE](https://huggingface.co/lightx2v/Autoencoders) | Dual-stage FP8 video editing and 24-channel VAE (`locraftapp/loxi-edit-fp8`) |
| **Virtual Try-On** | [WearAct-480p](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct) ([HF](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p)) | 5B causal TokenCat streaming video try-on DiT (`locraftapp/wearact-480p-fp8`, pure C++/CUDA FP8 + 64-ch LightVAE) |
| **Fast Video VAEs** | [Sol-H3-VAE (24L)](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) | 24-layer non-causal shifted-window H3 video decoder (`--vae sol24`) |
| | [FastH3 (8L)](https://huggingface.co/locraftapp/h3-realtime) & [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 8-layer streaming H3 decoder (`--vae fast8`) and Vidu S3 image encoder |
| **Text & Speech Stack** | [Qwen3-VL-32B](https://huggingface.co/Qwen) & [T5Gemma-9B](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) | Multimodal & text condition encoders (4-bit NVFP4 / INT4) |
| | [MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) | Local 48 kHz streaming TTS & zero-shot voice cloning |
| | [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) · [Silero VAD](https://github.com/snakers4/silero-vad) · [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h) | Local bilingual ASR, voice activity detection, and speech features |
| **Super-Resolution** | [NanoVSR](https://github.com/filippawlicki/nanovsr) | Real-time 2× / 4× GPU video super-resolution |
| **Kernels & Quantization** | [CUTLASS](https://github.com/NVIDIA/cutlass) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [SageAttention](https://github.com/thu-ml/SageAttention) | Blackwell NVFP4/MXFP8/FP8/INT8 Tensor Cores & quantized attention |
| | [SVDQuant](https://github.com/mit-han-lab/nunchaku) · [MiniMini-H3-Ref2VA](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) | Low-rank rank-32 NVFP4/W4A8 quantization & 3-tier async DMA design |

---

## License

LocAvatar clearly separates **LocAvatar's engine & application software license** from **third-party pretrained model weight licenses**:

### 1. LocAvatar Engine & Application Software (`BUSL-1.1`)

All LocAvatar-authored code in this repository — including the native NVIDIA CUDA (`engines/nvidia/*`), AMD ROCm/HIP (`engines/amd/*`), Apple Silicon Swift MLX (`engines/swift-mlx/*`), desktop app (`apps/desktop`), web demo (`apps/web`), and build tooling — is licensed by **VatarStudio LLC** under the **[Business Source License 1.1 (`BUSL-1.1`)](LICENSE)** (converting to **Apache-2.0** 4 years after each release; `2030-12-25` for this release).

- **Free for personal, academic, evaluation, and small commercial products (`Total Finances < USD $1,000,000`)**: Individuals and entities under USD $1,000,000 in trailing 12-month gross revenue, cumulative funding, and annual operating budget may embed LocAvatar engines inside their own end-user applications in production (including on rented cloud GPUs) at no charge, with a 60-day growth grace period.
- **Commercial License Required**: Organizations with `Total Finances >= USD $1,000,000`, white-label/managed hosting for `>= $1M` entities, or any standalone general-purpose hosted model inference API / managed compute service require a commercial license from **VatarStudio LLC**.
- See **[COMMERCIAL.md](COMMERCIAL.md)** or contact **[business@locraft.app](mailto:business@locraft.app)** for commercial and enterprise licensing.

### 2. Third-Party Pretrained Model Weights & Vendored Libraries

LocAvatar's `BUSL-1.1` license applies **solely to LocAvatar's software** and grants no rights to third-party model weights or vendored libraries, which remain governed by their respective upstream licenses:

| Component / Model Weights | License | Notes & Territorial Scope |
| --- | --- | --- |
| **Loxi-Edit**, Wan2.1 VAE, LightVAE (24-ch) | **Apache-2.0** | Worldwide commercial use; completely independent of Vidu S3 ([notice](engines/nvidia/loxi-edit/THIRD_PARTY_NOTICES.md)) |
| **WearAct-480p**, Wan2.2-TI2V-5B, LightVAE (64-ch) | **Apache-2.0** | Worldwide commercial use; completely independent of Vidu S3 ([notice](engines/nvidia/wearact/THIRD_PARTY_NOTICES.md)) |
| **SenseNova-Realita V1.0**, MiniMax-H3, Pi-H3, Sol-H3-VAE, FastH3 | [MiniMax H3 Community License](licenses/MINIMAX-H3-LICENSE) | Upstream Realita / Sol-H3 code is Apache-2.0; weights exclude EU/UK/US/KR unless separately licensed by MiniMax |
| **Vidu S3 Avatar Mini** weights & upstream materials | [Vidu S3 Community License](licenses/VIDU-S3-LICENSE) | *"This product is based on Vidu S3."* Weights & Vidu S3 upstream materials exclude EU/UK/US/KR unless separately licensed by Shengshu |
| **Speech, Upscaling & Kernels** (`third_party/`) | MIT / BSD-3-Clause / Apache-2.0 / Gemma ToU | Qwen3-VL (Apache-2.0), NanoVSR (MIT), Silero VAD (MIT), CUTLASS & FlashAttention (BSD-3-Clause), SageAttention (Apache-2.0), nlohmann/json (MIT) |

See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete legal notices and per-component license terms.

---

## Community

| WeChat Group (微信交流群) | Discord ([`discord.gg/Y45E2aj72m`](https://discord.gg/Y45E2aj72m)) |
| :---: | :---: |
| <img src="assets/demo/locavatar%E4%BA%A4%E6%B5%81%E7%BE%A4.JPG" width="240" alt="Scan to join the LocAvatar WeChat community group" /> | <a href="https://discord.gg/Y45E2aj72m"><img src="assets/demo/discord%E4%BA%A4%E6%B5%81%E7%BE%A4.png" width="240" alt="Scan or click to join the LocAvatar Discord server" /></a><br /><a href="https://discord.gg/Y45E2aj72m"><strong>Join LocAvatar Discord →</strong></a> |
