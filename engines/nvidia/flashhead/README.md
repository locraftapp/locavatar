# SoulX-FlashHead-1.3B Lite Engine for LocAvatar

Lightweight 1.3B audio-driven talking-head engine integrated into LocAvatar alongside **Vidu S3** and **SenseNova-Realita (H3)**.

- **Architecture**: `WanModelAudioProject` (1.3B, 4-step distilled) + `AutoencoderKLLTXVideo` (`stride [8, 32, 32]`, 24 new frames / 0.96 s per chunk @ 25 fps, `512×512`) + `wav2vec2-base-960h` + optional GPU **NanoVSR 2×** super-resolution (`1024×1024`).
- **Lean Single-GPU Runtime**: Removes mandatory `xfuser`, `vllm`, `mediapipe`, `gradio`, `decord`, `xformers`, and `librosa` dependencies; supports `torch.compile`, native PyTorch SDPA / FlashAttention / SageAttention, and zero-dependency `torch._scaled_mm` FP8 GEMM (`--fp8`) on SM 89+ (RTX 4090 / RTX 5090).

## 1. Download Weights (Lite Only, ~7.4 GB)

```bash
huggingface-cli download Soul-AILab/SoulX-FlashHead-1_3B \
  --local-dir models/SoulX-FlashHead-1_3B-Lite \
  --include "Model_Lite/*" "VAE_LTX/*" "config.json" "model_index.json" "README.md"
```

`wav2vec2-base-960h` is automatically reused from `models/avatar-mini-int4/audio_encoders/vidu_s3_wav2vec2_base_960h` if Vidu S3 is installed; otherwise download `facebook/wav2vec2-base-960h` into `models/wav2vec2-base-960h` or pass `--wav2vec-dir`.

## 2. Install Minimal Dependencies

```bash
.venv/bin/python -m pip install \
  "diffusers>=0.34.0,<0.37" "transformers>=4.49,<5.0" \
  "safetensors>=0.4.5" "accelerate>=1.4.0" "einops>=0.8.0" "easydict>=1.13"
```

## 3. Standalone CLI & Benchmark

```bash
# 512x512 @ 25 fps streaming (BF16 + torch.compile)
.venv/bin/python engines/nvidia/flashhead/scripts/flashhead_run.py \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --duration 5 --mode stream \
  --out runs/flashhead-test/avatar_512.mp4

# Optional: --fp8 (native torch._scaled_mm W8A8) and/or --upscale 2 (NanoVSR 1024x1024)
.venv/bin/python engines/nvidia/flashhead/scripts/flashhead_run.py \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --duration 5 --mode stream --fp8 --upscale 2 \
  --out runs/flashhead-test/avatar_1024_fp8.mp4
```

## 4. Live Web Demo Integration

```bash
# Launch directly with SoulX-FlashHead Lite (Vidu S3 / Realita H3 remain switchable in UI):
apps/web/run-flashhead-demo.sh --host 0.0.0.0 --port 8894
```

## 5. Measured RTX 5090 Benchmarks (5 s Streaming Clips)

| Mode | Output Size | Steady FPS | TTFF | Peak VRAM (Alloc / Resv) | Cold Load / Warmup | Notes |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| **BF16 + `torch.compile`** | `512×512` (1×) | **121.31 fps** (`4.85× RT`) | **0.20 s** | **5.01 / 5.72 GiB** | 23.6 s / 127.2 s | 197.8 ms / 24f chunk (DiT 99.9 ms, VAE dec 54.2 ms, enc 15.3 ms) |
| **BF16 Eager (`--no-compile`)** | `512×512` (1×) | **88.86 fps** (`3.55× RT`) | **0.32 s** | **5.14 / 5.80 GiB** | **6.0 s / 0.5 s** | Zero compile wait; 270.1 ms / 24f chunk |
| **BF16 Eager + 2× NanoVSR** | `1024×1024` (2×) | **51.17 fps** (`2.05× RT`) | **0.54 s** | **5.58 / 6.61 GiB** | 5.5 s / 7.3 s | 469.1 ms / 24f chunk (DiT 162 ms, VAE 76 ms, NanoVSR 211 ms) |
| **`--live-worker` (24 fps pipe, Eager)** | `1024×1024` (2×) | **24.7 fps** (`1.03× RT`) | **0.74 s** | **~5.6 GiB** | 13.3 s | Full Web Demo protocol (idle + speaking + barge-in cancel verified) |

> **Visual Findings**: Realistic close-up portraits (`avatar_example_image.png`) deliver crisp facial detail, stable identity/background, and natural lip sync at 5.0–5.6 GiB VRAM. Stylized half-body anime portraits (`locavatar-char-01.jpg`) preserve identity/style cleanly but exhibit much subtler lip amplitude than Vidu S3 / SenseNova-Realita H3 (trained primarily on close-up human heads).

## Component Licenses

- **SoulX-FlashHead-1.3B DiT code & weights**: Apache-2.0 (`LICENSE.SoulX-FlashHead`)
- **wav2vec2-base-960h**: Apache-2.0
- **VAE_LTX (LTX-Video 0.9 VAE)**: **LTX-Video 0.9 Open-RAIL-M** (upstream research-use restrictions apply; see `Soul-AILab/SoulX-FlashHead-1_3B` model card before any commercial use).
