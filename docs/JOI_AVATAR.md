# Joi C1-Avatar Turbo in LocAvatar

Full integration of Tencent's [**Joi C1-Avatar Turbo**](https://huggingface.co/tencent/Joi-C1-Avatar) ([GitHub](https://github.com/Tencent/Joi-C1-Avatar) · [Official Showcase](https://joi.qq.com/)) into LocAvatar (`Joi` branch), including:

1. **540p Real-Time Streaming on Single RTX 4090** (`sr528` · `26.9–43.8 fps`, `11.6–13.6 GiB` VRAM)
2. **Pure C++20/CUDA Native End-to-End Engine (`joi_native` & `recavsr720_native`)** — zero Python / zero LibTorch at inference time, featuring:
   - Lossless unpacked 44L W4A8 ConvRot-256 backbone (`joi_44l_w4a8.safetensors`, `cos > 0.9999` vs upstream PyTorch)
   - Native `TAEH3`, `FAST8-8L`, `Sol-24L`, and `Full-36L (tile=16)` H3 video decoders
   - Re-quantized **FP8 E4M3 ReCaVSR-5B 720p** (`recavsr720_fp8.safetensors`, `4.8 GiB` vs `9.9 GiB` BF16) + `FlashDecoder-S` + `Wavelet-EMA` (`34–79 fps` Stage-2 SR on RTX 4090, matching official 5090 720p quality)
   - Pure CUDA **Overlapped NanoVSR 2×** (`nanovsr_native`) with 2-frame sliding-window overlap (zero window-tail flicker)
3. **Pre-Packaged Hugging Face Weights & Showcase Videos**: [**`locraftapp/joi-c1-avatar-turbo`**](https://huggingface.co/locraftapp/joi-c1-avatar-turbo)

---

## Verified RTX 4090 (`sm_89`, 24 GB) Benchmarks

### 1. Official `joi.qq.com/#tiers` Multi-Tier Suite (Same 1080p Frame-0 + 32 kHz Audio + Prompts)

| Official Case | Aspect / Dur | 540p Real-Time (`sr528`) | 720p Quality-First (`Full-44L + Full-36L + ReCaVSR-5B FP8`) | 720p VRAM (`S1 / SR`) |
| --- | :---: | :---: | :---: | :---: |
| `hanfu_02_star_eyes` | `1:1` · 5.17 s | `528×528` · **43.48 fps** (`0.71 s` TTFF, `11.63 GiB`) | `720×720` · `S1 18.52` / **SR 42.00** / `E2E 12.85 fps` | `15.09 / 7.83 GiB` |
| `catgirl_01_devil` | `1:1` · 5.17 s | `528×528` · **43.80 fps** (`0.71 s` TTFF, `11.64 GiB`) | `720×720` · `S1 18.51` / **SR 53.19** / `E2E 13.73 fps` | `15.09 / 7.83 GiB` |
| `puppy_05_hearts_wink` | `1:1` · 5.17 s | `528×528` · **43.40 fps** (`0.71 s` TTFF, `11.64 GiB`) | `720×720` · `S1 18.49` / **SR 53.42** / `E2E 13.74 fps` | `15.09 / 7.83 GiB` |
| `G_singing_06` | `16:9` · 10.12 s | `960×528` · **26.97 fps** (`0.91 s` TTFF, `13.62 GiB`) | `1280×720` · `S1 11.82` / **SR 34.07** / `E2E 8.78 fps` | `18.31 / 9.18 GiB` |
| `G_emotion_01` | `16:9` · 10.12 s | `960×528` · **26.91 fps** (`0.87 s` TTFF, `13.62 GiB`) | `1280×720` · `S1 11.82` / **SR 34.32** / `E2E 8.79 fps` | `18.31 / 9.18 GiB` |
| `G_open_film_06` | `16:9` · 10.12 s | `960×528` · **26.88 fps** (`0.88 s` TTFF, `13.62 GiB`) | `1280×720` · `S1 11.61` / **SR 34.29** / `E2E 8.67 fps` | `18.31 / 9.18 GiB` |

### 2. Official 6 Flagship Examples (`joi_shenlubai_room0`, `heart_turn`, `avatar1_q`, `se151_stage`, `se149_museum`, `se150_anime`)

- **540p Real-Time (`sr528`)**: `26.97 fps` (`528×960` portrait, `13.58 GiB`) / `~43 fps` (`528×528` square, `11.6 GiB`).
- **720p ReCaVSR-5B FP8 (`recavsr720_native`)**: `45.1 fps` SR (`720×1280`, `8.56 GiB`) / `79.5 fps` SR (`720×720`, `7.34 GiB`).
- **704p Grid-Free (`Full-36L tile=16 + Overlapped NanoVSR 2×`)**: `24.1 fps` SR (`704×1280`, `2.49 GiB` SR) / `43.3 fps` SR (`704×704`, co-resident `18.86 GiB`).

---

## Quick Start

### 1. Download Native Weights from Hugging Face

```bash
hf download locraftapp/joi-c1-avatar-turbo --local-dir models/joi-c1-avatar-turbo --exclude "demos/*"
```

### 2. Build Pure C++20/CUDA Engines

Requires CUDA 12.6/12.8, CMake 3.25+, Ninja, and FFmpeg (set `arch=89` for RTX 4090 or `arch=120` for RTX 5090):

```bash
arch=89
cmake -S engines/nvidia/joi/native -B build-joi-sm$arch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
cmake --build build-joi-sm$arch --target joi_native recavsr720_native -j$(nproc)
```

### 3. Launch Web Demo & Interactive Split-Slider Reports

```bash
PORT=8894 ./apps/web/run-joi-demo.sh
# Web Demo (12 built-in official presets): http://127.0.0.1:8894/?mode=joi
# 6 Flagship Comparison Report:            http://127.0.0.1:8894/api/joi/report/
# 540p RT & 720p HQ Official Tiers Report: http://127.0.0.1:8894/api/joi/report/tiers/index.html
```

### 4. CLI Inference

```bash
# 540p Real-Time (RTX 4090 26.9–43.8 fps)
python3 engines/nvidia/joi/run_joi_turbo.py \
  --profile sr528 \
  --image portrait.png --audio speech.wav \
  --prompt "She speaks warmly to the camera with natural facial expressions." \
  --out-video out_540p.mp4

# 720p Quality-First (Pure C++20/CUDA Full-44L + Full-36L VAE + ReCaVSR-5B FP8)
H3_DETAIL_SHARPEN=0.0 build-joi-sm89/bin/joi_native \
  --h3-weights models/joi-c1-avatar-turbo/weights/turbo/joi_44l_w4a8.safetensors \
  --vae full36 --h3-vae models/h3-realtime/vae/minimax_h3_video_vae_fp16.safetensors \
  --mode recavsr720 \
  --recavsr-dit models/joi-c1-avatar-turbo/weights/recavsr_720p/recavsr720_fp8.safetensors \
  --recavsr-dec models/joi-c1-avatar-turbo/weights/recavsr_720p/flashdecoder.safetensors \
  --sample sample.safetensors \
  --reuse 0 --clean-interval 1 --history 4 --sink 2 \
  --output out_720p_hq.mp4
```

### 5. Re-exporting from Upstream Weights

- Stage-1 W4A8 lossless unpack + conditioning export: `engines/nvidia/joi/scripts/export_joi_stage1.py`
- Stage-2 ReCaVSR-5B BF16 → FP8 E4M3 quantization: `engines/nvidia/joi/scripts/export_recavsr720_fp8.py`
- 540p real-time UI showcase generator: `benchmarks/official/build_joi_540p_showcase.py`
- Multi-tier 540p RT & 720p HQ benchmark suite: `benchmarks/official/run_joi_tiers_compare.py`
