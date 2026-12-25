# WearAct-480p Single-GPU Real-Time Engine (Pure C++/CUDA + PyTorch/Triton)

Single-GPU real-time streaming engines for [**TaobaoTmall-AlgorithmProducts/WearAct-480p**](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) (causal streaming 480p video virtual try-on based on `Wan2.2-TI2V-5B`):

1. **Pure C++20 / CUDA 12.x Native Engine (`native/`)** — **ZERO Python, ZERO LibTorch** at inference time (`cuBLASLt FP8 E4M3 + FlashAttention-2 hdim=128 + cuDNN 9 NDHWC Causal 3D VAE + Async 2-Stream Overlap`):
   - **RTX 5090 (`sm_120`)**: **`35.51 fps` steady / `33.76 fps` e2e** at `480×832` (`10.69 GiB` VRAM, `2.16 s` warmup); **`55.08 fps` steady / `51.90 fps` e2e** at `384×672` (`9.42 GiB` VRAM).
   - **RTX 4090 (`sm_89`)**: **`24.53 fps` steady / `23.26 fps` e2e** at `480×832` (`10.57 GiB` VRAM); **`40.25 fps` steady / `37.90 fps` e2e** at `384×672` (`9.30 GiB` VRAM).
2. **PyTorch + Custom Triton Runtime (`wearact_fast.py`)** — **`31.16 fps` steady / `28.53 fps` end-to-end** (`10.20 GiB` VRAM, `36.93–37.17 dB PSNR` vs official BF16).

## Single-GPU Benchmark (RTX 5090 32 GB, 480×832, 125 frames / 16 chunks)

| Engine / Mode | Steady FPS | E2E FPS | 8-Frame Chunk Breakdown | Warmup | VRAM |
|---|---:|---:|---|---:|---:|
| Official PyTorch BF16 Eager Baseline | 8.39 fps | 7.50 fps | `~954 ms` (256-ch VAE) | — | 28.40 GiB |
| PyTorch/Triton BF16 (no DiT quant) + LightVAE + CG + Async | 23.81 fps | 21.69 fps | `336.0 ms` (`39.02 dB` PSNR) | 34.3 s | 14.21 GiB |
| PyTorch/Triton FP8 + LightVAE + CG + Async | 31.16 fps | 28.53 fps | `256.7 ms` (`36.93–37.17 dB` PSNR) | 33.9 s | 10.20 GiB |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Serial)** | **31.97 fps** | **31.02 fps** | **`250.2 ms` (Enc 84.5 + DiT 132.3 + Dec 32.5)** | **2.26 s** | **10.69 GiB** |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Async 2-Stream, `480×832`)** | **35.51 fps** | **33.76 fps** | **`225.3 ms` (4.23× faster than official)** | **2.16 s** | **10.69 GiB** |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Async 2-Stream, `384×672`)** | **55.08 fps** | **51.90 fps** | **`145.2 ms` (`2.41 s` total)** | **1.60 s** | **9.42 GiB** |

## Single-GPU Benchmark (RTX 4090 `sm_89` 24 GB, 125 frames / 16 chunks)

| Engine / Resolution | Steady FPS | E2E FPS | 125-Frame Total | Mean 8-Frame Chunk | Warmup | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Async 2-Stream, `480×832`)** | **24.53 fps** | **23.26 fps** | **5.375 s** | **326.1 ms** | 7.66 s | **10.57 GiB** |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Async 2-Stream, `384×672`)** | **40.25 fps** | **37.90 fps** | **3.298 s** | **198.7 ms** | 4.57 s | **9.30 GiB** |

## Pre-Quantized HuggingFace Pack
Download the ready-to-run safetensors pack from [**`locraftapp/wearact-480p-fp8`**](https://huggingface.co/locraftapp/wearact-480p-fp8):
- `wearact-480p-fp8-e4m3.safetensors` (`5.27 GiB`): pre-quantized FP8 E4M3 DiT (fused QKV)
- `lightvae_wan22_64ch_decoder.safetensors` (`267 MB`): drop-in 64-ch Wan2.2 causal VAE decoder (`58.3 dB` parity, `31.6 ms / 8f` in pure cuDNN 9)
- `wan22_vae_encoder_bf16.safetensors` (`286 MB`): pure BF16 safetensors Wan2.2 causal VAE encoder (zero `.pth` pickle dependency)

## 1. Pure C++/CUDA Native Engine (`native/`)

### Build (CUDA 12.x + cuDNN 9, zero LibTorch — RTX 4090 `sm_89` & RTX 5090 `sm_120`)
```bash
cudnn_root=$(.venv/bin/python -c 'import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])')

# Auto-detect active GPU (or pass -DCMAKE_CUDA_ARCHITECTURES=89 for RTX 4090 / 120 for RTX 5090)
cmake -S engines/nvidia/wearact/native -B build-wearact \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build build-wearact --target wearact_native -j "$(nproc)"
```

### RTX 4090 (`sm_89` FP8) One-Command Build & Benchmark
`wearact_native` uses Ada Lovelace `sm_89` FP8 E4M3 Tensor Cores with automatic cuBLASLt fused-bias epilogue fallback (`CUBLASLT_EPILOGUE_BIAS` → `DEFAULT` + BF16 bias kernel) and cuDNN 9 per-shape `mathType` autotuning (`wan22_vae.cpp`). Verified on RTX 4090 (`24 GB`) at **24.53 fps steady (`480×832`, 10.57 GiB)** and **40.25 fps steady (`384×672`, 9.30 GiB)**, leaving >12 GiB VRAM headroom. Reproduce both resolutions in one command:

```bash
WEARACT_FP8_DIR="$PWD/models/wearact-480p-fp8" \
WEARACT_BASE_DIR="$PWD/models/Wan2.2-TI2V-5B" \
WEARACT_INPUT_VIDEO=/path/to/dance_01/video.mp4 \
WEARACT_REF_IMAGE=/path/to/dance_01/garment.png \
  engines/nvidia/wearact/scripts/run_wearact_4090_bench.sh
```

### Encode Prompt Once (Optional, 4 MB output)
```bash
python engines/nvidia/wearact/encode_prompt.py \
  --base-dir /path/to/Wan2.2-TI2V-5B \
  --prompt "Replace the person's top with the jacket in [image1], preserving identity, pose, and background." \
  --out prompt_embeds.safetensors
```

### Run Pure C++/CUDA Real-Time Streaming
```bash
LD_LIBRARY_PATH="$cudnn_root/lib:$LD_LIBRARY_PATH" \
./build-wearact/bin/wearact_native \
  --dit /path/to/wearact-480p-fp8-e4m3.safetensors \
  --vae-enc /path/to/wan22_vae_encoder_bf16.safetensors \
  --vae-dec /path/to/lightvae_wan22_64ch_decoder.safetensors \
  --cond prompt_embeds.safetensors \
  --input-video /path/to/input.mp4 \
  --ref-image /path/to/garment.png \
  --width 480 --height 832 \
  --out-mp4 output.mp4
```

## 2. PyTorch + Custom Triton Runtime (`wearact_fast.py`)
```bash
python engines/nvidia/wearact/wearact_fast.py \
  --base-dir /path/to/Wan2.2-TI2V-5B \
  --ckpt /path/to/wearact-480p-fp8-e4m3.safetensors \
  --lightvae /path/to/lightvae_wan22_64ch_decoder.safetensors \
  --input-video /path/to/input.mp4 \
  --reference-image /path/to/garment.png \
  --prompt "Replace the person's top with the jacket in [image1], preserving identity, pose, and background." \
  --out-mp4 output.mp4
```

## 3. License

- **Engine code (`engines/nvidia/wearact/`)**: Licensed by **VatarStudio LLC** under the root [Business Source License 1.1 (`BUSL-1.1`)](../../../LICENSE) (see [COMMERCIAL.md](../../../COMMERCIAL.md); free for personal, academic, evaluation, and embedded production use under USD $1,000,000 Total Finances). This directory does **not** use Vidu S3 weights or Vidu S3 code.
- **Model weights & shared kernels**: Upstream WearAct-480p, Wan2.2-TI2V-5B, and LightVAE 64-ch are **Apache-2.0**; FlashAttention-2 is **BSD-3-Clause** (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
