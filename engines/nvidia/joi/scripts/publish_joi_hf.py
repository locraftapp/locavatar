#!/usr/bin/env python3
"""Publish LocAvatar Joi C1-Avatar Turbo native C++20/CUDA weights & demos to Hugging Face
(https://huggingface.co/locraftapp/joi-c1-avatar-turbo).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = "locraftapp/joi-c1-avatar-turbo"
STORAGE_ROOT = Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/Joi-C1-Avatar")
MODEL_ROOT = STORAGE_ROOT / "models"

MODEL_CARD = """---
license: other
license_name: minimax-h3-community-and-apache-2.0
tags:
  - video-generation
  - digital-human
  - talking-head
  - real-time
  - cuda
  - fp8
  - w4a8
  - locavatar
  - joi-c1-avatar
base_model:
  - tencent/Joi-C1-Avatar
  - MiniMaxAI/MiniMax-H3
---

# LocAvatar · Joi C1-Avatar Turbo (Pure C++20/CUDA Pack)

Pre-packaged weights and demo reels for running Tencent's [**Joi C1-Avatar Turbo**](https://huggingface.co/tencent/Joi-C1-Avatar) inside [**LocAvatar**](https://github.com/locraftapp/locavatar) (`Joi` branch) with our pure C++20/CUDA native engine (`joi_native` & `recavsr720_native`).

## Contents

| Path | Size | Precision / Format | Notes |
| --- | ---: | --- | --- |
| `weights/turbo/joi_44l_w4a8.safetensors` | 9.8 GiB | W4A8 ConvRot-256 (unpacked safetensors) | Lossless unpack of upstream `tencent/Joi-C1-Avatar/weights/turbo/avatar.pt` (`cos > 0.9999` vs PyTorch) for pure C++ `joi_native` |
| `weights/recavsr_720p/recavsr720_fp8.safetensors` | 4.8 GiB | FP8 E4M3 (SM89 / SM120) | Re-quantized from upstream 9.9 GiB BF16 `transformer.safetensors` (-51% size, Stage-2 VRAM 7.8–9.2 GiB, 34–79 fps on RTX 4090) |
| `weights/recavsr_720p/flashdecoder.safetensors` | 219 MiB | BF16 | Upstream FlashDecoder-S weights |
| `weights/recavsr_720p/{model_config,vae_config,flashdecoder_config}.json`, `prompt.safetensors` | 4.1 MiB | Configs & prompt embedding | Required by `recavsr720_native` / `joi_native` |
| `weights/taeh3.safetensors` | 22 MiB | FP16 | Joi H3-fine-tuned TAEH3 streaming video decoder |
| `demos/joi_demo_540p_{en,zh}.mp4` | — | H.264 + AAC 32 kHz | LocAvatar RTX 4090 540p real-time UI showcase videos (EN & ZH) |

## Verified Single-GPU RTX 4090 (`sm_89`, 24 GB) Performance

### 1. 540p Real-Time (`sr528` · 44L W4A8 Turbo + TAEH3 + QuickSRNet 1.5×)

| Official Case (`joi.qq.com/#tiers` & Demos) | Aspect | Output Size | Steady FPS | TTFF | Peak VRAM |
| --- | :---: | :---: | ---: | ---: | ---: |
| `hanfu_02_star_eyes` (Star Eyes Hanfu) | 1:1 | `528×528` | **43.48 fps** | 0.71 s | 11.63 GiB |
| `catgirl_01_devil` (Imp Horns Catgirl) | 1:1 | `528×528` | **43.80 fps** | 0.71 s | 11.64 GiB |
| `puppy_05_hearts_wink` (Wink & Paw Wave) | 1:1 | `528×528` | **43.40 fps** | 0.71 s | 11.64 GiB |
| `G_singing_06` (Live Stage Singing) | 16:9 | `960×528` | **26.97 fps** | 0.91 s | 13.62 GiB |
| `G_emotion_01` (Expressive Close-Up) | 16:9 | `960×528` | **26.91 fps** | 0.87 s | 13.62 GiB |
| `G_open_film_06` (Cinematic Dialogue) | 16:9 | `960×528` | **26.88 fps** | 0.88 s | 13.62 GiB |
| `joi_shenlubai_room0` (Vertical Long Shot) | 9:16 | `528×960` | **26.97 fps** | 0.90 s | 13.58 GiB |

### 2. 720p Quality-First (Pure C++20/CUDA `Full-44L + Full-36L VAE (tile=16) + ReCaVSR-5B FP8`)

| Official Case | Output Size | Stage-1 FPS | Stage-2 SR FPS | E2E FPS | Peak VRAM (S1 / SR) |
| --- | :---: | ---: | ---: | ---: | :---: |
| `1:1` Stylized (`hanfu`, `catgirl`, `puppy`) | `720×720` | 18.5 fps | **42.0–53.4 fps** | 12.9–13.7 fps | `15.09 / 7.83 GiB` |
| `16:9` Realistic (`singing`, `emotion`, `film`) | `1280×720` | 11.6–11.8 fps | **34.1–34.3 fps** | 8.7–8.8 fps | `18.31 / 9.18 GiB` |
| `9:16` Portrait (`room0`, `heart_turn`, TAEH3+ReCaVSR) | `720×1280` | 27.0 fps | **45.1 fps** | 17.0 fps | `13.6 / 8.56 GiB` |

> On RTX 5090 (32 GB, SM120), Stage-1 + ReCaVSR-5B fit co-resident in VRAM for real-time 720p streaming.

## Quick Download & Usage

```bash
hf download locraftapp/joi-c1-avatar-turbo --local-dir models/joi-c1-avatar-turbo --exclude "demos/*"
```

See the full build and deployment guide in [**LocAvatar (`docs/JOI_AVATAR.md`)**](https://github.com/locraftapp/locavatar/blob/Joi/docs/JOI_AVATAR.md).

## Upstream Credits & Licenses

- **Joi C1-Avatar Turbo**: [Tencent/Joi-C1-Avatar](https://github.com/Tencent/Joi-C1-Avatar) / [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) (Code & ReCaVSR-5B weights: Apache-2.0; H3 Avatar backbone: MiniMax-H3 Community License).
- **MiniMax-H3**: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMax-H3 Community License).
- **LocAvatar Native C++/CUDA Engine**: [locraftapp/locavatar](https://github.com/locraftapp/locavatar) (BUSL-1.1).
"""


def load_hf_token() -> str:
    env_file = Path("/root/locraft/.env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HG_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HG_TOKEN") or ""
    if not tok:
        raise RuntimeError("Missing HG_TOKEN / HF_TOKEN")
    return tok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--demos-only", action="store_true")
    p.add_argument("--weights-only", action="store_true")
    p.add_argument("--demos-dir", type=Path, default=STORAGE_ROOT / "showcase_demos")
    args = p.parse_args()

    api = HfApi(token=load_hf_token())
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"[hf] Repo ready: https://huggingface.co/{REPO_ID}", flush=True)

    # Always upload latest Model Card README.md
    card_path = STORAGE_ROOT / "HF_README.md"
    card_path.write_text(MODEL_CARD, encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update Joi C1-Avatar Turbo native C++/CUDA model card",
    )
    print("[hf] Uploaded README.md", flush=True)

    if not args.demos_only:
        weight_files = [
            (MODEL_ROOT / "weights" / "taeh3.safetensors", "weights/taeh3.safetensors"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "model_config.json", "weights/recavsr_720p/model_config.json"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "vae_config.json", "weights/recavsr_720p/vae_config.json"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "flashdecoder_config.json", "weights/recavsr_720p/flashdecoder_config.json"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "prompt.safetensors", "weights/recavsr_720p/prompt.safetensors"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "flashdecoder.safetensors", "weights/recavsr_720p/flashdecoder.safetensors"),
            (MODEL_ROOT / "weights" / "recavsr_720p" / "recavsr720_fp8.safetensors", "weights/recavsr_720p/recavsr720_fp8.safetensors"),
            (MODEL_ROOT / "weights" / "turbo" / "joi_44l_w4a8.safetensors", "weights/turbo/joi_44l_w4a8.safetensors"),
        ]
        for local_p, repo_p in weight_files:
            if not local_p.is_file():
                raise FileNotFoundError(local_p)
            sz_mb = local_p.stat().st_size / (1024 * 1024)
            print(f"[hf] Uploading {repo_p} ({sz_mb:.1f} MiB) ...", flush=True)
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=repo_p,
                repo_id=REPO_ID,
                repo_type="model",
                commit_message=f"Upload {repo_p}",
            )
            print(f"[hf] Done: {repo_p}", flush=True)

    if not args.weights_only and args.demos_dir.is_dir():
        for mp4 in sorted(args.demos_dir.glob("joi_demo_*.mp4")):
            repo_p = f"demos/{mp4.name}"
            print(f"[hf] Uploading {repo_p} ({mp4.stat().st_size / (1024*1024):.2f} MiB) ...", flush=True)
            api.upload_file(
                path_or_fileobj=str(mp4),
                path_in_repo=repo_p,
                repo_id=REPO_ID,
                repo_type="model",
                commit_message=f"Upload {repo_p}",
            )
            print(f"[hf] Done: {repo_p}", flush=True)

    print(f"[hf] ALL UPLOADS COMPLETE -> https://huggingface.co/{REPO_ID}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
