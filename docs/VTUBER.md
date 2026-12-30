# Live VTuber (`Vidu-S3-VTuber` · Pure C++/CUDA Native Engine)

LocAvatar adds **Live VTuber** mode powered by [**DiffSynth-Studio/Vidu-S3-VTuber**](https://www.modelscope.ai/models/DiffSynth-Studio/Vidu-S3-VTuber) (a Rank-64 Pose/Motion In-Context Control LoRA trained on `GensPI/Vidu-S3 avatar-mini`) running on LocAvatar's native C++/CUDA INT4 + SageAttention engine (`vidu_vtuber_generate`).

## Highlights
- **Native C++/CUDA Pose-Context Injection**: Extends `AvatarBackbone` (`engines/nvidia/vidu-s3/src/models/vidu_backbone.cpp` & `src/cuda/vidu_backbone.cu`) with 12-frame causal pose-context encoding (`vidu_video_vae_encode_video`), full-head segment RoPE (`rotate_segment`), and zero-copy `shared_root` bundle resolution (`vidu_avatar.cpp`) so all shared components (`T5Gemma`, `Wan2.2 VAE`, `LightVAE`, `DAC`, `Wav2Vec2`, `Refiner`) are reused without duplicating ~25 GiB on disk.
- **Two Output Modes**:
  - **1× Fast Streaming** (`512×512` for 1:1 / `368×672` for 9:16): Backbone INT4 + LightVAE streaming (`--no-refiner`, default), optional `--nanovsr` 2× super-resolution.
  - **2× High-Res Refiner** (`1024×1024` for 1:1 / `736×1344` for 9:16): `--use-refiner` matching the official high-res outputs.
- **Audio & Dynamic Prompts**:
  - Static silent embedding (`audio_embedding.safetensors`, default) for lowest latency, OR `--use-pose-audio` / `--audio <wav>` for Wav2Vec2 + DAC lip synchronization.
  - Supports JSON prompt timelines (`--prompt-file`) for live-stream dynamic prompts (e.g., gift animations).

## Weight Export (CPU-Only)
Unpacks `dit_int8.safetensors` (EntroPack RawConfig INT8 + ConvRot) directly to native INT4 (`g128`) on CPU without requiring GPU memory:

```bash
.venv/bin/python engines/nvidia/vidu-s3/scripts/export_vtuber_bundle.py \
  --vtuber-dir /mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber \
  --avatar-bundle /mnt/WujieAITeam/private/zgp/locraft/locraft-models/avatar-mini-int4 \
  --out-dir /mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/vtuber-int4
```

## Build
```bash
cmake --build build-sm89 --target vidu_vtuber_generate -j "$(nproc)"
```

## CLI Usage
```bash
# 1x fast streaming (default 512x512 / 368x672, static audio embedding)
build-sm89/bin/vidu_vtuber_generate \
  --model-root /mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/vtuber-int4 \
  --image /mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/assets/example_1/image_1.webp \
  --pose-video /mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/assets/example_1/pose_video.mp4 \
  --prompt-file /mnt/WujieAITeam/private/zgp/locraft/locavatar/vtuber_official_compare/prompts/ex1_char1_anime.txt \
  --duration 10 --sage-attention all --overwrite \
  --output /mnt/WujieAITeam/private/zgp/locraft/locavatar/vtuber_official_compare/outputs/ex1_char1_anime_1x.mp4

# 2x High-Res Refiner + audio-driven lip sync
build-sm89/bin/vidu_vtuber_generate ... --use-refiner --use-pose-audio
```

## Run All 10 Official Examples & Comparison Report
All 10 official complete input/output cases (`example_1`: 4 × 1:1 portraits; `example_2`: 6 × 9:16 full-body dancers) are staged under `/mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/assets/`:

```bash
# Run all 10 cases once GPU is free (automatically waits for free VRAM and refreshes index.html)
engines/nvidia/vidu-s3/scripts/run_vtuber_all_official.sh
```

## Web Demo (`Live VTuber` Tab)
```bash
# Standalone Live VTuber + Try-On + Swap Web Demo on port 8894 (zero GPU on startup)
apps/web/run-vtuber-demo.sh
# Open: http://127.0.0.1:8894/?mode=vtuber
# Report: http://127.0.0.1:8894/benchmark/vtuber_official_compare/index.html
```
