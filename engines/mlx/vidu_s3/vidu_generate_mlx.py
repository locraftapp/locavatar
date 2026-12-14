#!/usr/bin/env python3
"""CLI and --live-worker entrypoint for LocAvatar Vidu-S3 Avatar Mini (macOS MLX)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as a script from repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.media_io import resolve_portrait_size
from engines.mlx.vidu_s3.pipeline import (
    resolve_vidu_s3_paths,
    run_vidu_s3_live_worker,
    run_vidu_s3_offline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="LocAvatar Vidu-S3 Avatar Mini (Apple Silicon MLX)")
    parser.add_argument("--model-root", type=Path, default=None, help="Local Vidu-S3 model root")
    parser.add_argument("--external-root", type=Path, default=None, help="Secondary/external Vidu-S3 model root (e.g. BANQ)")
    parser.add_argument("--backbone", type=Path, default=None, help="Explicit Backbone MLX checkpoint directory")
    parser.add_argument("--refiner", type=Path, default=None, help="Explicit Refiner MLX/INT8 checkpoint directory")
    parser.add_argument("--nanovsr", type=Path, default=None, help="Path to nanovsr_644k_x4.safetensors")
    parser.add_argument("--prefer-q4", action="store_true", help="Prefer Q4 folded checkpoints when present")
    parser.add_argument("--image", type=Path, required=True, help="Portrait image path")
    parser.add_argument("--audio", type=Path, default=None, help="Driving speech audio path")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt string")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Prompt text or JSON timeline file")
    parser.add_argument("--avatar-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=None,
                        help="Refiner base output W H (multiples of 32, e.g. 288 480, 384 640, 480 800)")
    parser.add_argument("--short-side", type=int, default=288, help="Auto-compute portrait W H from short side if --avatar-size omitted")
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds (0.5 s increments)")
    parser.add_argument("--exact-duration", action="store_true", default=True, help="Trim 1-frame lead for exact 24*duration frames")
    parser.add_argument("--no-exact-duration", dest="exact_duration", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upscale", type=int, choices=(1, 2, 4), default=2, help="NanoVSR scale factor (1=off, 2=2x, 4=4x)")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (or scratch dir for --live-worker)")
    parser.add_argument("--benchmark", action="store_true", help="Record detailed timing JSON")
    parser.add_argument("--live-worker", action="store_true", help="Run stdin/stdout live worker protocol")
    parser.add_argument("--keep-resident", action="store_true", help="Keep backbone and refiner resident together (requires Q4 or >=36GB RAM)")
    # Accepted for compatibility with CUDA CLI flags
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--weight-cache", type=Path, default=None)
    args, _unknown = parser.parse_known_args()

    paths = resolve_vidu_s3_paths(
        model_root=args.model_root,
        external_root=args.external_root,
        backbone_override=args.backbone,
        refiner_override=args.refiner,
        nanovsr_override=args.nanovsr,
        prefer_q4=args.prefer_q4,
    )

    if args.avatar_size is not None:
        width, height = int(args.avatar_size[0]), int(args.avatar_size[1])
    else:
        width, height = resolve_portrait_size(args.image, args.short_side, grid=32)

    if args.live_worker:
        prompt_text = args.prompt or "Locked tripod portrait. Relaxed posture, natural blinks and subtle breathing."
        run_vidu_s3_live_worker(
            paths=paths,
            image_path=args.image,
            prompt=prompt_text,
            width=width,
            height=height,
            upscale=args.upscale,
            work_dir=args.output,
        )
        return

    if args.audio is None or args.output is None:
        parser.error("--audio and --output are required for offline generation")

    run_vidu_s3_offline(
        paths=paths,
        image_path=args.image,
        audio_path=args.audio,
        output_mp4=args.output,
        prompt=args.prompt,
        prompt_file=args.prompt_file,
        width=width,
        height=height,
        duration=args.duration,
        seed=args.seed,
        upscale=args.upscale,
        exact_duration=args.exact_duration,
        keep_models_resident=args.keep_resident,
    )


if __name__ == "__main__":
    main()
