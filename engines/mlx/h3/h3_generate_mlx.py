#!/usr/bin/env python3
"""CLI and benchmark entrypoint for LocAvatar H3 SenseNova-Realita-V1.0 (macOS MLX)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.media_io import mux_mp4_from_rgb24, resolve_portrait_size, write_wav_f32
from engines.mlx.h3.pipeline import H3RealitaSessionMLX, resolve_h3_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="LocAvatar H3 SenseNova-Realita-V1.0 (Apple Silicon MLX)")
    parser.add_argument("--models", type=Path, default=None, help="MiniMax-H3 / Realita model root")
    parser.add_argument("--dit", type=Path, default=None, help="Explicit SenseNova-Realita MLX DiT safetensors path")
    parser.add_argument("--nanovsr", type=Path, default=None, help="Path to nanovsr_644k_x4.safetensors")
    parser.add_argument("--vae", choices=("fast8", "full"), default="fast8")
    parser.add_argument("--image", type=Path, required=True, help="Portrait reference image")
    parser.add_argument("--driving-audio", type=Path, default=None, help="Driving speech audio (RefA2V)")
    parser.add_argument("--reference-audio", type=Path, default=None, help="Reference voice audio (RefA2VA)")
    parser.add_argument("--prompt", type=str, default=None, help="Global prompt")
    parser.add_argument("--motion-prompt", type=str, default=None, help="Per-segment motion prompt")
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--short-side", type=int, default=288)
    parser.add_argument("--frames", type=int, default=90, help="Target video frames at 24 fps (aligned to 17n+5)")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--schedule", choices=("euler", "picked50"), default="euler")
    parser.add_argument("--sampler", choices=("renoise", "euler"), default="renoise")
    parser.add_argument("--video-shift", type=float, default=5.0)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upscale", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--kv-bits", type=int, choices=(0, 4, 8, 16), default=0, help="KV cache precision: 0=auto (8 for <=384x640, 4 for >384x640), 4, 8, or 16")
    parser.add_argument("--reuse-last-step-kv", action="store_true")
    parser.add_argument("--condition-cache", type=Path, default=None, help="Directory to cache portrait+Qwen3-VL conditions")
    parser.add_argument("--output", type=Path, required=True, help="Output MP4 path")
    args = parser.parse_args()

    paths = resolve_h3_paths(
        model_root=args.models,
        dit_override=args.dit,
        nanovsr_override=args.nanovsr,
        vae_kind=args.vae,
    )

    if args.width > 0 and args.height > 0:
        width, height = args.width, args.height
    else:
        width, height = resolve_portrait_size(args.image, args.short_side, grid=32)

    session = H3RealitaSessionMLX(
        paths,
        condition_cache_dir=args.condition_cache,
        upscale=args.upscale,
    )
    rgb, audio_32k, report = session.generate(
        image_path=args.image,
        width=width,
        height=height,
        frames=args.frames,
        driving_audio_path=args.driving_audio,
        reference_audio_path=args.reference_audio,
        prompt=args.prompt,
        motion_prompt=args.motion_prompt,
        steps=args.steps,
        schedule=args.schedule,
        sampler=args.sampler,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
        seed=args.seed,
        reuse_last_step_kv=args.reuse_last_step_kv,
        kv_bits=args.kv_bits,
    )

    tmp_wav = None
    if audio_32k is not None:
        tmp_wav = args.output.with_suffix(".audio.wav")
        write_wav_f32(tmp_wav, audio_32k, sample_rate=32000)

    mux_mp4_from_rgb24(rgb, args.output, fps=24, audio_path=tmp_wav)
    if tmp_wav is not None:
        tmp_wav.unlink(missing_ok=True)

    report["output_mp4"] = str(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
