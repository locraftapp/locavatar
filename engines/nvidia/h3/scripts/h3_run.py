#!/usr/bin/env python3
"""Unified native CLI for SenseNova-Realita-V1.0 (H3) in LocAvatar.

Supports:
  - streaming (default): 17-frame causal KV-cache streaming via `h3_stream_daemon`
  - offline: full-window generation via `h3_generate`

Models are loaded from `/mnt/WujieAITeam/private/zgp/locraft/locavatar/SenseNova-Realita-V1.0-Comfyui`
by default (override with `--models` or `LOCAVATAR_H3_MODELS`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from h3_bundle import DEFAULT_H3_MODEL_ROOT, DIT_VARIANTS, LORA_PRESETS, resolve_bundle
from h3_references import prepare as prepare_refs
from h3_tokenizer import configure as configure_tokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def find_binary(name: str, bin_dir: Path | None = None) -> Path:
    candidates: list[Path] = []
    if bin_dir is not None:
        candidates.append(bin_dir / name)
    env_build = os.environ.get("LOCAVATAR_BUILD_DIR")
    if env_build:
        candidates.append(Path(env_build) / "bin" / name)
    for rel in ("build/bin", "build-sm89/bin", "build-sm120/bin", "build-sm75/bin"):
        candidates.append(REPO_ROOT / rel / name)
    candidates.append(Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/build-sm89-h3/bin") / name)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    raise FileNotFoundError(
        f"Cannot locate compiled H3 binary '{name}'. Pass --bin-dir or set LOCAVATAR_BUILD_DIR."
    )


def prepare_driving_audio(driving_audio: Path, out: Path, frames: int) -> tuple[Path, Path]:
    drv = driving_audio.resolve()
    samples = (math.ceil(frames / 24.0 * 32000.0) + 799) // 800 * 800
    data = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(drv), "-t", str(frames / 24.0),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    planar = np.zeros((2, samples), dtype="<f4")
    n = min(len(pcm), samples)
    if n > 0:
        planar[:, :n] = pcm[:n].T
    pcm_path = out / "source_audio.pcm.f32"
    pcm_path.write_bytes(planar.tobytes())
    wav_path = out / "source_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", "32000", "-ac", "2",
            "-i", "pipe:0", "-t", str(frames / 24.0), "-c:a", "pcm_f32le", str(wav_path),
        ],
        input=planar.T.tobytes(),
        check=True,
    )
    return pcm_path, wav_path


def mux_mp4(out: Path, width: int, height: int, frames: int, driving_audio: bool) -> Path:
    audio_file = out / ("source_audio.wav" if driving_audio else "audio.wav")
    mp4 = out / "output.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", "24", "-i", str(out / "video.rgb"),
    ]
    if audio_file.is_file():
        cmd += ["-i", str(audio_file), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", str(mp4),
    ]
    subprocess.run(cmd, check=True)
    return mp4


def build_request(args: argparse.Namespace, out: Path) -> tuple[Path, bool]:
    from tokenizers import Tokenizer

    bundle = resolve_bundle(
        args.models,
        variant=args.variant,
        explicit_dit=args.dit,
        lora=args.lora,
        vae=args.vae,
    )
    out.mkdir(parents=True, exist_ok=True)
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))

    # Default math mode based on checkpoint variant
    math_mode = args.math_mode
    if math_mode == "auto":
        math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"

    class RefArgs:
        pass

    ra = RefArgs()
    ra.first_frame = args.first_frame
    ra.last_frame = args.last_frame
    ra.reference = [args.image] if args.image else []
    ra.reference_video = []
    ra.reference_audio = [args.reference_audio] if args.reference_audio else []
    ra.reference_max_pixels = args.reference_max_pixels
    ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 30.0
    ra.width = args.width
    ra.height = args.height
    ra.frames = args.frames
    ra.schedule = args.schedule
    ra.prompt = args.prompt.strip()
    ra.ic = False

    vram_gib = 24.0
    try:
        import torch as _t
        if _t.cuda.is_available():
            vram_gib = _t.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    except Exception:
        pass
    max_lat = max(args.width // 16, args.height // 16)
    max_tile = 64 if vram_gib >= 26.0 else (48 if vram_gib >= 22.0 else 32)
    auto_vae_tile = min(max_tile, max(16, ((max_lat + 15) // 16) * 16)) if max_lat <= max_tile else 16

    request: dict = {
        "prompt": args.prompt.strip(),
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "fps": 24,
        "steps": args.steps,
        "seed": args.seed,
        "schedule": args.schedule,
        "sampler": args.sampler,
        "video_shift": args.video_shift,
        "audio_shift": args.audio_shift,
        "pi_max_raw_t": 1.0,
        "pi_final_step_size_scale": 0.5,
        "math_mode": math_mode,
        "attention_backend": args.attention_backend,
        "qwen_weight_loading": "mmap",
        "video_vae_tile_size": auto_vae_tile,
        "dit_weight_cache_mib": args.dit_weight_cache_mib,
        "dit_weight_cache_reserve_mib": args.dit_weight_cache_reserve_mib,
        "mlp_chunk_rows": args.mlp_chunk_rows,
        "force_vae": args.force_vae,
        "output_dir": str(out.resolve()),
        "models": bundle.to_engine_models_dict(include_audio_vae=not args.no_audio),
    }
    if bundle.lora is not None:
        request["loras"] = [{"path": str(bundle.lora), "strength": args.lora_strength}]

    provenance: dict = {}
    prepare_refs(ra, out, tok, request, provenance, sha256_file)

    if "tokens" not in request:
        ids = tok.encode(args.prompt.strip(), add_special_tokens=False).ids
        request["tokens"] = ids
        request["text_tags"] = [1] * len(ids)

    if args.motion_prompt and args.motion_prompt.strip():
        mp = re.sub(r"<Image (\d+)>", r"<Picture \1>", args.motion_prompt.strip())
        request["motion_prompt"] = mp
        request["motion_tokens"] = tok.encode(mp, add_special_tokens=False).ids

    driving = args.driving_audio is not None
    if driving:
        pcm_path, _ = prepare_driving_audio(args.driving_audio, out, args.frames)
        request["driving_audio"] = True
        request["source_audio_pcm"] = str(pcm_path)

    req_path = out / "request.json"
    req_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return req_path, driving


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("streaming", "offline"), default="streaming")
    ap.add_argument("--models", type=Path, default=DEFAULT_H3_MODEL_ROOT,
                    help=f"H3 ComfyUI model root (default: {DEFAULT_H3_MODEL_ROOT})")
    ap.add_argument("--variant", default="nvfp4-base",
                    help=f"DiT variant ({', '.join(DIT_VARIANTS)}) or filename under diffusion_models/")
    ap.add_argument("--dit", type=Path, default=None, help="Explicit path to DiT .safetensors (overrides --variant)")
    ap.add_argument("--lora", default=None,
                    help=f"Optional LoRA preset ({', '.join(LORA_PRESETS)}) or path under loras/")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--vae", choices=("fast8", "full"), default="fast8")
    ap.add_argument("--force-vae", action="store_true", help="Decode with Video VAE even when DWD head is present")
    ap.add_argument("--bin-dir", type=Path, default=None, help="Directory containing h3_stream_daemon and h3_generate")

    ap.add_argument("--image", "--reference", dest="image", type=Path, default=None, help="Reference portrait image")
    ap.add_argument("--first-frame", type=Path, default=None, help="Optional first-frame anchor image")
    ap.add_argument("--last-frame", type=Path, default=None, help="Optional last-frame anchor image")
    ap.add_argument("--reference-audio", type=Path, default=None, help="Reference speaker audio (RefA2VA)")
    ap.add_argument("--driving-audio", type=Path, default=None, help="Driving speech audio (RefA2V)")
    ap.add_argument("--reference-max-pixels", type=int, default=262144)

    ap.add_argument("--prompt", required=True, help="Global scene/character/dialogue prompt")
    ap.add_argument("--motion-prompt", default=None, help="Optional per-chunk motion prompt (streaming mode)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--frames", type=int, default=68, help="17*k (DWD streaming) or 17*k+5 (VAE/offline)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--schedule", default="euler", choices=("euler", "piflow", "flow", "h3"))
    ap.add_argument("--sampler", default="renoise", choices=("euler", "renoise"))
    ap.add_argument("--video-shift", type=float, default=5.0)
    ap.add_argument("--audio-shift", type=float, default=3.0)
    ap.add_argument("--math-mode", default="auto", choices=("auto", "nvfp4", "int8", "fp8", "bf16"))
    ap.add_argument("--attention-backend", default="sage-int8", choices=("flash-bf16", "sage-int8"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--dit-weight-cache-mib", type=int, default=20480)
    ap.add_argument("--dit-weight-cache-reserve-mib", type=int, default=1024)
    ap.add_argument("--mlp-chunk-rows", type=int, default=0)
    args = ap.parse_args()

    out = args.out.resolve()
    req_path, driving = build_request(args, out)
    bin_name = "h3_stream_daemon" if args.mode == "streaming" else "h3_generate"
    binary = find_binary(bin_name, args.bin_dir)

    subprocess.run([str(binary), str(req_path)], check=True)
    mp4 = mux_mp4(out, args.width, args.height, args.frames, driving)
    print(f"Wrote {mp4}")


if __name__ == "__main__":
    main()
