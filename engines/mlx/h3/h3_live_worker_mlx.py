#!/usr/bin/env python3
"""LocAvatar --live-worker adapter backed by pure-MLX SenseNova-Realita-V1.0 (H3).

Speaks the exact newline-delimited JSON + raw RGB24 + 48 kHz stereo s16le PCM
protocol expected by `apps/web/server/vidu_live.py --engine-type h3`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.media_io import load_audio_pcm_f32
from engines.mlx.h3.pipeline import (
    H3RealitaSessionMLX,
    OFFICIAL_REFA2V_GLOBAL_PROMPT,
    OFFICIAL_REFA2V_MOTION_PROMPT,
    resolve_h3_paths,
)


FPS = 24
PCM_RATE = 48000
PCM_SAMPLES_PER_FRAME = PCM_RATE // FPS  # 2000 stereo samples/frame
MAX_WINDOW_FRAMES = 12


def _log(msg: str) -> None:
    sys.stderr.write(f"[h3-mlx-live-worker] {msg}\n")
    sys.stderr.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="LocAvatar H3 SenseNova-Realita MLX Live Worker")
    parser.add_argument("--live-worker", action="store_true")
    parser.add_argument("--model-root", "--models", dest="models", type=Path, default=None)
    parser.add_argument("--dit", type=Path, default=None)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--avatar-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--nanovsr", type=Path, default=None)
    parser.add_argument("--upscale", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--output", type=Path, default=None, help="Scratch / condition cache dir")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--reuse-last-step-kv", action="store_true")
    args, _unknown = parser.parse_known_args()

    width, height = int(args.avatar_size[0]), int(args.avatar_size[1])
    paths = resolve_h3_paths(model_root=args.models, dit_override=args.dit, nanovsr_override=args.nanovsr)
    use_sr = args.upscale > 1 and paths.nanovsr is not None
    out_w = width * args.upscale if use_sr else width
    out_h = height * args.upscale if use_sr else height

    cache_dir = (args.output / "h3_cond_cache") if args.output else None
    session = H3RealitaSessionMLX(paths, condition_cache_dir=cache_dir, upscale=args.upscale if use_sr else 1)

    # Warm portrait + Qwen3-VL condition & load resident DiT + FAST8 VAE before signaling ready
    _log(f"Warming H3 MLX live worker: base={width}x{height} out={out_w}x{out_h}")
    session.prepare_conditions(
        image_path=args.image,
        prompt=args.prompt or OFFICIAL_REFA2V_GLOBAL_PROMPT,
        motion_prompt=OFFICIAL_REFA2V_MOTION_PROMPT,
        seed=42,
    )
    session._ensure_dit_loaded()
    session._ensure_decoders_loaded()
    _log("Ready")

    sys.stdout.write(json.dumps({
        "event": "ready", "width": out_w, "height": out_h,
        "fps": FPS, "sample_rate": PCM_RATE, "channels": 2,
    }) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd") or req.get("command") or "generate"
        if cmd in ("quit", "exit", "shutdown"):
            break

        req_id = req.get("id", "")
        if "cancel" in req:
            continue
        quiet = bool(req.get("quiet", False)) or ("audio" not in req) or not req.get("audio")
        duration = float(req.get("duration", 0.0))
        seed = int(req.get("seed", 42))

        t0 = time.perf_counter()
        if quiet:
            duration = max(1.0, duration if duration > 0 else 3.0)
            pcm_48k = np.zeros((2, int(round(duration * PCM_RATE))), dtype=np.float32)
            # Write silent 32k wav for RefA2V driving audio
            silent_wav = (args.output or Path("/tmp")) / f"h3_silent_{req_id}.wav"
            from engines.mlx.common.media_io import write_wav_f32
            write_wav_f32(silent_wav, np.zeros((2, int(round(duration * 32000))), dtype=np.float32), sample_rate=32000)
            audio_path = silent_wav
        else:
            audio_path = Path(req["audio"])
            pcm_48k = load_audio_pcm_f32(audio_path, sample_rate=PCM_RATE, channels=2, duration=duration if duration > 0 else None)
            if duration <= 0:
                duration = max(1.0, pcm_48k.shape[-1] / float(PCM_RATE))
        target_frames = max(22, int(round(duration * FPS)))

        # Pad 48 kHz stereo PCM to cover aligned frames
        pcm_s16 = np.clip(np.round(pcm_48k.T * 32767.0), -32768, 32767).astype("<i2")
        emitted = 0

        def on_chunk(_idx: int, rgb_u8: np.ndarray, _stats: dict[str, float]) -> None:
            nonlocal emitted
            rem = target_frames - emitted
            if rem <= 0:
                return
            chunk = rgb_u8[:rem]
            # Emit in <= MAX_WINDOW_FRAMES sub-windows for vidu_live.py compatibility
            pos = 0
            while pos < chunk.shape[0]:
                sub = chunk[pos : pos + MAX_WINDOW_FRAMES]
                cnt = int(sub.shape[0])
                s_start = emitted * PCM_SAMPLES_PER_FRAME
                s_end = (emitted + cnt) * PCM_SAMPLES_PER_FRAME
                pcm_buf = np.zeros((cnt * PCM_SAMPLES_PER_FRAME, 2), dtype="<i2")
                if s_start < len(pcm_s16):
                    avail = min(len(pcm_s16) - s_start, len(pcm_buf))
                    pcm_buf[:avail] = pcm_s16[s_start : s_start + avail]
                rgb_bytes = np.ascontiguousarray(sub).tobytes()
                pcm_bytes = np.ascontiguousarray(pcm_buf).tobytes()
                ev = {
                    "event": "frames", "id": req_id, "count": cnt,
                    "width": out_w, "height": out_h,
                    "rgb_bytes": len(rgb_bytes), "pcm_bytes": len(pcm_bytes),
                }
                sys.stdout.write(json.dumps(ev) + "\n")
                sys.stdout.flush()
                sys.stdout.buffer.write(rgb_bytes)
                sys.stdout.buffer.write(pcm_bytes)
                sys.stdout.buffer.flush()
                emitted += cnt
                pos += cnt

        session.generate(
            image_path=args.image,
            width=width,
            height=height,
            frames=target_frames,
            driving_audio_path=audio_path,
            prompt=args.prompt,
            steps=args.steps,
            seed=seed,
            reuse_last_step_kv=args.reuse_last_step_kv,
            on_chunk_rgb=on_chunk,
        )

        sys.stdout.write(json.dumps({
            "event": "done", "id": req_id, "frames": emitted, "seconds": round(time.perf_counter() - t0, 3),
        }) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
