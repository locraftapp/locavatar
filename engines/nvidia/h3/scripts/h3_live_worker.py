#!/usr/bin/env python3
"""LocAvatar --live-worker adapter backed by native `h3_stream_daemon --daemon`.

Speaks the exact newline-delimited JSON + raw RGB24 + 48 kHz stereo s16le PCM
protocol expected by `apps/web/server/vidu_live.py`, allowing LocAvatar's live
WebRTC/WebSocket demo to run SenseNova-Realita-V1.0 (H3) alongside Vidu-S3.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from h3_bundle import DEFAULT_H3_MODEL_ROOT, resolve_bundle
from h3_references import prepare as prepare_refs
from h3_run import find_binary
from h3_tokenizer import configure as configure_tokenizer

FPS = 24
PCM_RATE = 48000
PCM_SAMPLES_PER_FRAME = PCM_RATE // FPS  # 2000 stereo frames -> 8000 bytes/frame
PCM_BYTES_PER_FRAME = PCM_SAMPLES_PER_FRAME * 4
MAX_WINDOW_FRAMES = 12  # vidu_live.py enforces 0 < count <= 13


def log(msg: str) -> None:
    sys.stderr.write(f"[h3-live-worker] {msg}\n")
    sys.stderr.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def emit_json(obj: dict) -> None:
    sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def decode_audio_tracks(audio_path: Path | None, total_frames: int) -> tuple[np.ndarray, bytes]:
    """Return (planar_32k_f32 [2, S], interleaved_48k_s16le bytes for total_frames)."""
    dur = total_frames / float(FPS)
    s32 = (math.ceil(dur * 32000.0) + 799) // 800 * 800
    planar32 = np.zeros((2, s32), dtype="<f4")
    pcm48_bytes = bytes(total_frames * PCM_BYTES_PER_FRAME)

    if audio_path is None or not audio_path.is_file():
        return planar32, pcm48_bytes

    raw32 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    arr32 = np.frombuffer(raw32, dtype="<f4").reshape(-1, 2)
    n32 = min(len(arr32), s32)
    if n32 > 0:
        planar32[:, :n32] = arr32[:n32].T

    raw48 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", str(PCM_RATE), "-ac", "2", "-f", "s16le", "-",
        ]
    )
    need48 = total_frames * PCM_BYTES_PER_FRAME
    if len(raw48) >= need48:
        pcm48_bytes = raw48[:need48]
    else:
        pcm48_bytes = raw48 + bytes(need48 - len(raw48))
    return planar32, pcm48_bytes


def upscale_rgb_frames(rgb: bytes, count: int, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    stride = src_w * src_h * 3
    out = bytearray(count * dst_w * dst_h * 3)
    dst_stride = dst_w * dst_h * 3
    for i in range(count):
        im = Image.frombytes("RGB", (src_w, src_h), rgb[i * stride:(i + 1) * stride])
        up = im.resize((dst_w, dst_h), Image.Resampling.BILINEAR)
        out[i * dst_stride:(i + 1) * dst_stride] = up.tobytes()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live-worker", action="store_true", help="Accepted for CLI parity with vidu_generate")
    ap.add_argument("--model-root", type=Path, default=DEFAULT_H3_MODEL_ROOT)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--avatar-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prompt", default="A realistic portrait of a person looking naturally at the camera.")
    ap.add_argument("--daemon-bin", type=Path, default=None)
    ap.add_argument("--h3-variant", default="nvfp4-dwd")
    ap.add_argument("--h3-lora", default=None)
    ap.add_argument("--h3-steps", type=int, default=2)
    ap.add_argument("--h3-schedule", default="piflow")
    ap.add_argument("--h3-sampler", default="euler")
    ap.add_argument("--h3-math-mode", default="auto")
    ap.add_argument("--h3-attention", default="sage-int8")
    # Accept and ignore vidu-s3 specific flags gracefully if forwarded
    ap.add_argument("--nanovsr", type=Path, default=None)
    ap.add_argument("--weight-cache", type=Path, default=None)
    args, _unknown = ap.parse_known_args()

    from tokenizers import Tokenizer

    width, height = int(args.avatar_size[0]), int(args.avatar_size[1])
    # H3 requires width/height divisible by 32
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"H3 avatar size must be divisible by 32, got {width}x{height}")
    scale = max(1, int(args.upscale))
    out_w, out_h = width * scale, height * scale

    bundle = resolve_bundle(args.model_root, variant=args.h3_variant, lora=args.h3_lora, vae="fast8")
    math_mode = args.h3_math_mode
    if math_mode == "auto":
        math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"

    daemon_bin = args.daemon_bin.resolve() if args.daemon_bin else find_binary("h3_stream_daemon")
    work_dir = args.output.resolve() / "h3-live-session"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Prepare portrait visual condition & tokens once for this worker lifetime
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))
    raw_prompt = args.prompt.strip()
    if "no subtitles" not in raw_prompt.lower():
        raw_prompt = f"{raw_prompt} Clean natural video with no text, no captions, and no subtitles."
    base_prompt = f"<Picture 1> {raw_prompt}" if "<Picture 1>" not in raw_prompt else raw_prompt

    class RefArgs:
        pass

    ra = RefArgs()
    ra.first_frame = None
    ra.last_frame = None
    ra.reference = [args.image.resolve()]
    ra.reference_video = []
    ra.reference_audio = []
    ra.reference_max_pixels = 262144
    ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 30.0
    ra.width = width
    ra.height = height
    ra.frames = 17
    ra.schedule = args.h3_schedule
    ra.prompt = base_prompt
    ra.ic = False

    base_request: dict = {
        "prompt": base_prompt,
        "width": width,
        "height": height,
        "fps": FPS,
        "steps": args.h3_steps,
        "schedule": args.h3_schedule,
        "sampler": args.h3_sampler,
        "video_shift": 12.0 if args.h3_schedule == "piflow" else 5.0,
        "audio_shift": 3.0,
        "pi_max_raw_t": 1.0,
        "pi_final_step_size_scale": 0.5,
        "math_mode": math_mode,
        "attention_backend": args.h3_attention,
        "qwen_weight_loading": "mmap",
        "video_vae_tile_size": 16,
        "dit_weight_cache_mib": 20480,
        "dit_weight_cache_reserve_mib": 1024,
        "mlp_chunk_rows": 0,
        "force_vae": False,
        "driving_audio": True,
        "stream_chunks": True,
        "skip_disk_rgb": True,
        "output_dir": str(work_dir),
        "models": bundle.to_engine_models_dict(include_audio_vae=True),
    }
    if bundle.lora is not None:
        base_request["loras"] = [{"path": str(bundle.lora), "strength": 1.0}]

    provenance: dict = {}
    prepare_refs(ra, work_dir, tok, base_request, provenance, sha256_file)
    session_key = hashlib.sha256(
        json.dumps(
            {
                "image": sha256_file(args.image.resolve()),
                "prompt": base_prompt,
                "dit": str(bundle.dit),
                "lora": str(bundle.lora) if bundle.lora else "",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    base_request["session_cache_key"] = session_key

    # Launch persistent h3_stream_daemon
    log(f"Starting {daemon_bin} with DiT={bundle.dit.name} ({math_mode}), {width}x{height} -> {out_w}x{out_h}")
    daemon = subprocess.Popen(
        [str(daemon_bin), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )
    assert daemon.stdin is not None and daemon.stdout is not None

    # Verify daemon alive
    daemon.stdin.write(b'{"cmd":"ping"}\n')
    daemon.stdin.flush()
    pong_line = daemon.stdout.readline()
    if not pong_line:
        raise RuntimeError("h3_stream_daemon exited during startup")
    log(f"Daemon ping ok: {pong_line.decode('utf-8', errors='replace').strip()}")

    # Track cancellation requests asynchronously from parent stdin
    cancel_lock = threading.Lock()
    cancelled_ids: set[int] = set()
    req_queue: list[dict | None] = []
    req_cond = threading.Condition()

    def stdin_reader() -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "cancel" in msg:
                with cancel_lock:
                    cancelled_ids.add(int(msg["cancel"]))
                continue
            with req_cond:
                req_queue.append(msg)
                req_cond.notify()
        with req_cond:
            req_queue.append(None)
            req_cond.notify()

    reader_thread = threading.Thread(target=stdin_reader, daemon=True)
    reader_thread.start()

    emit_json({"event": "ready", "width": out_w, "height": out_h, "fps": FPS})

    try:
        while True:
            with req_cond:
                while not req_queue:
                    req_cond.wait()
                req = req_queue.pop(0)
            if req is None:
                break

            req_id = int(req.get("id", 0))
            duration = float(req.get("duration", 2.0))
            quiet = bool(req.get("quiet", False))
            seed = int(req.get("seed", 42))
            audio_path = Path(req["audio"]) if req.get("audio") else None

            target_frames = max(1, int(round(duration * FPS)))
            # Round up to 17-frame H3 DWD chunk boundary
            h3_frames = max(17, ((target_frames + 16) // 17) * 17)

            t0 = time.monotonic()
            planar32, pcm48_bytes = decode_audio_tracks(None if quiet else audio_path, h3_frames)
            pcm_file = work_dir / f"turn_{req_id}.pcm.f32"
            pcm_file.write_bytes(planar32.tobytes())

            motion = (
                "Locked tripod portrait facing the camera, gentle natural breathing and subtle blinks, "
                "accurate lip-sync matching the driving audio, clean frame with no text or subtitles."
            )
            turn_req = dict(base_request)
            turn_req["frames"] = h3_frames
            turn_req["seed"] = seed
            turn_req["source_audio_pcm"] = str(pcm_file)
            turn_req["motion_prompt"] = motion
            turn_req["motion_tokens"] = tok.encode(motion, add_special_tokens=False).ids

            daemon.stdin.write((json.dumps({"cmd": "run_request", "request": turn_req}) + "\n").encode("utf-8"))
            daemon.stdin.flush()

            sent_frames = 0
            was_cancelled = False
            src_frame_bytes = width * height * 3

            while True:
                ev_line = daemon.stdout.readline()
                if not ev_line:
                    raise RuntimeError("h3_stream_daemon terminated unexpectedly")
                ev = json.loads(ev_line.decode("utf-8"))
                ev_type = ev.get("event")
                if ev_type == "chunk":
                    rgb_bytes_len = int(ev["rgb_bytes"])
                    chunk_frames = int(ev["frames"])
                    chunk_rgb = b""
                    remaining = rgb_bytes_len
                    buf = bytearray()
                    while remaining > 0:
                        part = daemon.stdout.read(remaining)
                        if not part:
                            raise RuntimeError("Unexpected EOF reading chunk RGB from h3_stream_daemon")
                        buf.extend(part)
                        remaining -= len(part)
                    chunk_rgb = bytes(buf)

                    with cancel_lock:
                        if req_id in cancelled_ids:
                            was_cancelled = True

                    if was_cancelled or sent_frames >= target_frames:
                        continue

                    usable = min(chunk_frames, target_frames - sent_frames)
                    offset = 0
                    while offset < usable:
                        take = min(MAX_WINDOW_FRAMES, usable - offset)
                        sub_rgb = chunk_rgb[offset * src_frame_bytes:(offset + take) * src_frame_bytes]
                        if scale > 1:
                            sub_rgb = upscale_rgb_frames(sub_rgb, take, width, height, out_w, out_h)
                        pcm_start = (sent_frames + offset) * PCM_BYTES_PER_FRAME
                        sub_pcm = pcm48_bytes[pcm_start:pcm_start + take * PCM_BYTES_PER_FRAME]
                        emit_json({
                            "event": "frames",
                            "count": take,
                            "rgb_bytes": len(sub_rgb),
                            "pcm_bytes": len(sub_pcm),
                        })
                        sys.stdout.buffer.write(sub_rgb)
                        sys.stdout.buffer.write(sub_pcm)
                        sys.stdout.buffer.flush()
                        offset += take
                    sent_frames += usable
                elif ev_type == "done" or ev.get("status") == "streaming_complete":
                    break
                else:
                    log(f"Unexpected daemon message: {ev}")

            with contextlib.suppress(OSError):
                pcm_file.unlink()

            elapsed = time.monotonic() - t0
            if was_cancelled:
                emit_json({"event": "cancelled", "frames": sent_frames})
            else:
                emit_json({"event": "done", "frames": sent_frames, "seconds": round(elapsed, 3)})
    except Exception as exc:
        log(f"Fatal error: {exc}")
        emit_json({"event": "error", "message": str(exc)})
        sys.exit(1)
    finally:
        try:
            daemon.stdin.write(b'{"cmd":"quit"}\n')
            daemon.stdin.flush()
            daemon.wait(timeout=5)
        except Exception:
            daemon.kill()


if __name__ == "__main__":
    main()
