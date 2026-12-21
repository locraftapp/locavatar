#!/usr/bin/env python3
"""LocAvatar --live-worker adapter backed by native AMD HIP `h3_stream_daemon --daemon`.

Defaults to native SenseNova-Realita-V1.0 4-step Renoise + FAST8 VAE (`nvfp4-base`)
with native gfx1151 FlashAttention BF16 WMMA and tile=16 seam-free VAE decoding.

Speaks the exact newline-delimited JSON + raw RGB24 + 48 kHz stereo s16le PCM
protocol expected by `apps/desktop/src-tauri/src/worker.rs` and `apps/web/server/vidu_live.py`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

if os.name == "nt":
    import msvcrt

    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)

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
MAX_WINDOW_FRAMES = 12  # worker.rs / vidu_live.py enforces 0 < count <= 13

# Official SenseNova-Realita structured [reference generation + audio reuse] prompt template.
OFFICIAL_REFA2V_GLOBAL_PROMPT = """subject_definitions:
<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing a candid unedited camera portrait of <Subject 1> facing the camera; it is not a literal video frame.
<Subject 1> is defined as the person in <Picture 1>, strictly preserving identical facial features, hair, clothing, headwear, veils, glasses, accessories, and background.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human speaking clearly.

summary:
[reference generation + audio reuse] An unedited raw camera portrait frames <Subject 1> in the exact fixed composition of <Picture 1> with a completely clear, unobstructed lower frame, maintaining unchanged 1:1 playback of <Audio 1>.

retention_analysis:
<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, clean unobstructed foreground and lower frame, background, and lighting remain strictly consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit, headwear, veils, glasses, and any covering or accessory remain strictly intact.
<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.

detailed_description:
[Shot 1] Static Shot. Unedited raw live camera feed directly from the lens at eye level, with a completely clear, unobstructed lower frame showing only <Subject 1>'s clothing cleanly. <Subject 1> faces the camera with relaxed posture, subtle natural breathing, and accurate lip-sync matching <Audio 1>, while strictly keeping every garment, headwear, veil, accessory, and background element from <Picture 1> completely intact.

overall_soundscape:
The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound.

non_diegetic_music:
N/A"""

OFFICIAL_REFA2V_MOTION_PROMPT = (
    "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame. "
    "<Subject 1> stays in the exact pose and framing of <Picture 1>, strictly keeping all clothing, headwear, veils, and accessories intact, "
    "with subtle breathing and accurate lip-sync matching <Audio 1>."
)

OFFICIAL_IDLE_MOTION_PROMPT = (
    "[Shot 1] Static Shot. Unedited raw camera feed with a completely clear, unobstructed lower frame in silence. "
    "<Subject 1> stays calm and relaxed in the exact pose of <Picture 1>, strictly keeping all headwear, veils, and accessories intact, "
    "with a gently closed mouth, natural breathing, and minimal head movement."
)


def log(msg: str) -> None:
    sys.stderr.write(f"[h3-live-worker] {msg}\n")
    sys.stderr.flush()


def resolve_ffmpeg() -> str:
    env_ff = os.environ.get("FFMPEG_PATH", "").strip()
    if env_ff and Path(env_ff).is_file():
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.name == "nt" and Path(r"C:\ffmpeg\bin\ffmpeg.exe").is_file():
        return r"C:\ffmpeg\bin\ffmpeg.exe"
    return "ffmpeg"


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

    ffmpeg = resolve_ffmpeg()
    raw32 = subprocess.check_output(
        [
            ffmpeg, "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    arr32 = np.frombuffer(raw32, dtype="<f4").reshape(-1, 2)
    n32 = min(len(arr32), s32)
    if n32 > 0:
        planar32[:, :n32] = arr32[:n32].T

    raw48 = subprocess.check_output(
        [
            ffmpeg, "-v", "error", "-i", str(audio_path), "-t", str(dur),
            "-map", "0:a:0", "-ar", str(PCM_RATE), "-ac", "2", "-f", "s16le", "-",
        ]
    )
    need48 = total_frames * PCM_BYTES_PER_FRAME
    if len(raw48) >= need48:
        pcm48_bytes = raw48[:need48]
    else:
        pcm48_bytes = raw48 + bytes(need48 - len(raw48))
    return planar32, pcm48_bytes


def upscale_rgb_lanczos(rgb: bytes, count: int, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    stride = src_w * src_h * 3
    out = bytearray(count * dst_w * dst_h * 3)
    dst_stride = dst_w * dst_h * 3
    for i in range(count):
        im = Image.frombytes("RGB", (src_w, src_h), rgb[i * stride : (i + 1) * stride])
        up = im.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
        out[i * dst_stride : (i + 1) * dst_stride] = up.tobytes()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live-worker", action="store_true", help="Accepted for CLI parity with vidu_generate")
    ap.add_argument("--model-root", type=Path, default=DEFAULT_H3_MODEL_ROOT)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--avatar-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--daemon-bin", type=Path, default=None)
    ap.add_argument("--h3-variant", default="nvfp4-base")
    ap.add_argument("--h3-vae", choices=("fast8", "sol24", "full", "auto"), default="fast8")
    ap.add_argument("--h3-lora", default=None)
    ap.add_argument("--h3-steps", type=int, default=4)
    ap.add_argument("--h3-schedule", default="euler")
    ap.add_argument("--h3-sampler", default="renoise")
    ap.add_argument("--h3-video-shift", type=float, default=5.0)
    ap.add_argument("--h3-math-mode", default="auto")
    ap.add_argument("--h3-attention", default="flash-bf16")
    ap.add_argument("--force-vae", action="store_true", default=False)
    ap.add_argument("--reuse-last-step-kv", action="store_true", default=False)
    ap.add_argument("--no-reuse-last-step-kv", action="store_true", default=False)
    ap.add_argument("--h3-sink-chunk-num", type=int, default=None)
    ap.add_argument("--nanovsr", type=Path, default=None)
    ap.add_argument("--weight-cache", type=Path, default=None)
    args, _unknown = ap.parse_known_args()

    from tokenizers import Tokenizer

    width, height = int(args.avatar_size[0]), int(args.avatar_size[1])
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"H3 avatar size must be divisible by 32, got {width}x{height}")
    scale = max(1, int(args.upscale))
    out_w, out_h = width * scale, height * scale

    bundle = resolve_bundle(args.model_root, variant=args.h3_variant, lora=args.h3_lora, vae=args.h3_vae)
    math_mode = args.h3_math_mode
    if math_mode == "auto":
        math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"

    # On AMD ROCm/HIP gfx1151, native BF16 WMMA FlashAttention is the supported fast backend.
    attention_backend = "flash-bf16" if args.h3_attention in ("sage-int8", "auto", "") else args.h3_attention

    is_dwd_ckpt = ("dwd" in bundle.dit.name.lower()) or (bundle.lora is not None and "dwd" in bundle.lora.name.lower())
    use_vae = args.force_vae or (not is_dwd_ckpt)
    steps = args.h3_steps
    schedule = args.h3_schedule
    sampler = args.h3_sampler
    video_shift = args.h3_video_shift
    if is_dwd_ckpt and not args.force_vae and args.h3_sampler == "renoise" and args.h3_steps == 4:
        steps, schedule, sampler, video_shift = 2, "piflow", "euler", 12.0

    daemon_bin = args.daemon_bin.resolve() if args.daemon_bin else find_binary("h3_stream_daemon")
    work_dir = args.output.resolve() / "h3-live-session"
    work_dir.mkdir(parents=True, exist_ok=True)

    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))
    base_prompt = OFFICIAL_REFA2V_GLOBAL_PROMPT
    motion_prompt = OFFICIAL_REFA2V_MOTION_PROMPT
    idle_motion_prompt = OFFICIAL_IDLE_MOTION_PROMPT

    class RefArgs:
        pass

    ra = RefArgs()
    ra.first_frame = None
    ra.last_frame = None
    ra.reference = [args.image.resolve()]
    ra.reference_video = []
    ra.reference_audio = []
    ra.reference_max_pixels = max(262144, min(width * height, 1032192))
    ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 30.0
    ra.width = width
    ra.height = height
    ra.frames = 22 if use_vae else 17
    ra.schedule = schedule
    ra.prompt = base_prompt
    ra.ic = False

    # Always use tile=16 on H3 ViT Video VAE (larger tiles cause horizontal banding/mosaic seams).
    auto_vae_tile = 16
    short_side = min(width, height)
    auto_reuse_kv = (short_side >= 480)
    use_reuse_kv = (not args.no_reuse_last_step_kv) and (args.reuse_last_step_kv or auto_reuse_kv)
    sink_chunk_num = args.h3_sink_chunk_num if args.h3_sink_chunk_num is not None else (0 if short_side >= 480 else 1)

    base_request: dict = {
        "prompt": base_prompt,
        "width": width,
        "height": height,
        "fps": FPS,
        "steps": steps,
        "schedule": schedule,
        "sampler": sampler,
        "video_shift": video_shift,
        "audio_shift": 3.0,
        "pi_max_raw_t": 1.0,
        "pi_final_step_size_scale": 0.5,
        "math_mode": math_mode,
        "attention_backend": attention_backend,
        "qwen_weight_loading": "mmap",
        "video_vae_tile_size": auto_vae_tile,
        "reuse_last_step_kv": bool(use_reuse_kv),
        "sink_chunk_num": int(sink_chunk_num),
        "dit_weight_cache_mib": 10240,
        "dit_weight_cache_reserve_mib": 6144,
        "mlp_chunk_rows": 1024,
        "force_vae": use_vae,
        "driving_audio": True,
        "stream_chunks": True,
        "skip_disk_rgb": True,
        "condition_cache_dir": str((args.output.resolve() / "h3-condition-cache")),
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
                "motion": motion_prompt,
                "dit": str(bundle.dit),
                "lora": str(bundle.lora) if bundle.lora else "",
                "steps": steps,
                "sampler": sampler,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    base_request["session_cache_key"] = session_key

    log(
        f"Starting {daemon_bin.name}: DiT={bundle.dit.name} ({math_mode}, {steps}-step {schedule}/{sampler}, "
        f"vae={'FAST8' if use_vae else 'DWD'}, attn={attention_backend}), {width}x{height} -> {out_w}x{out_h}"
    )
    daemon = subprocess.Popen(
        [str(daemon_bin), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )
    assert daemon.stdin is not None and daemon.stdout is not None

    daemon.stdin.write(b'{"cmd":"ping"}\n')
    daemon.stdin.flush()
    pong_line = daemon.stdout.readline()
    if not pong_line:
        raise RuntimeError("h3_stream_daemon exited during startup")
    log(f"Daemon ping ok: {pong_line.decode('utf-8', errors='replace').strip()}")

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
            seed = int(req.get("seed", 43))
            audio_path = Path(req["audio"]) if req.get("audio") else None

            target_frames = max(1, int(round(duration * FPS)))
            if use_vae:
                h3_frames = max(22, ((max(0, target_frames - 5) + 16) // 17) * 17 + 5)
            else:
                h3_frames = max(17, ((target_frames + 16) // 17) * 17)

            t0 = time.monotonic()
            planar32, pcm48_bytes = decode_audio_tracks(None if quiet else audio_path, h3_frames)
            pcm_file = work_dir / f"turn_{req_id}.pcm.f32"
            pcm_file.write_bytes(planar32.tobytes())

            turn_req = dict(base_request)
            turn_req["frames"] = h3_frames
            turn_req["seed"] = seed
            turn_req["source_audio_pcm"] = str(pcm_file)
            active_motion = idle_motion_prompt if quiet else motion_prompt
            turn_req["motion_prompt"] = active_motion
            turn_req["motion_tokens"] = tok.encode(active_motion, add_special_tokens=False).ids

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
                    buf = bytearray(rgb_bytes_len)
                    mv = memoryview(buf)
                    got = 0
                    while got < rgb_bytes_len:
                        n = daemon.stdout.readinto(mv[got:])
                        if not n:
                            raise RuntimeError("Unexpected EOF reading chunk RGB from h3_stream_daemon")
                        got += n
                    chunk_rgb = bytes(buf)

                    with cancel_lock:
                        if req_id in cancelled_ids:
                            was_cancelled = True

                    if was_cancelled or sent_frames >= target_frames:
                        continue

                    usable = min(chunk_frames, target_frames - sent_frames)
                    usable_rgb = chunk_rgb[: usable * src_frame_bytes]
                    if scale > 1:
                        usable_rgb = upscale_rgb_lanczos(usable_rgb, usable, width, height, out_w, out_h)

                    out_frame_bytes = out_w * out_h * 3
                    offset = 0
                    while offset < usable:
                        take = min(MAX_WINDOW_FRAMES, usable - offset)
                        sub_rgb = usable_rgb[offset * out_frame_bytes : (offset + take) * out_frame_bytes]
                        pcm_start = (sent_frames + offset) * PCM_BYTES_PER_FRAME
                        sub_pcm = pcm48_bytes[pcm_start : pcm_start + take * PCM_BYTES_PER_FRAME]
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
