#!/usr/bin/env python3
"""LocAvatar --live-worker adapter backed by SoulX-FlashHead-1.3B Lite.

Speaks the exact newline-delimited JSON + raw RGB24 + 48 kHz stereo s16le PCM
protocol expected by `apps/web/server/vidu_live.py` (24 FPS output, <=12 frames
per window, instant barge-in cancellation between 0.96s chunks).

Runs FlashHead Lite natively at 512x512 @ 25 fps, resamples timestamps 25->24 fps
with zero cumulative A/V lip-sync drift, optionally applies GPU NanoVSR 2x
super-resolution, and fits cleanly to the exact target Web UI geometry.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[3]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
H3_SCRIPTS_DIR = REPO_ROOT / "engines" / "nvidia" / "h3" / "scripts"
if str(H3_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS_DIR))

from flashhead_bundle import resolve_bundle

OUT_FPS = 24
PCM_RATE = 48000
PCM_SAMPLES_PER_FRAME = PCM_RATE // OUT_FPS  # 2000 stereo samples -> 8000 bytes/frame
PCM_BYTES_PER_FRAME = PCM_SAMPLES_PER_FRAME * 4
MAX_WINDOW_FRAMES = 12  # vidu_live.py enforces 0 < count <= 13


def log(msg: str) -> None:
    sys.stderr.write(f"[flashhead-live-worker] {msg}\n")
    sys.stderr.flush()


def emit_json(obj: dict) -> None:
    sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def decode_audio_tracks(audio_path: Path | None, duration_s: float, out_frames: int) -> tuple[np.ndarray, bytes]:
    """Return (mono_16k_f32 [S], interleaved_48k_s16le bytes for out_frames)."""
    s16 = max(16000, int(math.ceil(duration_s * 16000.0)))
    mono16 = np.zeros(s16, dtype="<f4")
    pcm48_bytes = bytes(out_frames * PCM_BYTES_PER_FRAME)

    if audio_path is None or not audio_path.is_file():
        return mono16, pcm48_bytes

    raw16 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", f"{duration_s:.4f}",
            "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "-",
        ]
    )
    arr16 = np.frombuffer(raw16, dtype="<f4")
    n16 = min(len(arr16), s16)
    if n16 > 0:
        mono16[:n16] = arr16[:n16]

    raw48 = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path), "-t", f"{duration_s:.4f}",
            "-map", "0:a:0", "-ar", str(PCM_RATE), "-ac", "2", "-f", "s16le", "-",
        ]
    )
    need48 = out_frames * PCM_BYTES_PER_FRAME
    if len(raw48) >= need48:
        pcm48_bytes = raw48[:need48]
    else:
        pcm48_bytes = raw48 + bytes(need48 - len(raw48))
    return mono16, pcm48_bytes


def fit_frames_to_target(frames_tchw, out_w: int, out_h: int):
    """Aspect-preserving center-crop + bilinear resize on GPU from [T, 3, H, W] -> [T, out_h, out_w, 3] uint8."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = frames_tchw.shape
    if h != out_h or w != out_w:
        # Center-crop source to match target aspect ratio before scaling so faces never stretch
        src_ar = w / float(h)
        dst_ar = out_w / float(out_h)
        if abs(src_ar - dst_ar) > 1e-3:
            if src_ar > dst_ar:
                crop_w = max(1, int(round(h * dst_ar)))
                x0 = (w - crop_w) // 2
                frames_tchw = frames_tchw[:, :, :, x0 : x0 + crop_w]
            else:
                crop_h = max(1, int(round(w / dst_ar)))
                y0 = (h - crop_h) // 2
                frames_tchw = frames_tchw[:, :, y0 : y0 + crop_h, :]
        frames_tchw = F.interpolate(frames_tchw, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return frames_tchw.clamp(0.0, 255.0).to(dtype=torch.uint8).permute(0, 2, 3, 1).contiguous()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-worker", action="store_true")
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--wav2vec-dir", type=Path, default=None)
    parser.add_argument("--s3-models", type=Path, default=None)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--avatar-size", type=int, nargs=2, default=[512, 512], metavar=("W", "H"))
    parser.add_argument("--upscale", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/web-flashhead"))
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--prompt", type=str, default="")  # accepted for protocol parity
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[flashhead-live-worker] %(message)s", stream=sys.stderr)
    os.environ["FLASHHEAD_FP8"] = "1" if args.fp8 else "0"
    os.environ["FLASHHEAD_COMPILE"] = "0" if args.no_compile else "1"
    os.environ["FLASHHEAD_COMPILE_VAE"] = "0" if args.no_compile else "1"

    base_w, base_h = int(args.avatar_size[0]), int(args.avatar_size[1])
    out_w = base_w * args.upscale
    out_h = base_h * args.upscale
    args.output.mkdir(parents=True, exist_ok=True)

    bundle = resolve_bundle(args.model_root, args.wav2vec_dir, args.s3_models)
    import torch
    from flash_head.inference import get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline

    t0 = time.monotonic()
    log(f"Loading SoulX-FlashHead Lite from {bundle.model_root} (wav2vec={bundle.wav2vec_dir}, fp8={args.fp8}, compile={not args.no_compile})")
    pipeline = get_pipeline(
        world_size=1,
        ckpt_dir=str(bundle.model_root),
        wav2vec_dir=str(bundle.wav2vec_dir),
        model_type="lite",
    )
    get_base_data(pipeline, cond_image_path_or_dir=str(args.image), base_seed=42, use_face_crop=False)

    upscaler = None
    if args.upscale > 1 and bundle.nanovsr is not None:
        from h3_live_worker import NanoVSRGpuUpscaler
        log(f"Loading GPU NanoVSR 2x upscaler from {bundle.nanovsr}")
        upscaler = NanoVSRGpuUpscaler(bundle.nanovsr, device="cuda:0")

    params = get_infer_params()
    sr = int(params["sample_rate"])
    model_fps = int(params["tgt_fps"])  # 25
    cached_audio_dur = int(params["cached_audio_duration"])
    frame_num = int(params["frame_num"])  # 33
    motion_frames = int(params["motion_frames_num"])  # 9
    slice_len = frame_num - motion_frames  # 24 frames @ 25 fps = 0.96 s
    slice_samples = slice_len * sr // model_fps  # 15360 samples
    cached_samples = sr * cached_audio_dur
    audio_end_idx = cached_audio_dur * model_fps
    audio_start_idx = audio_end_idx - frame_num

    # Warmup 1 chunk so torch.compile completes before signaling ready
    dummy_ring = np.zeros(cached_samples, dtype=np.float32)
    emb = get_audio_embedding(pipeline, dummy_ring, audio_start_idx, audio_end_idx)
    v = run_pipeline(pipeline, emb)[motion_frames:]
    if upscaler is not None:
        u8 = v.to(dtype=torch.uint8).cpu().numpy()
        _ = upscaler.upscale(u8.tobytes(), u8.shape[0], u8.shape[2], u8.shape[1], args.upscale)
    torch.cuda.synchronize()
    pipeline.reset_person_name()

    log(f"Ready in {time.monotonic() - t0:.2f}s | output={out_w}x{out_h}@{OUT_FPS}fps (model 512x512@{model_fps}fps)")
    emit_json({"event": "ready", "width": out_w, "height": out_h, "fps": OUT_FPS})

    # Stdin reader thread so {"cancel": id} interrupts cleanly between chunks
    req_queue: collections.deque[dict] = collections.deque()
    cond = threading.Condition()
    cancel_ids: set[int] = set()
    eof = False

    def stdin_loop() -> None:
        nonlocal eof
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            with cond:
                if "cancel" in msg:
                    cancel_ids.add(int(msg["cancel"]))
                else:
                    req_queue.append(msg)
                    cond.notify_all()
        with cond:
            eof = True
            cond.notify_all()

    reader = threading.Thread(target=stdin_loop, daemon=True)
    reader.start()

    while True:
        with cond:
            while not req_queue and not eof:
                cond.wait()
            if not req_queue and eof:
                break
            req = req_queue.popleft()

        req_id = int(req.get("id", 0))
        duration_s = max(0.5, float(req.get("duration", 2.0)))
        quiet = bool(req.get("quiet", False))
        seed = int(req.get("seed", 42))
        audio_arg = req.get("audio")
        audio_path = Path(audio_arg) if (audio_arg and not quiet) else None
        target_out_frames = max(1, int(round(duration_s * OUT_FPS)))

        t_req0 = time.monotonic()
        first_window_s: float | None = None
        emitted_out_frames = 0
        cancelled = False

        try:
            mono16, pcm48_bytes = decode_audio_tracks(audio_path, duration_s, target_out_frames)
            need_model_frames = int(math.ceil(target_out_frames * (model_fps / float(OUT_FPS))))
            n_chunks = max(1, int(math.ceil(need_model_frames / float(slice_len))))
            total_samples = n_chunks * slice_samples
            if len(mono16) < total_samples:
                mono16 = np.concatenate([mono16, np.zeros(total_samples - len(mono16), dtype=np.float32)])
            slices = mono16[:total_samples].reshape(n_chunks, slice_samples)

            pipeline.generator = torch.Generator(device=pipeline.device).manual_seed(seed)
            pipeline.reset_person_name()
            ring = collections.deque([0.0] * cached_samples, maxlen=cached_samples)

            model_frame_offset = 0  # global 25-fps frame index produced so far

            for chunk_idx in range(n_chunks):
                with cond:
                    if req_id in cancel_ids:
                        cancelled = True
                        break

                ring.extend(slices[chunk_idx].tolist())
                emb = get_audio_embedding(pipeline, np.asarray(ring, dtype=np.float32), audio_start_idx, audio_end_idx)
                # video: [24, 512, 512, 3] float32 in [0, 255] on GPU
                video_thwc = run_pipeline(pipeline, emb)[motion_frames:]
                n_mod = int(video_thwc.shape[0])

                # Exact timestamp resampling 25 fps -> 24 fps with zero cumulative A/V drift
                pick_local: list[int] = []
                while emitted_out_frames + len(pick_local) < target_out_frames:
                    out_idx = emitted_out_frames + len(pick_local)
                    src_global = int(round(out_idx * (model_fps / float(OUT_FPS))))
                    if src_global >= model_frame_offset + n_mod:
                        break
                    local_idx = max(0, min(n_mod - 1, src_global - model_frame_offset))
                    pick_local.append(local_idx)

                model_frame_offset += n_mod
                if not pick_local:
                    continue

                sel = video_thwc[pick_local]  # [K, 512, 512, 3]
                if upscaler is not None:
                    u8_512 = sel.clamp(0.0, 255.0).to(dtype=torch.uint8).cpu().numpy()
                    sr_w = u8_512.shape[2] * args.upscale
                    sr_h = u8_512.shape[1] * args.upscale
                    sr_bytes = upscaler.upscale(u8_512.tobytes(), u8_512.shape[0], u8_512.shape[2], u8_512.shape[1], args.upscale)
                    if sr_w == out_w and sr_h == out_h:
                        out_u8 = np.frombuffer(sr_bytes, dtype=np.uint8).reshape(u8_512.shape[0], out_h, out_w, 3)
                    else:
                        sr_tchw = torch.from_numpy(
                            np.frombuffer(sr_bytes, dtype=np.uint8).reshape(u8_512.shape[0], sr_h, sr_w, 3).copy()
                        ).to(device=pipeline.device, dtype=torch.float32).permute(0, 3, 1, 2)
                        out_u8 = fit_frames_to_target(sr_tchw, out_w, out_h).cpu().numpy()
                else:
                    tchw = sel.permute(0, 3, 1, 2).contiguous()
                    out_u8 = fit_frames_to_target(tchw, out_w, out_h).cpu().numpy()

                # Emit in <=12-frame windows as required by vidu_live.py
                pos = 0
                total_k = out_u8.shape[0]
                while pos < total_k:
                    cnt = min(MAX_WINDOW_FRAMES, total_k - pos)
                    rgb_bytes = out_u8[pos : pos + cnt].tobytes()
                    pcm_start = emitted_out_frames * PCM_BYTES_PER_FRAME
                    pcm_slice = pcm48_bytes[pcm_start : pcm_start + cnt * PCM_BYTES_PER_FRAME]
                    if first_window_s is None:
                        first_window_s = time.monotonic() - t_req0
                    emit_json({
                        "event": "frames",
                        "id": req_id,
                        "count": cnt,
                        "rgb_bytes": len(rgb_bytes),
                        "pcm_bytes": len(pcm_slice),
                    })
                    sys.stdout.buffer.write(rgb_bytes)
                    sys.stdout.buffer.write(pcm_slice)
                    sys.stdout.buffer.flush()
                    emitted_out_frames += cnt
                    pos += cnt

            wall = time.monotonic() - t_req0
            if cancelled:
                emit_json({
                    "event": "cancelled",
                    "id": req_id,
                    "frames": emitted_out_frames,
                    "seconds": round(wall, 4),
                    "first_window_seconds": round(first_window_s or wall, 4),
                })
            else:
                emit_json({
                    "event": "done",
                    "id": req_id,
                    "frames": emitted_out_frames,
                    "seconds": round(wall, 4),
                    "first_window_seconds": round(first_window_s or wall, 4),
                })
                log(
                    f"req={req_id} done | {emitted_out_frames}f in {wall:.2f}s "
                    f"({emitted_out_frames/max(wall,1e-6):.1f} fps) | ttff={(first_window_s or wall):.2f}s"
                )
        except Exception as exc:
            log(f"req={req_id} error: {exc!r}")
            emit_json({"event": "error", "id": req_id, "message": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
