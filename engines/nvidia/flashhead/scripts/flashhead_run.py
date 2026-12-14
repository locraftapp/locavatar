#!/usr/bin/env python3
"""Standalone CLI & benchmark runner for SoulX-FlashHead-1.3B Lite in LocAvatar.

Supports:
  - Native 512x512 @ 25 fps streaming or one-shot audio encoding
  - Optional GPU NanoVSR 2x super-resolution (512x512 -> 1024x1024)
  - Optional FP8 GEMM (--fp8) and torch.compile (--no-compile to disable)
  - Detailed per-stage timing (audio, DiT, VAE decode, color, VAE encode, SR) and peak VRAM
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


def load_audio_16k_mono(audio_path: Path, max_duration: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(audio_path)]
    if max_duration is not None and max_duration > 0:
        cmd += ["-t", f"{max_duration:.4f}"]
    cmd += ["-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype="<f4").copy()


def encode_mp4_from_rgb(
    rgb_chunks: list[np.ndarray],
    out_mp4: Path,
    audio_path: Path,
    fps: int,
    max_duration: float | None = None,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb_chunks[0].shape[1], rgb_chunks[0].shape[2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(audio_path),
    ]
    if max_duration is not None and max_duration > 0:
        cmd += ["-t", f"{max_duration:.4f}"]
    cmd += [
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for chunk in rgb_chunks:
        proc.stdin.write(np.ascontiguousarray(chunk, dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=None, help="SoulX-FlashHead-1_3B Lite model directory")
    parser.add_argument("--wav2vec-dir", type=Path, default=None, help="wav2vec2-base-960h directory")
    parser.add_argument("--image", type=Path, required=True, help="Condition portrait image")
    parser.add_argument("--audio", type=Path, required=True, help="Driving speech audio")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--duration", type=float, default=None, help="Optional max duration in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("stream", "once"), default="stream")
    parser.add_argument("--upscale", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fp8", action="store_true", help="Enable FP8 W8A8 GEMM for transformer blocks")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    parser.add_argument("--warmup-chunks", type=int, default=1, help="Warmup chunks before timed run (default: 1)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON benchmark report path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[flashhead] %(message)s", stream=sys.stderr)
    os.environ["FLASHHEAD_FP8"] = "1" if args.fp8 else "0"
    os.environ["FLASHHEAD_COMPILE"] = "0" if args.no_compile else "1"
    os.environ["FLASHHEAD_COMPILE_VAE"] = "0" if args.no_compile else "1"

    bundle = resolve_bundle(args.models, args.wav2vec_dir)
    import torch
    from flash_head.inference import get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    pipeline = get_pipeline(
        world_size=1,
        ckpt_dir=str(bundle.model_root),
        wav2vec_dir=str(bundle.wav2vec_dir),
        model_type="lite",
    )
    get_base_data(pipeline, cond_image_path_or_dir=str(args.image), base_seed=args.seed, use_face_crop=False)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    upscaler = None
    if args.upscale > 1:
        if bundle.nanovsr is None:
            raise FileNotFoundError("NanoVSR weights not found for --upscale 2")
        from h3_live_worker import NanoVSRGpuUpscaler
        upscaler = NanoVSRGpuUpscaler(bundle.nanovsr, device="cuda:0")

    params = get_infer_params()
    sr = int(params["sample_rate"])
    fps = int(params["tgt_fps"])
    cached_audio_dur = int(params["cached_audio_duration"])
    frame_num = int(params["frame_num"])
    motion_frames = int(params["motion_frames_num"])
    slice_len = frame_num - motion_frames  # 24 frames = 0.96s @ 25 fps
    slice_samples = slice_len * sr // fps  # 15360 samples
    cached_samples = sr * cached_audio_dur
    audio_end_idx = cached_audio_dur * fps
    audio_start_idx = audio_end_idx - frame_num

    # Warmup compile graphs so timed generation reflects true steady streaming speed
    t_warm0 = time.perf_counter()
    if args.warmup_chunks > 0:
        dummy_audio = np.zeros(cached_samples, dtype=np.float32)
        for _ in range(args.warmup_chunks):
            emb = get_audio_embedding(pipeline, dummy_audio, audio_start_idx, audio_end_idx)
            v = run_pipeline(pipeline, emb)[motion_frames:]
            if upscaler is not None:
                _ = upscaler.upscale(v.cpu().numpy().astype(np.uint8).tobytes(), v.shape[0], v.shape[2], v.shape[1], args.upscale)
        torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_warm0

    # Reset state + seed for clean timed run
    pipeline.generator = torch.Generator(device=pipeline.device).manual_seed(args.seed)
    pipeline.reset_person_name()
    torch.cuda.reset_peak_memory_stats()

    speech = load_audio_16k_mono(args.audio, max_duration=args.duration)
    orig_dur_s = len(speech) / float(sr)
    target_frames = max(1, int(round(orig_dur_s * fps)))

    rgb_chunks: list[np.ndarray] = []
    chunk_metrics: list[dict] = []
    total_gen_frames = 0
    ttff_s: float | None = None

    torch.cuda.synchronize()
    t_run0 = time.perf_counter()

    if args.mode == "stream":
        rem = len(speech) % slice_samples
        if rem > 0:
            speech = np.concatenate([speech, np.zeros(slice_samples - rem, dtype=np.float32)])
        slices = speech.reshape(-1, slice_samples)
        ring = collections.deque([0.0] * cached_samples, maxlen=cached_samples)

        for idx, sl in enumerate(slices):
            t_c0 = time.perf_counter()
            ring.extend(sl.tolist())
            emb = get_audio_embedding(pipeline, np.asarray(ring, dtype=np.float32), audio_start_idx, audio_end_idx)
            torch.cuda.synchronize()
            audio_s = time.perf_counter() - t_c0

            video = run_pipeline(pipeline, emb)[motion_frames:]
            st = dict(getattr(pipeline, "last_stats", {}))
            frames_u8 = video.to(dtype=torch.uint8).cpu().numpy()

            t_sr0 = time.perf_counter()
            if upscaler is not None:
                h0, w0 = frames_u8.shape[1], frames_u8.shape[2]
                out_bytes = upscaler.upscale(frames_u8.tobytes(), frames_u8.shape[0], w0, h0, args.upscale)
                frames_u8 = np.frombuffer(out_bytes, dtype=np.uint8).reshape(
                    frames_u8.shape[0], h0 * args.upscale, w0 * args.upscale, 3
                ).copy()
            sr_s = time.perf_counter() - t_sr0
            chunk_wall = time.perf_counter() - t_c0
            if ttff_s is None:
                ttff_s = time.perf_counter() - t_run0

            rgb_chunks.append(frames_u8)
            total_gen_frames += frames_u8.shape[0]
            chunk_metrics.append({
                "chunk": idx,
                "frames": int(frames_u8.shape[0]),
                "audio_s": round(audio_s, 4),
                "dit_s": round(st.get("dit_s", 0.0), 4),
                "vae_decode_s": round(st.get("vae_decode_s", 0.0), 4),
                "color_s": round(st.get("color_s", 0.0), 4),
                "vae_encode_s": round(st.get("vae_encode_s", 0.0), 4),
                "sr_s": round(sr_s, 4),
                "wall_s": round(chunk_wall, 4),
                "fps": round(frames_u8.shape[0] / max(chunk_wall, 1e-6), 2),
            })
            print(
                f"[chunk {idx:02d}] {frames_u8.shape[0]}f | wall={chunk_wall*1000:.1f}ms "
                f"(audio={audio_s*1000:.1f} dit={st.get('dit_s',0)*1000:.1f} "
                f"dec={st.get('vae_decode_s',0)*1000:.1f} enc={st.get('vae_encode_s',0)*1000:.1f} "
                f"sr={sr_s*1000:.1f}) -> {frames_u8.shape[0]/max(chunk_wall,1e-6):.2f} fps",
                file=sys.stderr,
                flush=True,
            )
    else:
        frame_samples = frame_num * sr // fps
        if len(speech) < frame_samples:
            speech = np.concatenate([speech, np.zeros(frame_samples - len(speech), dtype=np.float32)])
        rem = (len(speech) - frame_samples) % slice_samples
        if rem > 0:
            speech = np.concatenate([speech, np.zeros(slice_samples - rem, dtype=np.float32)])
        t_a0 = time.perf_counter()
        emb_all = get_audio_embedding(pipeline, speech)
        torch.cuda.synchronize()
        audio_all_s = time.perf_counter() - t_a0
        n_chunks = max(1, (emb_all.shape[1] - frame_num) // slice_len + 1)
        for idx in range(n_chunks):
            start = idx * slice_len
            end = start + frame_num
            if end > emb_all.shape[1]:
                break
            t_c0 = time.perf_counter()
            emb = emb_all[:, start:end].contiguous()
            video = run_pipeline(pipeline, emb)
            if idx > 0:
                video = video[motion_frames:]
            st = dict(getattr(pipeline, "last_stats", {}))
            frames_u8 = video.to(dtype=torch.uint8).cpu().numpy()
            t_sr0 = time.perf_counter()
            if upscaler is not None:
                h0, w0 = frames_u8.shape[1], frames_u8.shape[2]
                out_bytes = upscaler.upscale(frames_u8.tobytes(), frames_u8.shape[0], w0, h0, args.upscale)
                frames_u8 = np.frombuffer(out_bytes, dtype=np.uint8).reshape(
                    frames_u8.shape[0], h0 * args.upscale, w0 * args.upscale, 3
                ).copy()
            sr_s = time.perf_counter() - t_sr0
            chunk_wall = time.perf_counter() - t_c0
            if ttff_s is None:
                ttff_s = time.perf_counter() - t_run0
            rgb_chunks.append(frames_u8)
            total_gen_frames += frames_u8.shape[0]
            chunk_metrics.append({
                "chunk": idx,
                "frames": int(frames_u8.shape[0]),
                "audio_s": round(audio_all_s if idx == 0 else 0.0, 4),
                "dit_s": round(st.get("dit_s", 0.0), 4),
                "vae_decode_s": round(st.get("vae_decode_s", 0.0), 4),
                "color_s": round(st.get("color_s", 0.0), 4),
                "vae_encode_s": round(st.get("vae_encode_s", 0.0), 4),
                "sr_s": round(sr_s, 4),
                "wall_s": round(chunk_wall, 4),
                "fps": round(frames_u8.shape[0] / max(chunk_wall, 1e-6), 2),
            })

    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - t_run0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)

    # Trim final frames to match exact requested audio duration
    all_frames = np.concatenate(rgb_chunks, axis=0)[:target_frames]
    encode_mp4_from_rgb([all_frames], args.out, args.audio, fps=fps, max_duration=orig_dur_s)

    steady_chunks = chunk_metrics[1:] if len(chunk_metrics) > 1 else chunk_metrics
    steady_fps = sum(c["frames"] for c in steady_chunks) / max(sum(c["wall_s"] for c in steady_chunks), 1e-6)
    e2e_fps = total_gen_frames / max(total_wall_s, 1e-6)
    out_h, out_w = all_frames.shape[1], all_frames.shape[2]

    summary = {
        "engine": "soulx-flashhead-lite",
        "gpu": torch.cuda.get_device_name(0),
        "mode": args.mode,
        "fp8": args.fp8,
        "compile": not args.no_compile,
        "upscale": args.upscale,
        "output_size": f"{out_w}x{out_h}",
        "fps_target": fps,
        "audio_duration_s": round(orig_dur_s, 3),
        "generated_frames": int(total_gen_frames),
        "saved_frames": int(all_frames.shape[0]),
        "load_s": round(load_s, 3),
        "warmup_s": round(warmup_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "ttff_s": round(ttff_s or total_wall_s, 4),
        "e2e_fps": round(e2e_fps, 2),
        "steady_fps": round(steady_fps, 2),
        "peak_vram_alloc_mib": round(peak_vram_mib, 1),
        "peak_vram_reserved_mib": round(peak_reserved_mib, 1),
        "mean_chunk_ms": round(1000.0 * sum(c["wall_s"] for c in steady_chunks) / max(len(steady_chunks), 1), 1),
        "mean_dit_ms": round(1000.0 * sum(c["dit_s"] for c in steady_chunks) / max(len(steady_chunks), 1), 1),
        "mean_vae_dec_ms": round(1000.0 * sum(c["vae_decode_s"] for c in steady_chunks) / max(len(steady_chunks), 1), 1),
        "mean_vae_enc_ms": round(1000.0 * sum(c["vae_encode_s"] for c in steady_chunks) / max(len(steady_chunks), 1), 1),
        "mean_sr_ms": round(1000.0 * sum(c["sr_s"] for c in steady_chunks) / max(len(steady_chunks), 1), 1),
        "output_mp4": str(args.out),
        "chunks": chunk_metrics,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "chunks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
