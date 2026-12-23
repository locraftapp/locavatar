#!/usr/bin/env python3
"""Pure-MLX Loxi-Edit Character Swap CLI (matches `loxi_native` interface).

Accepts the exact CLI flags passed by `apps/desktop/src-tauri/src/server.rs`
and `apps/web/server/loxi_live.py`, automatically preferring pre-quantized MLX
Q8/Q4 weights when present alongside `--high` / `--low`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.loxi_edit.dit_mlx import LoxiDiTMLX
from engines.mlx.loxi_edit.wan21_vae_mlx import Wan21StreamingVAEMLX


def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_PATH") or "ffmpeg"


def _decode_video_via_ffmpeg(path: Path, width: int, height: int, max_frames: int) -> np.ndarray:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={width}:{height}"
    )
    cmd = [_ffmpeg_bin(), "-v", "error", "-i", str(path), "-vf", vf]
    if max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed reading {path}: {proc.stderr.decode('utf-8', 'replace')}")
    frame_bytes = width * height * 3
    n = len(proc.stdout) // frame_bytes
    if n <= 0:
        raise RuntimeError(f"ffmpeg returned 0 frames from {path}")
    return np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3).copy()


def _decode_ref_pad_white_via_ffmpeg(path: Path, width: int, height: int) -> np.ndarray:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bicubic,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=white"
    )
    cmd = [
        _ffmpeg_bin(),
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        vf,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed reading ref {path}: {proc.stderr.decode('utf-8', 'replace')}")
    frame_bytes = width * height * 3
    if len(proc.stdout) < frame_bytes:
        raise RuntimeError(f"ffmpeg returned short ref frame for {path}")
    return np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8).reshape(1, height, width, 3).copy()


def _write_mp4_via_ffmpeg(path: Path, rgb: np.ndarray, fps: float) -> None:
    n, height, width, _ = rgb.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_bin(),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.run(cmd, input=rgb.tobytes(), stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}: {proc.stderr.decode('utf-8', 'replace')}")


def _apply_bicubic_and_cas(frames_u8: np.ndarray, out_w: int, out_h: int, cas: float) -> np.ndarray:
    """Resize with bicubic and apply FidelityFX-style Contrast Adaptive Sharpening."""
    n, h, w, _ = frames_u8.shape
    if w != out_w or h != out_h:
        resized = np.empty((n, out_h, out_w, 3), dtype=np.uint8)
        for i in range(n):
            resized[i] = np.asarray(
                Image.fromarray(frames_u8[i]).resize((out_w, out_h), Image.Resampling.BICUBIC),
                dtype=np.uint8,
            )
        frames_u8 = resized

    if cas <= 1e-4:
        return frames_u8

    # Vectorized 5-tap CAS on MLX GPU
    img = mx.array(frames_u8, dtype=mx.float32) * (1.0 / 255.0)  # [N, H, W, 3]
    p = mx.pad(img, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")
    c = p[:, 1:-1, 1:-1, :]
    n_px = p[:, :-2, 1:-1, :]
    s_px = p[:, 2:, 1:-1, :]
    w_px = p[:, 1:-1, :-2, :]
    e_px = p[:, 1:-1, 2:, :]

    mn = mx.minimum(mx.minimum(mx.minimum(n_px, s_px), mx.minimum(w_px, e_px)), c)
    mx_v = mx.maximum(mx.maximum(mx.maximum(n_px, s_px), mx.maximum(w_px, e_px)), c)
    amp = mx.sqrt(mx.clip(mx.minimum(mn, 1.0 - mx_v) / mx.maximum(mx_v, 1e-5), 0.0, 1.0))
    peak = -1.0 / (8.0 - 3.0 * min(max(float(cas), 0.0), 1.0))
    weight = amp * peak
    out = (c + weight * (n_px + s_px + w_px + e_px)) / (1.0 + 4.0 * weight)
    out_u8 = mx.clip(mx.round(out * 255.0), 0.0, 255.0).astype(mx.uint8)
    mx.eval(out_u8)
    return np.asarray(out_u8, dtype=np.uint8)


def _resolve_stage_path(requested: Path, stage_name: str) -> Path:
    if requested.is_file() and "mlx" in requested.name.lower():
        return requested
    parent = requested.parent
    for cand_name in (
        f"loxi_{stage_name}_mlx_int8_g64.safetensors",
        f"loxi_{stage_name}_mlx_int4_g64.safetensors",
    ):
        cand = parent / cand_name
        if cand.is_file():
            return cand
    return requested


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return f"{out} (MLX Metal)"
    except Exception:
        pass
    return "Apple Silicon (MLX Metal)"


def main() -> None:
    parser = argparse.ArgumentParser(description="LocAvatar Loxi-Edit Pure-MLX Engine")
    parser.add_argument("--high", type=Path, required=True)
    parser.add_argument("--low", type=Path, required=True)
    parser.add_argument("--vae", type=Path, default=None)
    parser.add_argument("--vae-enc", type=Path, default=None)
    parser.add_argument("--vae-dec", type=Path, default=None)
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--ref-image", type=Path, required=True)
    parser.add_argument("--out-mp4", type=Path, default=None)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--out-width", type=int, default=0)
    parser.add_argument("--out-height", type=int, default=0)
    parser.add_argument("--cas", type=float, default=-1.0)
    parser.add_argument("--max-frames", type=int, default=125)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--no-sage", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--active-segments", type=str, default="")
    parser.add_argument("--quant-bits", type=int, choices=(4, 8), default=8)
    args, _unknown = parser.parse_known_args()

    vae_enc = args.vae_enc or args.vae
    vae_dec = args.vae_dec or args.vae
    if vae_enc is None or vae_dec is None:
        parser.error("Provide --vae or both --vae-enc and --vae-dec")

    width, height = int(args.width), int(args.height)
    out_w = int(args.out_width) if args.out_width > 0 else width
    out_h = int(args.out_height) if args.out_height > 0 else height
    cas = args.cas
    if cas < 0.0:
        cas = 0.38 if (out_w != width or out_h != height) else 0.0
    need_post = (out_w != width) or (out_h != height) or (cas > 1e-4)

    lat_h, lat_w = height // 8, width // 8
    high_path = _resolve_stage_path(args.high, "high")
    low_path = _resolve_stage_path(args.low, "low")

    t_load0 = time.perf_counter()
    dit = LoxiDiTMLX(high_path, low_path, quant_fp8_bits=args.quant_bits)
    dit.prepare(lat_h, lat_w)
    vae = Wan21StreamingVAEMLX(vae_enc, vae_dec)

    vid_rgb = _decode_video_via_ffmpeg(args.input_video, width, height, args.max_frames)
    ref_rgb = _decode_ref_pad_white_via_ffmpeg(args.ref_image, width, height)
    orig_count = int(vid_rgb.shape[0])

    total_lat = 1 + (orig_count - 1) // 4
    total_chunks = max(1, total_lat - 1)
    use_segments = bool(args.active_segments)
    out_pix_total = orig_count if use_segments else (5 + (total_chunks - 1) * 4)

    active_segs: list[tuple[int, int]] = []
    if use_segments:
        if args.active_segments != "none":
            for tok in args.active_segments.split(","):
                if ":" in tok:
                    s_str, e_str = tok.split(":", 1)
                    s_i = max(0, min(orig_count - 1, int(s_str)))
                    e_i = max(s_i, min(orig_count - 1, int(e_str)))
                    active_segs.append((s_i, e_i))
    else:
        active_segs.append((0, out_pix_total - 1))

    load_s = time.perf_counter() - t_load0
    mem_gib = mx.get_active_memory() / (1024 ** 3)
    print(
        f"[LOAD] {load_s:.2f}s | active_mem={mem_gib:.2f} GiB | high={high_path.name} | "
        f"video={width}x{height}->{out_w}x{out_h} (cas={cas:.2f}) ({orig_count} frames -> {total_chunks} chunks) | "
        f"vae_dim=({vae.enc_dim},{vae.dec_dim})",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)

    if use_segments:
        if out_w == width and out_h == height:
            out_rgb = vid_rgb[:out_pix_total].copy()
        else:
            out_rgb = _decode_video_via_ffmpeg(args.input_video, out_w, out_h, orig_count)[:out_pix_total]
    else:
        out_rgb = np.zeros((out_pix_total, out_h, out_w, 3), dtype=np.uint8)

    chunk_stats: list[tuple[int, int, float, float, float, float]] = []

    def run_stream(src_frames: np.ndarray, dst_buf: np.ndarray, keep_frames: int, n_chunks: int) -> float:
        vae.clear_all_caches()
        dit.reset_kv_cache()
        ref_lat = vae.encode_u8_to_latent(ref_rgb)
        vae.clear_all_caches()

        t0_all = time.perf_counter()
        cursor = 0
        for cid in range(n_chunks):
            f = 2 if cid == 0 else 1
            tc0 = time.perf_counter()
            if cid == 0:
                c0 = vae.encode_u8_to_latent(src_frames[0:1])
                c1 = vae.encode_u8_to_latent(src_frames[1:5])
                cond_lat = mx.concatenate([c0, c1], axis=1)  # [16, 2, H_lat, W_lat]
            else:
                pix_start = 1 + 4 * cid
                cond_lat = vae.encode_u8_to_latent(src_frames[pix_start : pix_start + 4])
            tc1 = time.perf_counter()

            n0 = mx.array(rng.standard_normal((16, f, lat_h, lat_w)).astype(np.float32)).astype(mx.bfloat16)
            eps4 = [
                mx.array(rng.standard_normal((16, f, lat_h, lat_w)).astype(np.float32)).astype(mx.bfloat16)
                for _ in range(4)
            ]
            clean_lat = dit.run_chunk(cid, ref_lat, cond_lat, n0, eps4)
            tc2 = time.perf_counter()

            dec_u8 = vae.decode_latent_to_u8(clean_lat)
            if need_post:
                dec_u8 = _apply_bicubic_and_cas(dec_u8, out_w, out_h, cas)
            got_f = int(dec_u8.shape[0])
            ncopy = min(got_f, max(0, keep_frames - cursor))
            if ncopy > 0:
                dst_buf[cursor : cursor + ncopy] = dec_u8[:ncopy]
            tc3 = time.perf_counter()

            enc_ms = (tc1 - tc0) * 1000.0
            dit_ms = (tc2 - tc1) * 1000.0
            dec_ms = (tc3 - tc2) * 1000.0
            wall_ms = (tc3 - tc0) * 1000.0
            chunk_stats.append((cid, got_f, enc_ms, dit_ms, dec_ms, wall_ms))
            if cid < 6 or cid + 2 >= n_chunks:
                print(
                    f"  chunk {cid:02d} ({got_f}f): enc={enc_ms:.1f}ms dit={dit_ms:.1f}ms "
                    f"dec={dec_ms:.1f}ms wall={wall_ms:.1f}ms ({got_f * 1000.0 / max(wall_ms, 1e-6):.2f} fps)",
                    flush=True,
                )
            cursor += got_f
            mx.clear_cache()

        return time.perf_counter() - t0_all

    total_s = 0.0
    if not use_segments:
        # Ensure vid_rgb has enough frames for all chunks (5 + (total_chunks-1)*4)
        need_pix = 5 + (total_chunks - 1) * 4
        if vid_rgb.shape[0] < need_pix:
            pad = np.repeat(vid_rgb[-1:], need_pix - vid_rgb.shape[0], axis=0)
            src = np.concatenate([vid_rgb, pad], axis=0)
        else:
            src = vid_rgb
        total_s = run_stream(src, out_rgb, out_pix_total, total_chunks)
    else:
        for s_i, e_i in active_segs:
            seg_len = e_i - s_i + 1
            seg_pad = max(5, seg_len + ((4 - ((seg_len - 1) % 4)) % 4))
            seg_chunks = (seg_pad - 1) // 4
            seg_in = vid_rgb[s_i : e_i + 1]
            if seg_in.shape[0] < seg_pad:
                seg_in = np.concatenate([seg_in, np.repeat(seg_in[-1:], seg_pad - seg_in.shape[0], axis=0)], axis=0)
            seg_s = run_stream(seg_in, out_rgb[s_i : s_i + seg_len], seg_len, seg_chunks)
            total_s += seg_s

    if args.out_mp4 is not None:
        _write_mp4_via_ffmpeg(args.out_mp4, out_rgb, fps=args.fps)

    steady_items = [c for c in chunk_stats if c[0] >= 2] or chunk_stats
    steady_frames = sum(c[1] for c in steady_items)
    steady_ms = sum(c[5] for c in steady_items)
    steady_fps = steady_frames * 1000.0 / max(steady_ms, 1e-6)
    e2e_fps = out_pix_total / max(total_s, 1e-6)
    peak_gib = mx.get_peak_memory() / (1024 ** 3)

    summary = {
        "gpu": _gpu_name(),
        "engine": "pure_mlx_apple_silicon",
        "vae_dim": [vae.enc_dim, vae.dec_dim],
        "width": out_w,
        "height": out_h,
        "infer_width": width,
        "infer_height": height,
        "cas": round(cas, 2),
        "cuda_graph": False,
        "async_overlap": False,
        "frames": out_pix_total,
        "total_s": round(total_s, 3),
        "e2e_fps": round(e2e_fps, 2),
        "steady_fps": round(steady_fps, 2),
        "mean_steady_ms": round(steady_ms / max(1, len(steady_items)), 1),
        "vram_used_gib": round(peak_gib, 2),
    }
    if use_segments:
        summary["active_segments"] = args.active_segments
    print("\n=== LOXI-EDIT NATIVE C++/CUDA SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
