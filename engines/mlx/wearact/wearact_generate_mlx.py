#!/usr/bin/env python3
"""Pure-MLX WearAct-480p Virtual Try-On CLI (matches `wearact_native` interface).

Accepts the exact CLI flags passed by `apps/desktop/src-tauri/src/server.rs`
and `apps/web/server/wearact_live.py`, automatically preferring pre-quantized
MLX affine Q4/Q8 weights when present alongside `--dit` (or converting on load).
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

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.safetensors_io import CheckpointStore
from engines.mlx.wearact.dit_mlx import WearActDiTMLX
from engines.mlx.wearact.wan22_vae_mlx import Wan22StreamingVAEMLX


def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_PATH") or "ffmpeg"


def _read_rgb_via_ffmpeg(path: Path, width: int, height: int, max_frames: int, pad_mode: bool) -> np.ndarray:
    if pad_mode:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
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
        raise RuntimeError(f"ffmpeg returned 0 frames for {path}")
    return np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3).copy()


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
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.run(cmd, input=rgb.tobytes(), stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}: {proc.stderr.decode('utf-8', 'replace')}")


def _resolve_dit_path(requested: Path) -> Path:
    """Prefer pre-quantized MLX Q4/Q8 checkpoint in same folder when passed FP8 path."""
    if requested.is_file() and "mlx" in requested.name.lower():
        return requested
    parent = requested.parent
    for cand_name in (
        "wearact-480p-mlx-int4-g64.safetensors",
        "wearact-480p-mlx-int8-g64.safetensors",
    ):
        cand = parent / cand_name
        if cand.is_file():
            return cand
    return requested


def _resolve_cond_path(requested: Path | None, dit_path: Path) -> Path:
    if requested is not None and requested.is_file():
        return requested
    candidates = [
        dit_path.parent / "default_cond.safetensors",
        dit_path.parent / "cond.safetensors",
        REPO_ROOT / "apps/desktop/src-tauri/resources/presets/tryon/dance_01/cond.safetensors",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Missing WearAct prompt condition file (--cond). Expected cond.safetensors or default_cond.safetensors."
    )


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return f"{out} (MLX Metal)"
    except Exception:
        pass
    return "Apple Silicon (MLX Metal)"


def main() -> None:
    parser = argparse.ArgumentParser(description="LocAvatar WearAct-480p Pure-MLX Engine")
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--vae-enc", type=Path, required=True)
    parser.add_argument("--vae-dec", type=Path, required=True)
    parser.add_argument("--cond", type=Path, default=None)
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--ref-image", type=Path, required=True)
    parser.add_argument("--out-mp4", type=Path, default=None)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--max-frames", type=int, default=125)
    parser.add_argument("--fps", type=float, default=22.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--quant-bits", type=int, choices=(4, 8), default=4)
    args, _unknown = parser.parse_known_args()

    width, height = int(args.width), int(args.height)
    lat_h, lat_w = height // 16, width // 16
    block = 2

    dit_path = _resolve_dit_path(args.dit)
    cond_path = _resolve_cond_path(args.cond, dit_path)

    t_load0 = time.perf_counter()
    dit = WearActDiTMLX(dit_path, quant_fp8_bits=args.quant_bits)
    vae = Wan22StreamingVAEMLX(args.vae_enc, args.vae_dec)

    with CheckpointStore(cond_path) as csf:
        prompt_embeds = csf.get_mlx("prompt_embeds", dtype=mx.bfloat16)

    vid_rgb = _read_rgb_via_ffmpeg(args.input_video, width, height, args.max_frames, pad_mode=False)
    ref_rgb = _read_rgb_via_ffmpeg(args.ref_image, width, height, 1, pad_mode=True)
    orig_count = int(vid_rgb.shape[0])

    pad_needed = (5 - orig_count) if orig_count <= 5 else ((8 - ((orig_count - 5) % 8)) % 8)
    if pad_needed > 0:
        pad_tail = np.repeat(vid_rgb[-1:], pad_needed, axis=0)
        vid_rgb = np.concatenate([vid_rgb, pad_tail], axis=0)
    total_pix = orig_count + pad_needed
    total_chunks = 1 + (total_pix - 5) // 8

    dit.prepare(lat_h, lat_w, num_ref_frames=1)
    dit.set_prompt_embeds(prompt_embeds)
    load_s = time.perf_counter() - t_load0
    mem_gib = mx.get_active_memory() / (1024 ** 3)
    print(
        f"[LOAD] {load_s:.2f}s | active_mem={mem_gib:.2f} GiB | dit={dit_path.name} | "
        f"video={width}x{height} ({orig_count} frames -> {total_chunks} chunks)",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    steps_first = dit.schedule(True)
    steps_steady = dit.schedule(False)

    vae.clear_all_caches()
    dit.reset_kv_cache()
    ref_lat = vae.encode_u8_to_latent(ref_rgb, first_chunk=True, use_cache=False)
    dit.commit_reference(ref_lat)
    vae.clear_all_caches()

    out_chunks: list[np.ndarray] = []
    chunk_stats: list[tuple[int, int, float, float, float, float]] = []

    t0_all = time.perf_counter()
    cursor = 0
    for ci in range(total_chunks):
        is_first = ci == 0
        n_pix = 5 if is_first else 8
        valid_n = min(n_pix, max(0, orig_count - cursor))

        tc0 = time.perf_counter()
        src_lat = vae.encode_u8_to_latent(
            vid_rgb[cursor : cursor + n_pix],
            first_chunk=is_first,
            use_cache=True,
        )
        tc1 = time.perf_counter()

        steps = steps_first if is_first else steps_steady
        sf = 1 + ci * block
        x = mx.array(rng.standard_normal((block, 48, lat_h, lat_w)).astype(np.float32)).astype(mx.bfloat16)
        clean = x
        for si, ts in enumerate(steps):
            clean = dit.denoise_step(x, src_lat, ts, si)
            if si + 1 < len(steps):
                nxt_sigma = dit.sigma_for_timestep(steps[si + 1])
                eps = mx.array(rng.standard_normal((block, 48, lat_h, lat_w)).astype(np.float32))
                x = ((1.0 - nxt_sigma) * clean.astype(mx.float32) + nxt_sigma * eps).astype(mx.bfloat16)
        dit.commit_chunk(clean, sf)
        tc2 = time.perf_counter()

        dec_u8 = vae.decode_latent_to_u8(clean)
        out_chunks.append(dec_u8[:valid_n])
        tc3 = time.perf_counter()

        enc_ms = (tc1 - tc0) * 1000.0
        dit_ms = (tc2 - tc1) * 1000.0
        dec_ms = (tc3 - tc2) * 1000.0
        wall_ms = (tc3 - tc0) * 1000.0
        chunk_stats.append((ci, valid_n, enc_ms, dit_ms, dec_ms, wall_ms))
        if ci < 4 or ci + 2 >= total_chunks:
            print(
                f"  chunk {ci:02d} ({valid_n}f): enc={enc_ms:.1f}ms dit={dit_ms:.1f}ms "
                f"dec={dec_ms:.1f}ms wall={wall_ms:.1f}ms ({valid_n * 1000.0 / max(wall_ms, 1e-6):.2f} fps)",
                flush=True,
            )
        cursor += n_pix
        mx.clear_cache()

    total_s = time.perf_counter() - t0_all
    out_rgb = np.concatenate(out_chunks, axis=0)[:orig_count]
    if args.out_mp4 is not None:
        _write_mp4_via_ffmpeg(args.out_mp4, out_rgb, fps=args.fps)

    steady_slice = chunk_stats[1:] if len(chunk_stats) > 1 else chunk_stats
    steady_frames = sum(c[1] for c in steady_slice)
    steady_ms = sum(c[5] for c in steady_slice)
    steady_fps = steady_frames * 1000.0 / max(steady_ms, 1e-6)
    e2e_fps = orig_count / max(total_s, 1e-6)
    peak_gib = mx.get_peak_memory() / (1024 ** 3)

    summary = {
        "gpu": _gpu_name(),
        "engine": "pure_mlx_apple_silicon",
        "async_overlap": False,
        "cuda_graph": False,
        "frames": orig_count,
        "width": width,
        "height": height,
        "total_s": round(total_s, 3),
        "e2e_fps": round(e2e_fps, 2),
        "steady_fps": round(steady_fps, 2),
        "mean_steady_ms": round(steady_ms / max(1, len(steady_slice)), 1),
        "vram_used_gib": round(peak_gib, 2),
    }
    print("\n=== NATIVE C++/CUDA SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
