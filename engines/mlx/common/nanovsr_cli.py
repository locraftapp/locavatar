#!/usr/bin/env python3
"""Standalone NanoVSR MLX CLI matching `nanovsr_upscale` desktop invocation.

Usage:
    nanovsr_upscale <ckpt.safetensors> <in.rgb> <out.rgb> <width> <height> <frames> <scale> [batch]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.nanovsr_mlx import NanoVSRMLX


def main() -> None:
    if len(sys.argv) < 8:
        sys.stderr.write(
            "Usage: nanovsr_upscale <ckpt> <in.rgb> <out.rgb> <width> <height> <frames> <scale> [batch]\n"
        )
        sys.exit(2)

    ckpt = Path(sys.argv[1])
    in_rgb = Path(sys.argv[2])
    out_rgb = Path(sys.argv[3])
    width = int(sys.argv[4])
    height = int(sys.argv[5])
    frames = int(sys.argv[6])
    scale = int(sys.argv[7])
    batch = int(sys.argv[8]) if len(sys.argv) > 8 else 12

    t0 = time.perf_counter()
    vsr = NanoVSRMLX(ckpt)
    raw = np.fromfile(in_rgb, dtype=np.uint8)
    frame_bytes = width * height * 3
    actual_frames = min(frames, raw.size // frame_bytes)
    if actual_frames <= 0:
        raise RuntimeError(f"Empty input RGB buffer: {in_rgb}")
    rgb_in = raw[: actual_frames * frame_bytes].reshape(actual_frames, height, width, 3)

    out_chunks: list[np.ndarray] = []
    for start in range(0, actual_frames, max(1, batch)):
        chunk = rgb_in[start : start + batch]
        up = vsr.upscale_rgb24(chunk, scale=scale, window_size=max(1, batch))
        out_chunks.append(up)
        mx.clear_cache()

    out_arr = np.concatenate(out_chunks, axis=0)
    out_rgb.parent.mkdir(parents=True, exist_ok=True)
    out_arr.tofile(out_rgb)
    dt = time.perf_counter() - t0
    sys.stderr.write(
        f"[nanovsr-mlx] {actual_frames} frames {width}x{height} -> {width*scale}x{height*scale} in {dt:.2f}s\n"
    )


if __name__ == "__main__":
    main()
