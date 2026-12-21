#!/usr/bin/env python3
"""Lightweight Person Presence Gate for Loxi-Edit streaming character replacement.

Detects active frame intervals where a foreground performer is present in a
driving video so empty opening/gap frames pass through cleanly without triggering
character hallucination in Loxi-Edit's initial KV Attention Sink.

Usage:
  python engines/nvidia/loxi-edit/person_gate.py \
      --input-video driving.mp4 --width 480 --height 832 --max-frames 125
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchvision

_CACHED_DETECTOR = None


def _get_detector(device: torch.device):
    global _CACHED_DETECTOR
    if _CACHED_DETECTOR is None:
        weights = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=weights)
        model.to(device).eval()
        _CACHED_DETECTOR = model
    return _CACHED_DETECTOR


def _decode_rgb_frames(video_path: str | Path, width: int, height: int, max_frames: int) -> np.ndarray:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={width}:{height}"
    )
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24",
    ]
    if max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append("-")
    raw = subprocess.check_output(cmd)
    n = len(raw) // (width * height * 3)
    return np.frombuffer(raw[: n * width * height * 3], dtype=np.uint8).reshape(n, height, width, 3)


def _eval_batch(model, frames_np: np.ndarray, indices: list[int], device: torch.device) -> list[tuple[float, float]]:
    if not indices:
        return []
    H, W = frames_np.shape[1], frames_np.shape[2]
    inv_area = 1.0 / float(H * W)
    out_vals: list[tuple[float, float]] = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(indices), bs):
            sub_idx = indices[i : i + bs]
            imgs = [
                torch.from_numpy(frames_np[k].copy()).permute(2, 0, 1).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
                for k in sub_idx
            ]
            preds = model(imgs)
            for p in preds:
                mask = p["labels"] == 1  # COCO class 1 = person
                if bool(mask.any()):
                    ps = p["scores"][mask]
                    pb = p["boxes"][mask]
                    top_i = int(ps.argmax().item())
                    sc = float(ps[top_i].item())
                    b = pb[top_i]
                    ar = float(((b[2] - b[0]) * (b[3] - b[1])).item()) * inv_area
                else:
                    sc, ar = 0.0, 0.0
                out_vals.append((sc, ar))
    return out_vals


def detect_active_segments(
    video_path: str | Path,
    width: int,
    height: int,
    max_frames: int = 125,
    enter_score: float = 0.45,
    enter_area: float = 0.006,
    exit_score: float = 0.30,
    exit_area: float = 0.004,
    exit_hold_frames: int = 16,
    pre_roll: int = 1,
    stride: int = 2,
    fallback_if_all_empty: bool = True,
) -> dict:
    """Return active person-present frame segments [(start, end), ...] (inclusive)."""
    t0 = time.time()
    frames = _decode_rgb_frames(video_path, width, height, max_frames)
    T = len(frames)
    if T == 0:
        return {"frames": 0, "segments": [], "arg": "none", "ms": 0.0}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_detector(device)

    # 1. Coarse pass (stride=2 -> ~1 ms/frame)
    coarse_idx = list(range(0, T, max(1, stride)))
    if coarse_idx[-1] != T - 1:
        coarse_idx.append(T - 1)
    coarse_vals = _eval_batch(model, frames, coarse_idx, device)
    sc_map = {k: v for k, v in zip(coarse_idx, coarse_vals)}

    # 2. Refine any transition frame (coarse empty <-> active) down to exact single-frame precision!
    def is_pos(v: tuple[float, float]) -> bool:
        return v[0] >= enter_score and v[1] >= enter_area

    refine_idx = []
    for a, b in zip(coarse_idx[:-1], coarse_idx[1:]):
        if is_pos(sc_map[a]) != is_pos(sc_map[b]):
            for f in range(a + 1, b):
                if f not in sc_map:
                    refine_idx.append(f)
    if refine_idx:
        for k, v in zip(refine_idx, _eval_batch(model, frames, refine_idx, device)):
            sc_map[k] = v

    # Fill remaining odd frames via nearest evaluated neighbor
    scores = []
    areas = []
    last_v = sc_map[0]
    for f in range(T):
        if f in sc_map:
            last_v = sc_map[f]
        scores.append(last_v[0])
        areas.append(last_v[1])

    # 3. Hysteresis state machine -> clean [start, end] inclusive segments
    segments: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    empty_run = 0
    last_pos = 0
    for f in range(T):
        sc, ar = scores[f], areas[f]
        if not in_seg:
            if sc >= enter_score and ar >= enter_area:
                in_seg = True
                seg_start = max(0, f - pre_roll)
                empty_run = 0
                last_pos = f
        else:
            if sc < exit_score or ar < exit_area:
                empty_run += 1
                if empty_run >= exit_hold_frames:
                    segments.append((seg_start, last_pos))
                    in_seg = False
                    empty_run = 0
            else:
                empty_run = 0
                last_pos = f
    if in_seg:
        segments.append((seg_start, T - 1))

    # Merge tiny gaps (< 6 frames)
    merged: List[Tuple[int, int]] = []
    for s, e in segments:
        if merged and s - merged[-1][1] <= 6:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # If the whole video is active from frame 0..T-1, return empty arg (no gating needed).
    # If ZERO frames matched COCO 'person' (e.g. mannequin/animal/stylized driving subject) and
    # fallback_if_all_empty=True, also return empty arg so non-human subjects aren't skipped.
    if len(merged) == 1 and merged[0][0] == 0 and merged[0][1] == T - 1:
        arg = ""
    elif not merged:
        arg = "" if fallback_if_all_empty else "none"
    else:
        arg = ",".join(f"{s}:{e}" for s, e in merged)

    dt_ms = (time.time() - t0) * 1000.0
    return {
        "frames": T,
        "segments": merged,
        "arg": arg,
        "ms": round(dt_ms, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Detect person-present active segments for Loxi-Edit")
    p.add_argument("--input-video", required=True)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--max-frames", type=int, default=125)
    args = p.parse_args()
    res = detect_active_segments(args.input_video, args.width, args.height, args.max_frames)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
