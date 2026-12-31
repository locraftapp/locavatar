#!/usr/bin/env python3
"""Run Joi C1-Avatar Turbo Stage-2 720p Refiner (ReCaVSR-5B EMA-150, W8A8 INT8-ConvRot + Wavelet-EMA)
on any 352p H3 MP4 output, enabling exact official joi.qq.com 720p (720x1280 / 1280x720 / 720x720)
output quality on single RTX 4090 (24 GB) without OOM.

Usage (inside /root/venvs/joi_turbo):
  JOI_MODEL_ROOT=.../models /root/venvs/joi_turbo/bin/python engines/nvidia/joi/run_joi_recavsr720.py \
      --input-video .../joi_shenlubai_room0_h3only352.mp4 \
      --out-video .../joi_shenlubai_room0_recavsr720.mp4 \
      --out-metrics .../joi_shenlubai_room0_recavsr720.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch


def resolve_paths() -> tuple[Path, Path]:
    storage = Path(os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar"))
    joi_base = storage / "Joi-C1-Avatar"
    repo = Path(os.environ.get("JOI_REPO_DIR", str(joi_base / "repo"))).resolve()
    model_root = Path(os.environ.get("JOI_MODEL_ROOT", str(joi_base / "models"))).resolve()
    return repo, model_root


def target_720p_hw(src_h: int, src_w: int) -> tuple[int, int]:
    if src_h > src_w:
        return 1280, 720
    if src_w > src_h:
        return 720, 1280
    return 720, 720


def decode_video_frames_tchw(video_path: Path) -> tuple[list[np.ndarray], float]:
    frames: list[np.ndarray] = []
    fps = 24.0
    with av.open(str(video_path)) as container:
        vstream = container.streams.video[0]
        if vstream.average_rate:
            fps = float(vstream.average_rate)
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames, fps


def encode_h264_with_audio(frames_u8: list[np.ndarray], fps: float, src_audio_video: Path, out_mp4: Path) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = out_mp4.with_suffix(".video_only.mp4")
    h, w, _ = frames_u8[0].shape
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p",
        str(tmp_video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_u8:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg video encode failed (rc={rc})")

    # Mux original audio if present
    mux_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(tmp_video),
        "-i", str(src_audio_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(mux_cmd, check=True)
    tmp_video.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ReCaVSR-5B EMA-150 720p Refiner on a 352p Joi H3 clip")
    parser.add_argument("--input-video", type=Path, required=True, help="Input 352p MP4 from Joi H3 Stage-1")
    parser.add_argument("--stage1-metrics", type=Path, help="Optional Stage-1 JSON metrics to merge")
    parser.add_argument("--out-video", type=Path, required=True, help="Output 720p MP4 path")
    parser.add_argument("--out-metrics", type=Path, help="Output standardized JSON metrics path")
    parser.add_argument("--quant", default="int8_convrot", choices=("int8_convrot", "bf16", "nvfp4"))
    parser.add_argument("--color-fix", default="wavelet_ema", choices=("wavelet_ema", "wavelet", "adain", "none"))
    parser.add_argument("--compile-blocks", action="store_true", help="Enable torch.compile CUDA Graphs on ReCaVSR blocks")
    parser.add_argument("--compile-decoder", action="store_true", help="Enable torch.compile on FlashDecoder-S")
    parser.add_argument("--chunk-size", type=int, default=17, help="Frames pushed per streaming chunk")
    args = parser.parse_args()

    repo, model_root = resolve_paths()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "scripts"))
    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/joi_cache/triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/joi_cache/inductor")
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    from avatar.h3.recavsr720 import ReCaVSR720Upscaler

    recavsr_dir = Path(os.environ.get("JOI_RECAVSR_DIR", str(model_root / "weights" / "recavsr_720p"))).resolve()
    frames_in, fps = decode_video_frames_tchw(args.input_video.resolve())
    if not frames_in:
        raise RuntimeError(f"No video frames decoded from {args.input_video}")
    src_h, src_w, _ = frames_in[0].shape
    out_h, out_w = target_720p_hw(src_h, src_w)

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    upscaler = ReCaVSR720Upscaler(
        recavsr_dir,
        device="cuda:0",
        quant=args.quant,
        compile_blocks=args.compile_blocks,
        compile_decoder=args.compile_decoder,
        color_fix=args.color_fix,
    )
    upscaler.prepare((out_h, out_w))
    load_s = time.perf_counter() - t_load0

    # Warmup one tiny 5-frame pass so steady timings exclude lazy Triton/cuBLAS init
    warm_arr = np.stack(frames_in[: min(5, len(frames_in))], axis=0)
    warm_t = torch.from_numpy(warm_arr).to("cuda:0", dtype=torch.float32).permute(0, 3, 1, 2).div_(255.0)
    _ = upscaler.push_gpu_u8(warm_t, final=True)
    torch.cuda.synchronize()
    upscaler.reset()
    torch.cuda.reset_peak_memory_stats()

    out_chunks: list[np.ndarray] = []
    chunk_times_ms: list[float] = []
    t_infer0 = time.perf_counter()
    n_total = len(frames_in)
    for start in range(0, n_total, args.chunk_size):
        end = min(n_total, start + args.chunk_size)
        is_last = end >= n_total
        batch = np.stack(frames_in[start:end], axis=0)
        batch_t = torch.from_numpy(batch).to("cuda:0", dtype=torch.float32).permute(0, 3, 1, 2).div_(255.0)
        tc0 = time.perf_counter()
        u8_gpu = upscaler.push_gpu_u8(batch_t, final=is_last)
        torch.cuda.synchronize()
        chunk_times_ms.append((time.perf_counter() - tc0) * 1000.0)
        if u8_gpu is not None and len(u8_gpu):
            out_chunks.append(u8_gpu.cpu().numpy())

    infer_s = time.perf_counter() - t_infer0
    out_all = np.concatenate(out_chunks, axis=0)
    out_frames_list = [out_all[i] for i in range(out_all.shape[0])]
    encode_h264_with_audio(out_frames_list, fps, args.input_video.resolve(), args.out_video.resolve())

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    sr_fps = round(n_total / max(infer_s, 1e-6), 2)
    mean_chunk_ms = round(float(np.mean(chunk_times_ms)), 1) if chunk_times_ms else None

    s1: dict[str, Any] = {}
    if args.stage1_metrics and args.stage1_metrics.is_file():
        s1 = json.loads(args.stage1_metrics.read_text(encoding="utf-8"))

    s1_fps = float(s1.get("steady_fps") or 0.0)
    combined_fps = round(1.0 / (1.0 / s1_fps + 1.0 / sr_fps), 2) if (s1_fps > 0 and sr_fps > 0) else sr_fps
    s1_vram = float(s1.get("peak_vram_gib") or 0.0)

    metrics = {
        "engine": "Joi C1-Avatar Turbo + ReCaVSR-5B EMA-150 (2-Stage 24GB)",
        "gpu": torch.cuda.get_device_name(0),
        "profile": "recavsr720",
        "quantization": f"H3 W4A8 ConvRot + ReCaVSR {args.quant}",
        "sr": f"ReCaVSR-5B EMA-150 ({args.quant} + {args.color_fix})",
        "physical_layers": 44,
        "native_size": [src_w, src_h],
        "output_size": [out_w, out_h],
        "frames": int(out_all.shape[0]),
        "stage1_fps": s1_fps or None,
        "stage1_dit_ms": s1.get("dit_ms"),
        "stage1_vae_ms": s1.get("vae_ms"),
        "stage1_peak_vram_gib": s1_vram or None,
        "sr_fps": sr_fps,
        "sr_chunk_ms": mean_chunk_ms,
        "sr_peak_vram_gib": peak_vram_gib,
        "steady_fps": combined_fps,
        "e2e_fps": combined_fps,
        "ttff_s": round(float(s1.get("ttff_s") or 0.0) + (chunk_times_ms[0] / 1000.0 if chunk_times_ms else 0.0), 3),
        "peak_vram_gib": max(peak_vram_gib, s1_vram) if s1_vram else peak_vram_gib,
        "load_s": round(load_s, 2),
        "sr_infer_s": round(infer_s, 2),
        "video": str(args.out_video.resolve()),
    }
    if args.out_metrics:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[recavsr720] {src_w}x{src_h} -> {out_w}x{out_h} ({out_all.shape[0]}f) | "
        f"SR={sr_fps:.2f} fps (chunk={mean_chunk_ms}ms, VRAM={peak_vram_gib} GiB) | "
        f"2-stage combined={combined_fps:.2f} fps -> {args.out_video}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
