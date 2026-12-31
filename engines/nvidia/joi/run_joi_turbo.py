#!/usr/bin/env python3
"""LocAvatar CLI wrapper for Tencent Joi C1-Avatar Turbo (44L pruned H3 W4A8 ConvRot).

Auto-discovers the Python 3.11 Joi venv, external JOI_MODEL_ROOT on mounted storage,
and Tencent/Joi-C1-Avatar checkout. Supports CPU-only asset verification (--check-cpu),
GPU wait queue (--wait-gpu), and standardized LocAvatar telemetry JSON output.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_STORAGE_ROOT = Path(
    os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar")
)
DEFAULT_JOI_BASE = DEFAULT_STORAGE_ROOT / "Joi-C1-Avatar"


def find_joi_python() -> Path | None:
    env_py = os.environ.get("JOI_PYTHON", "").strip()
    if env_py:
        p = Path(env_py)
        return p if p.is_file() else None
    for cand in (
        Path("/root/venvs/joi_turbo/bin/python"),
        DEFAULT_JOI_BASE / "repo" / ".venv" / "bin" / "python",
        Path(sys.executable),
    ):
        if cand.is_file():
            return cand
    return None


def find_joi_repo() -> Path | None:
    env_repo = os.environ.get("JOI_REPO_DIR", "").strip()
    if env_repo:
        p = Path(env_repo)
        return p if (p / "run.py").is_file() else None
    for cand in (
        DEFAULT_JOI_BASE / "repo",
        Path(__file__).resolve().parents[4] / "Joi-C1-Avatar",
    ):
        if (cand / "run.py").is_file():
            return cand
    return None


def find_recavsr720_native() -> Path | None:
    env_bin = os.environ.get("JOI_RECAVSR720_NATIVE", "").strip()
    if env_bin:
        p = Path(env_bin)
        return p if p.is_file() else None
    repo_root = Path(__file__).resolve().parents[3]
    for cand in (
        repo_root / "build-joi-sm89" / "bin" / "recavsr720_native",
        repo_root / "build-joi" / "bin" / "recavsr720_native",
    ):
        if cand.is_file():
            return cand
    return None


def find_joi_model_root() -> Path:
    env_root = os.environ.get("JOI_MODEL_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return DEFAULT_JOI_BASE / "models"


def probe_gpu_free_mib() -> tuple[int, int, int, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.free,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        vals = [int(x.strip()) for x in out.split(",")]
        return vals[0], vals[1], vals[2], vals[3]
    except Exception:
        return None


def wait_for_gpu(min_free_mib: int = 19000, max_util: int = 15, poll_s: int = 15) -> None:
    while True:
        info = probe_gpu_free_mib()
        if info is None:
            print(f"[joi-gpu] nvidia-smi unavailable; retrying in {poll_s}s...", flush=True)
        else:
            util, free_m, used_m, tot_m = info
            if free_m >= min_free_mib and util <= max_util:
                print(f"[joi-gpu] Ready! util={util}% free={free_m} MiB / {tot_m} MiB", flush=True)
                return
            print(
                f"[joi-gpu] Busy (util={util}%, used={used_m}/{tot_m} MiB, free={free_m} < {min_free_mib} MiB). "
                f"Waiting {poll_s}s...",
                flush=True,
            )
        time.sleep(poll_s)


def build_joi_env(model_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["JOI_MODEL_ROOT"] = str(model_root)
    env.setdefault("TRITON_CACHE_DIR", "/tmp/joi_cache/triton")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/joi_cache/inductor")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    Path(env["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    return env


def parse_joi_report(raw: dict[str, Any], profile: str, wall_s: float) -> dict[str, Any]:
    fps_list = raw.get("per_loop_fps") or []
    steady_fps = float(fps_list[-1]) if fps_list else float(raw.get("fps") or 0.0)
    e2e_fps = float(raw.get("fps") or steady_fps)
    peak_mib = float(raw.get("peak_mib") or 0.0)
    gpu_peak_mib = float(raw.get("gpu_peak_mib") or peak_mib)
    out_w = raw.get("output_width") or raw.get("width")
    out_h = raw.get("output_height") or raw.get("height")
    saved = raw.get("saved_videos") or []
    if (not out_w or not out_h) and saved:
        out_w = saved[0].get("width") or out_w
        out_h = saved[0].get("height") or out_h
    frames = raw.get("frames") or (saved[0].get("frames") if saved else None)
    ttff_s = raw.get("ttff_s") or raw.get("first_chunk_s")
    if ttff_s is None and raw.get("first_chunk_ms") is not None:
        ttff_s = float(raw["first_chunk_ms"]) / 1000.0
    chunks = raw.get("chunks") or []
    if ttff_s is None and chunks and chunks[0].get("seconds") is not None:
        ttff_s = float(chunks[0]["seconds"])
    return {
        "engine": "Joi C1-Avatar Turbo",
        "gpu": raw.get("gpu_name") or "",
        "profile": profile,
        "quantization": raw.get("h3_quantization") or raw.get("quantization") or "W4A8 ConvRot",
        "sr": raw.get("sr") or ("QuickSRNet_Small_1.5x" if profile == "sr528" else "none"),
        "physical_layers": raw.get("physical_layers", 44),
        "native_size": [int(raw["native_width"]), int(raw["native_height"])] if raw.get("native_width") and raw.get("native_height") else None,
        "output_size": [int(out_w), int(out_h)] if out_w and out_h else None,
        "frames": int(frames) if frames else None,
        "steady_fps": round(steady_fps, 2) if steady_fps else None,
        "e2e_fps": round(e2e_fps, 2) if e2e_fps else None,
        "ttff_s": round(float(ttff_s), 3) if ttff_s is not None else None,
        "median_chunk_ms": round(float(raw["median_chunk_ms"]), 1) if raw.get("median_chunk_ms") is not None else None,
        "dit_ms": round(float(raw["dit_ms"]), 1) if raw.get("dit_ms") is not None else None,
        "vae_ms": round(float(raw["vae_ms"]), 2) if raw.get("vae_ms") is not None else None,
        "sr_ms": round(float(raw["sr_ms"]), 2) if raw.get("sr_ms") is not None else None,
        "warmup_s": round(float(raw["warmup_seconds"]), 2) if raw.get("warmup_seconds") is not None else None,
        "peak_vram_gib": round(peak_mib / 1024.0, 2) if peak_mib else None,
        "board_peak_vram_gib": round(gpu_peak_mib / 1024.0, 2) if gpu_peak_mib else None,
        "wall_total_s": round(wall_s, 2),
        "raw_report": raw,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Joi C1-Avatar Turbo via LocAvatar wrapper")
    parser.add_argument("--image", "--portrait", type=Path, help="Input reference portrait")
    parser.add_argument("--audio", type=Path, help="Input driving speech audio (WAV/MP3)")
    parser.add_argument("--prompt", default="", help="Optional motion / expression prompt")
    parser.add_argument(
        "--profile",
        choices=("sr528", "h3only352", "recavsr720", "full36_nanovsr"),
        default="sr528",
        help="sr528 (540p via 352p+QuickSRNet 1.5x), h3only352 (352p native), recavsr720 (ReCaVSR-5B 720p), full36_nanovsr (Pure C++ Full-36L + Overlapped NanoVSR 2x)",
    )
    parser.add_argument("--cycles", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out-video", type=Path, help="Destination MP4 path")
    parser.add_argument("--out-metrics", type=Path, help="Destination standardized JSON metrics path")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_JOI_BASE / "outputs" / "cli")
    parser.add_argument("--check-cpu", action="store_true", help="Verify weights & packages on CPU only (0 GPU)")
    parser.add_argument("--check", action="store_true", help="Verify weights + CUDA runtime probe")
    parser.add_argument("--wait-gpu", action="store_true", help="Wait for GPU VRAM before running")
    parser.add_argument("--min-free-mib", type=int, default=19000)
    args = parser.parse_args()

    py = find_joi_python()
    repo = find_joi_repo()
    model_root = find_joi_model_root()
    if py is None or repo is None:
        print(f"ERROR: Joi runtime not found (python={py}, repo={repo})", file=sys.stderr)
        return 2

    env = build_joi_env(model_root)

    if args.check_cpu:
        cmd = [
            str(py),
            "-B",
            "-u",
            str(repo / "scripts" / "turbo_assets.py"),
            "status",
        ]
        proc = subprocess.run(cmd, cwd=repo, env=env, check=False)
        return proc.returncode

    if args.check:
        if args.wait_gpu:
            wait_for_gpu(min_free_mib=args.min_free_mib)
        cmd = [
            str(py),
            "-B",
            "-u",
            str(repo / "scripts" / "turbo_assets.py"),
            "verify",
            "--scope",
            "upload",
            "--profile",
            args.profile,
        ]
        proc = subprocess.run(cmd, cwd=repo, env=env, check=False)
        return proc.returncode

    if not args.image or not args.image.is_file():
        parser.error("--image is required for inference")

    if args.wait_gpu:
        min_free = 19000
        wait_for_gpu(min_free_mib=min_free)

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pure C++20/CUDA end-to-end Full-36L (tile=16) + Overlapped NanoVSR 2x path (`joi_native`)
    if args.profile == "full36_nanovsr":
        repo_root = Path(__file__).resolve().parents[3]
        joi_bin = repo_root / "build-joi-sm89" / "bin" / "joi_native"
        h3_w = model_root / "weights" / "turbo" / "joi_44l_w4a8.safetensors"
        full36_w = DEFAULT_STORAGE_ROOT / "SenseNova-Realita-V1.0-Comfyui" / "vae" / "minimax_h3_video_vae_fp16.safetensors"
        nanovsr_w = DEFAULT_STORAGE_ROOT.parent / "locraft-models" / "nanovsr" / "nanovsr_644k_x4.safetensors"
        sample_sf = work_dir / "sample.safetensors"
        export_script = Path(__file__).resolve().parent / "scripts" / "export_joi_stage1.py"
        exp_cmd = [
            str(py), "-B", "-u", str(export_script),
            "--sample-image", str(args.image.resolve()),
            "--sample-prompt", args.prompt or "",
            "--sample-out", str(sample_sf),
        ]
        if args.audio and args.audio.is_file():
            exp_cmd.extend(["--sample-audio", str(args.audio.resolve())])
        subprocess.run(exp_cmd, cwd=repo, env=env, check=True)
        dst_mp4 = args.out_video.resolve() if args.out_video else (work_dir / "avatar_custom_full36_nanovsr.mp4")
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        nat_cmd = [
            str(joi_bin),
            "--h3-weights", str(h3_w),
            "--vae", "full36",
            "--h3-vae", str(full36_w),
            "--mode", "nanovsr2x",
            "--nanovsr", str(nanovsr_w),
            "--cas", "0.0",
            "--sample", str(sample_sf),
            "--reuse", "0", "--clean-interval", "1", "--history", "4", "--sink", "2",
            "--output", str(dst_mp4),
        ]
        if args.out_metrics:
            args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
            nat_cmd.extend(["--metrics", str(args.out_metrics.resolve())])
        print(f"[joi] Running Pure C++20/CUDA Full-36L + Overlapped NanoVSR 2x: {' '.join(nat_cmd)}", flush=True)
        subprocess.run(nat_cmd, check=True)
        return 0

    # On <= 24 GB GPUs (e.g. RTX 4090), run recavsr720 in 2-stage VRAM-safe mode:
    # Stage 1: H3 352p (W4A8 ConvRot + Joi TAEH3) -> release GPU -> Stage 2: ReCaVSR-5B EMA-150 720p (W8A8 INT8-ConvRot)
    gpu_info = probe_gpu_free_mib()
    gpu_total_mib = gpu_info[3] if gpu_info else 0
    if args.profile == "recavsr720" and 0 < gpu_total_mib < 28000:
        s1_mp4 = work_dir / "stage1_h3only352.mp4"
        s1_json = work_dir / "stage1_h3only352.json"
        if not s1_mp4.is_file():
            s1_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--profile",
                "h3only352",
                "--cycles",
                str(args.cycles),
                "--image",
                str(args.image.resolve()),
                "--out-video",
                str(s1_mp4),
                "--out-metrics",
                str(s1_json),
                "--work-dir",
                str(work_dir / "stage1"),
            ]
            if args.audio:
                s1_cmd.extend(["--audio", str(args.audio.resolve())])
            if args.prompt:
                s1_cmd.extend(["--prompt", args.prompt])
            subprocess.run(s1_cmd, check=True)
        native_bin = find_recavsr720_native()
        fp8_dit = model_root / "weights" / "recavsr_720p" / "recavsr720_fp8.safetensors"
        dec_sf = model_root / "weights" / "recavsr_720p" / "flashdecoder.safetensors"
        dst_mp4 = args.out_video.resolve() if args.out_video else (work_dir / "avatar_custom_recavsr720.mp4")
        if native_bin is not None and fp8_dit.is_file() and dec_sf.is_file():
            s2_cmd = [
                str(native_bin),
                "--dit",
                str(fp8_dit),
                "--decoder",
                str(dec_sf),
                "--input",
                str(s1_mp4),
                "--output",
                str(dst_mp4),
            ]
            if s1_json.is_file():
                s2_cmd.extend(["--stage1-metrics", str(s1_json)])
            if args.out_metrics:
                s2_cmd.extend(["--metrics", str(args.out_metrics.resolve())])
            print(f"[joi] Stage 2 Pure C++20/CUDA: {' '.join(s2_cmd)}", flush=True)
            subprocess.run(s2_cmd, check=True)
            return 0
        recavsr_script = Path(__file__).resolve().with_name("run_joi_recavsr720.py")
        s2_cmd = [
            str(py),
            "-B",
            "-u",
            str(recavsr_script),
            "--input-video",
            str(s1_mp4),
            "--out-video",
            str(dst_mp4),
        ]
        if s1_json.is_file():
            s2_cmd.extend(["--stage1-metrics", str(s1_json)])
        if args.out_metrics:
            s2_cmd.extend(["--out-metrics", str(args.out_metrics.resolve())])
        subprocess.run(s2_cmd, cwd=repo, env=env, check=True)
        return 0

    cmd = [
        str(py),
        "-B",
        "-u",
        str(repo / "run.py"),
        "infer",
        "--profile",
        args.profile,
        "--cycles",
        str(args.cycles),
        "--image",
        str(args.image.resolve()),
        "--out",
        str(work_dir),
    ]
    if args.audio:
        cmd.extend(["--audio", str(args.audio.resolve())])
    if args.prompt:
        cmd.extend(["--prompt", args.prompt])

    t0 = time.perf_counter()
    print(f"[joi] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    wall_s = time.perf_counter() - t0

    raw_report_path = work_dir / f"avatar_custom_{args.profile}.json"
    if not raw_report_path.is_file():
        raise FileNotFoundError(f"Expected Joi report missing: {raw_report_path}")
    raw = json.loads(raw_report_path.read_text(encoding="utf-8"))
    saved = raw.get("saved_videos") or []
    if not saved:
        raise RuntimeError(f"No saved_videos in {raw_report_path}")
    src_mp4 = work_dir / saved[-1]["video"]
    if not src_mp4.is_file():
        raise FileNotFoundError(f"Generated MP4 missing: {src_mp4}")

    metrics = parse_joi_report(raw, args.profile, wall_s)
    if args.out_video:
        args.out_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_mp4, args.out_video)
        metrics["video"] = str(args.out_video.resolve())
    else:
        metrics["video"] = str(src_mp4.resolve())

    if args.out_metrics:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[joi] Done profile={args.profile} fps={metrics['steady_fps']} "
        f"vram={metrics['peak_vram_gib']}GiB board={metrics['board_peak_vram_gib']}GiB "
        f"wall={wall_s:.1f}s -> {metrics['video']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
