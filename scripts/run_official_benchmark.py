#!/usr/bin/env python3
"""Unified S3 & H3 Official Benchmark Runner (5s videos across 12 short-side size configs).

Saves incremental results to runs/official_benchmark/results.jsonl so runs are 100% resumable.
Never starts any web/desktop demo server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
H3_SCRIPTS = REPO_ROOT / "engines" / "amd" / "h3" / "scripts"
if str(H3_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS))

from h3_bundle import resolve_bundle
from h3_references import prepare as prepare_refs
from h3_tokenizer import configure as configure_tokenizer

BIN_DIR = REPO_ROOT / "build" / "windows-amd" / "bin"
VIDU_BIN = BIN_DIR / "vidu_generate.exe"
H3_DAEMON_BIN = BIN_DIR / "h3_stream_daemon.exe"
NANOVSR_BIN = BIN_DIR / "nanovsr_upscale.exe"

S3_MODEL_ROOT = REPO_ROOT / "models" / "avatar-mini-int4"
H3_MODEL_ROOT = REPO_ROOT / "models" / "SenseNova-Realita-V1.0-Comfyui"
NANOVSR_CKPT = H3_MODEL_ROOT / "upscale_models" / "nanovsr_644k_x4.safetensors"

MANIFEST_PATH = REPO_ROOT / "runs" / "official_inputs" / "cases_manifest.json"
BENCH_ROOT = REPO_ROOT / "runs" / "official_benchmark"
RESULTS_JSONL = BENCH_ROOT / "results.jsonl"

ALL_SIZE_CONFIGS = [
    ("288", 288, 1),
    ("288+2x", 288, 2),
    ("384", 384, 1),
    ("384+2x", 384, 2),
    ("480", 480, 1),
    ("480+2x", 480, 2),
    ("512", 512, 1),
    ("512+2x", 512, 2),
    ("544", 544, 1),
    ("544+2x", 544, 2),
    ("640", 640, 1),
    ("768", 768, 1),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def compute_wh(orig_w: int, orig_h: int, short_side: int) -> tuple[int, int]:
    if orig_h >= orig_w:
        w = short_side
        h = max(32, round(short_side * orig_h / orig_w / 32) * 32)
    else:
        h = short_side
        w = max(32, round(short_side * orig_w / orig_h / 32) * 32)
    return w, h


def load_existing_results() -> dict[tuple[str, str, str], dict]:
    existing: dict[tuple[str, str, str], dict] = {}
    if not RESULTS_JSONL.is_file():
        return existing
    for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            key = (rec["model"], rec["case_id"], rec["size_label"])
            existing[key] = rec
        except Exception:
            continue
    return existing


def append_result(rec: dict) -> None:
    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def extract_poster(mp4: Path, jpg: Path) -> None:
    if mp4.is_file():
        try:
            run_ffmpeg(["-i", str(mp4), "-vframes", "1", "-q:v", "4", str(jpg)])
        except Exception:
            pass


def run_nanovsr_on_mp4(base_mp4: Path, audio_wav: Path | None, out_mp4: Path,
                       base_w: int, base_h: int, frames: int = 120) -> dict:
    """Decode base MP4 -> raw RGB24 -> GPU NanoVSR 2x -> mux 5s MP4 -> cleanup raw files."""
    tmp_in = out_mp4.with_suffix(".in.rgb")
    tmp_out = out_mp4.with_suffix(".out.rgb")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_ffmpeg([
            "-i", str(base_mp4), "-vframes", str(frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", str(tmp_in),
        ])
        # Determine actual frame count extracted
        frame_bytes = base_w * base_h * 3
        actual_frames = tmp_in.stat().st_size // frame_bytes
        if actual_frames <= 0:
            raise RuntimeError("No frames extracted from base MP4")

        proc = subprocess.run(
            [
                str(NANOVSR_BIN), str(NANOVSR_CKPT),
                str(tmp_in), str(tmp_out),
                str(base_w), str(base_h), str(actual_frames), "2", "12",
            ],
            capture_output=True, text=True, check=True,
        )
        vsr_info = json.loads(proc.stdout.strip().splitlines()[-1])

        out_w, out_h = base_w * 2, base_h * 2
        cmd = [
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{out_w}x{out_h}", "-framerate", "24", "-i", str(tmp_out),
        ]
        if audio_wav and audio_wav.is_file():
            cmd += ["-i", str(audio_wav), "-t", "5.0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += [
            "-t", "5.0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            "-movflags", "+faststart", str(out_mp4),
        ]
        run_ffmpeg(cmd)
        extract_poster(out_mp4, out_mp4.with_suffix(".jpg"))
        return vsr_info
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def run_s3_base(case: dict, short_side: int) -> dict:
    cid = case["id"]
    w, h = compute_wh(case["orig_width"], case["orig_height"], short_side)
    size_label = str(short_side)
    out_dir = BENCH_ROOT / "videos" / "s3" / cid / size_label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "output.mp4"
    out_json = out_dir / "output.json"

    cmd = [
        str(VIDU_BIN),
        "--model-root", str(S3_MODEL_ROOT),
        "--image", case["reference_image"],
        "--audio", case["s3_audio"],
        "--avatar-size", str(w), str(h),
        "--duration", "5.0",
        "--exact-duration",
        "--output", str(out_mp4),
    ]
    if case.get("s3_prompt_file"):
        cmd += ["--prompt-file", case["s3_prompt_file"]]
    else:
        pfile = out_dir / "prompt.txt"
        pfile.write_text(case["prompt"], encoding="utf-8")
        cmd += ["--prompt-file", str(pfile)]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.time() - t0

    if proc.returncode != 0 or not out_json.is_file():
        err_msg = (proc.stderr or proc.stdout or "unknown error").strip()[-400:]
        return {
            "model": "s3", "case_id": cid, "size_label": size_label,
            "short_side": short_side, "scale": 1,
            "base_width": w, "base_height": h, "out_width": w, "out_height": h,
            "status": "error", "error": err_msg, "wall_s": round(wall_s, 3),
        }

    data = json.loads(out_json.read_text(encoding="utf-8"))
    extract_poster(out_mp4, out_mp4.with_suffix(".jpg"))
    stages = data.get("stages", {})
    mt = data.get("model_timings", {})

    def stage_sec(name: str) -> float:
        v = stages.get(name, 0.0)
        if isinstance(v, dict):
            return float(v.get("first_pass_seconds", v.get("seconds", 0.0)))
        return float(v or 0.0)

    def mt_sec(model: str, op: str) -> float:
        return float(mt.get(model, {}).get(op, {}).get("seconds", 0.0))

    text_s = stage_sec("text_conditioning")
    audio_s = stage_sec("audio_conditioning")
    enc_px_s = stage_sec("encode_pixels")
    bb_s = stage_sec("backbone")
    ref_infer_s = mt_sec("refiner", "infer")
    vae_dec_s = mt_sec("lightvae", "decode")
    fb_s = mt_sec("video_vae", "encode_feedback")
    ref_total_s = stage_sec("refiner_decode_feedback")
    if ref_infer_s == 0.0 and ref_total_s > 0.0:
        ref_infer_s = max(0.0, ref_total_s - vae_dec_s - fb_s)

    frames = int(data.get("frames", 120))
    infer_s = text_s + audio_s + enc_px_s + bb_s + ref_total_s
    if infer_s <= 0.0:
        infer_s = float(data.get("seconds", wall_s))

    return {
        "model": "s3", "case_id": cid, "size_label": size_label,
        "short_side": short_side, "scale": 1,
        "base_width": w, "base_height": h,
        "out_width": int(data.get("output_size", [w, h])[0]),
        "out_height": int(data.get("output_size", [w, h])[1]),
        "frames": frames,
        "status": "ok",
        "video_rel": str(out_mp4.relative_to(BENCH_ROOT)).replace("\\", "/"),
        "poster_rel": str(out_mp4.with_suffix(".jpg").relative_to(BENCH_ROOT)).replace("\\", "/"),
        "wall_s": round(float(data.get("seconds", wall_s)), 3),
        "warm_s": round(infer_s, 3),
        "fps": round(frames / max(infer_s, 1e-6), 3),
        "peak_gpu_gib": round(float(data.get("peak_gpu_gb", 0.0)), 3),
        "stages": {
            "text_encode_s": round(text_s, 3),
            "audio_encode_s": round(audio_s, 3),
            "anchor_encode_s": round(enc_px_s, 3),
            "backbone_s": round(bb_s, 3),
            "refiner_s": round(ref_infer_s, 3),
            "vae_decode_s": round(vae_dec_s, 3),
            "feedback_s": round(fb_s, 3),
            "nanovsr_s": 0.0,
            "mux_s": round(float(data.get("media", {}).get("mux_probe_seconds", 0.0)), 3),
        },
        "raw_cold_models": mt,
    }


def prepare_h3_request(case: dict, short_side: int, out_dir: Path, tok, bundle, cond_cache_dir: Path) -> tuple[dict, int, int, bool, Path | None]:
    w, h = compute_wh(case["orig_width"], case["orig_height"], short_side)
    frames = 124  # 17*7 + 5 = 5.17s -> trimmed to 120f (5.0s) in MP4
    out_dir.mkdir(parents=True, exist_ok=True)
    driving = (case["h3_mode"] == "refa2v")

    class RefArgs:
        pass

    ra = RefArgs()
    ra.first_frame = None
    ra.last_frame = None
    ra.reference = [Path(case["reference_image"])]
    ra.reference_video = []
    ra.reference_audio = [] if driving else [Path(case["h3_audio"])]
    ra.reference_max_pixels = 262144
    ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 10.0
    ra.width = w
    ra.height = h
    ra.frames = frames
    ra.schedule = "euler"
    ra.prompt = case["prompt"].strip()
    ra.ic = False

    req: dict = {
        "prompt": case["prompt"].strip(),
        "width": w,
        "height": h,
        "frames": frames,
        "fps": 24,
        "steps": 4,
        "seed": 42,
        "schedule": "euler",
        "sampler": "renoise",
        "video_shift": 5.0,
        "audio_shift": 3.0,
        "pi_max_raw_t": 1.0,
        "pi_final_step_size_scale": 0.5,
        "math_mode": "nvfp4",
        "attention_backend": "flash-bf16",
        "qwen_weight_loading": "mmap",
        "video_vae_tile_size": 16,
        "dit_weight_cache_mib": 14336,
        "dit_weight_cache_reserve_mib": 8192 if short_side >= 640 else 6144,
        "mlp_chunk_rows": 0,
        "force_vae": True,
        "reuse_last_step_kv": False,
        "session_cache_key": f"case_{case['id']}_{case['h3_mode']}",
        "condition_cache_dir": str(cond_cache_dir.resolve()),
        "output_dir": str(out_dir.resolve()),
        "models": bundle.to_engine_models_dict(include_audio_vae=True),
    }

    provenance: dict = {}
    prepare_refs(ra, out_dir, tok, req, provenance, sha256_file)
    if "tokens" not in req:
        ids = tok.encode(case["prompt"].strip(), add_special_tokens=False).ids
        req["tokens"] = ids
        req["text_tags"] = [1] * len(ids)

    mp = (case.get("motion_prompt") or "").strip()
    if mp:
        mp = re.sub(r"<Image (\d+)>", r"<Picture \1>", mp)
        req["motion_prompt"] = mp
        req["motion_tokens"] = tok.encode(mp, add_special_tokens=False).ids

    drv_wav: Path | None = None
    if driving:
        samples = (math.ceil(frames / 24.0 * 32000.0) + 799) // 800 * 800
        data = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", case["h3_audio"], "-t", str(frames / 24.0),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ])
        pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
        planar = np.zeros((2, samples), dtype="<f4")
        n = min(len(pcm), samples)
        if n > 0:
            planar[:, :n] = pcm[:n].T
        pcm_path = out_dir / "source_audio.pcm.f32"
        pcm_path.write_bytes(planar.tobytes())
        drv_wav = out_dir / "source_audio.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", "32000", "-ac", "2",
                "-i", "pipe:0", "-t", "5.0", "-c:a", "pcm_f32le", str(drv_wav),
            ],
            input=planar.T.tobytes(), check=True,
        )
        req["driving_audio"] = True
        req["source_audio_pcm"] = str(pcm_path.resolve())

    (out_dir / "request.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return req, w, h, driving, drv_wav


def mux_h3_mp4(out_dir: Path, w: int, h: int, driving: bool) -> Path:
    audio_file = out_dir / ("source_audio.wav" if driving else "audio.wav")
    out_mp4 = out_dir / "output.mp4"
    cmd = [
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", "24", "-i", str(out_dir / "video.rgb"),
    ]
    if audio_file.is_file():
        cmd += ["-i", str(audio_file), "-t", "5.0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += [
        "-vframes", "120", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart", str(out_mp4),
    ]
    run_ffmpeg(cmd)
    extract_poster(out_mp4, out_mp4.with_suffix(".jpg"))
    # Clean large raw files to preserve disk space
    (out_dir / "video.rgb").unlink(missing_ok=True)
    for f in out_dir.glob("*.pcm.f32"):
        f.unlink(missing_ok=True)
    for f in out_dir.glob("condition_*.rgb"):
        f.unlink(missing_ok=True)
    return out_mp4


class H3DaemonClient:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def ensure_started(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = subprocess.Popen(
            [str(H3_DAEMON_BIN), "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line or "pong" not in line:
            raise RuntimeError(f"H3 daemon failed ping: {line!r}")

    def run_request(self, req_path: Path) -> dict:
        self.ensure_started()
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"cmd": "run_request", "request_path": str(req_path.resolve())}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                self.proc = None
                raise RuntimeError(f"H3 daemon exited unexpectedly (rc={rc})")
            s = line.strip()
            if s.startswith("{") and '"streaming_complete"' in s:
                return json.loads(s)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        self.proc = None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="s3,h3", help="Comma-separated models: s3,h3")
    ap.add_argument("--cases", default="", help="Optional comma-separated case IDs (default: all 18)")
    ap.add_argument("--sizes", default="", help="Optional comma-separated base short sides (default: 288,384,480,512,544,640,768)")
    ap.add_argument("--skip-2x", action="store_true")
    ap.add_argument("--force", action="store_true", help="Re-run even if already in results.jsonl")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected_models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    case_filter = {c.strip() for c in args.cases.split(",") if c.strip()}
    size_filter = {int(s.strip()) for s in args.sizes.split(",") if s.strip()}

    cases = [c for c in manifest if not case_filter or c["id"] in case_filter]
    base_sizes = [s for s in [288, 384, 480, 512, 544, 640, 768] if not size_filter or s in size_filter]
    upscale_set = set() if args.skip_2x else {288, 384, 480, 512, 544}

    existing = {} if args.force else load_existing_results()

    def rebuild_html() -> None:
        html_script = REPO_ROOT / "scripts" / "build_benchmark_html.py"
        if html_script.is_file():
            subprocess.run([sys.executable, str(html_script)], check=False)

    # ---------------- Phase 1: Vidu-S3 ----------------
    if "s3" in selected_models:
        print(f"=== Running Vidu-S3 ({len(cases)} cases x {len(base_sizes)} base sizes) ===", flush=True)
        for case in cases:
            cid = case["id"]
            for s in base_sizes:
                key_base = ("s3", cid, str(s))
                if key_base in existing and existing[key_base].get("status") == "ok":
                    base_rec = existing[key_base]
                    print(f"  [SKIP S3] {cid} {s}", flush=True)
                else:
                    print(f"  [RUN S3]  {cid} {s} ...", flush=True)
                    base_rec = run_s3_base(case, s)
                    append_result(base_rec)
                    existing[key_base] = base_rec
                    print(f"    -> {base_rec['status']} | fps={base_rec.get('fps','-')} | wall={base_rec.get('wall_s','-')}s | peak_gpu={base_rec.get('peak_gpu_gib','-')} GiB", flush=True)

                if s in upscale_set and base_rec.get("status") == "ok":
                    lbl2x = f"{s}+2x"
                    key_2x = ("s3", cid, lbl2x)
                    if key_2x in existing and existing[key_2x].get("status") == "ok":
                        print(f"  [SKIP S3] {cid} {lbl2x}", flush=True)
                    else:
                        print(f"  [RUN S3]  {cid} {lbl2x} (NanoVSR 2x) ...", flush=True)
                        base_mp4 = BENCH_ROOT / base_rec["video_rel"]
                        out_mp4 = BENCH_ROOT / "videos" / "s3" / cid / lbl2x / "output.mp4"
                        try:
                            vsr = run_nanovsr_on_mp4(base_mp4, Path(case["s3_audio"]), out_mp4,
                                                     base_rec["base_width"], base_rec["base_height"], 120)
                            st = dict(base_rec["stages"])
                            st["nanovsr_s"] = round(float(vsr["nanovsr_s"]), 3)
                            tot_warm = base_rec["warm_s"] + float(vsr["nanovsr_s"])
                            tot_wall = base_rec["wall_s"] + float(vsr["load_s"]) + float(vsr["nanovsr_s"])
                            rec2x = {
                                "model": "s3", "case_id": cid, "size_label": lbl2x,
                                "short_side": s, "scale": 2,
                                "base_width": base_rec["base_width"], "base_height": base_rec["base_height"],
                                "out_width": base_rec["base_width"] * 2, "out_height": base_rec["base_height"] * 2,
                                "frames": base_rec["frames"],
                                "status": "ok",
                                "video_rel": str(out_mp4.relative_to(BENCH_ROOT)).replace("\\", "/"),
                                "poster_rel": str(out_mp4.with_suffix(".jpg").relative_to(BENCH_ROOT)).replace("\\", "/"),
                                "wall_s": round(tot_wall, 3),
                                "warm_s": round(tot_warm, 3),
                                "fps": round(base_rec["frames"] / max(tot_warm, 1e-6), 3),
                                "peak_gpu_gib": round(max(base_rec["peak_gpu_gib"], float(vsr["peak_gpu_gib"])), 3),
                                "stages": st,
                                "nanovsr_fps": round(float(vsr["nanovsr_fps"]), 2),
                            }
                        except Exception as e:
                            rec2x = {
                                "model": "s3", "case_id": cid, "size_label": lbl2x,
                                "short_side": s, "scale": 2,
                                "base_width": base_rec["base_width"], "base_height": base_rec["base_height"],
                                "out_width": base_rec["base_width"] * 2, "out_height": base_rec["base_height"] * 2,
                                "status": "error", "error": str(e),
                            }
                        append_result(rec2x)
                        existing[key_2x] = rec2x
                        print(f"    -> {rec2x['status']} | fps={rec2x.get('fps','-')} | vsr={rec2x.get('stages',{}).get('nanovsr_s','-')}s | peak_gpu={rec2x.get('peak_gpu_gib','-')} GiB", flush=True)
            rebuild_html()

    # ---------------- Phase 2: SenseNova-Realita H3 ----------------
    if "h3" in selected_models:
        from tokenizers import Tokenizer
        bundle = resolve_bundle(H3_MODEL_ROOT, variant="nvfp4-base", vae="fast8")
        tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))
        cond_cache_dir = BENCH_ROOT / "h3_cond_cache"
        cond_cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"=== Running H3 SenseNova-Realita ({len(cases)} cases x {len(base_sizes)} base sizes) ===", flush=True)
        daemon = H3DaemonClient()
        h3_2x_queue: list[tuple[dict, int, dict]] = []
        case_cold_text: dict[str, float] = {}
        try:
            for case in cases:
                cid = case["id"]
                for s in base_sizes:
                    key_base = ("h3", cid, str(s))
                    if key_base in existing and existing[key_base].get("status") == "ok":
                        base_rec = existing[key_base]
                        print(f"  [SKIP H3] {cid} {s}", flush=True)
                    else:
                        print(f"  [RUN H3]  {cid} {s} ...", flush=True)
                        if s >= 640:
                            # Start fresh daemon for 640/768 so promoted INT8 weights from smaller sizes
                            # do not push peak VRAM past the 29 GiB Windows WDDM ceiling.
                            daemon.close()
                        out_dir = BENCH_ROOT / "videos" / "h3" / cid / str(s)
                        try:
                            req, w, h, driving, drv_wav = prepare_h3_request(case, s, out_dir, tok, bundle, cond_cache_dir)
                            t0 = time.time()
                            res = daemon.run_request(out_dir / "request.json")
                            mux_t0 = time.time()
                            out_mp4 = mux_h3_mp4(out_dir, w, h, driving)
                            mux_s = time.time() - mux_t0
                            wall_s = time.time() - t0

                            text_s = float(res.get("text_encode_s", 0.0))
                            if text_s > 1.0:
                                case_cold_text[cid] = text_s
                            cond_s = float(res.get("condition_encode_s", 0.0))
                            prefill_s = float(res.get("prefill_s", 0.0))
                            denoise_s = float(res.get("total_denoise_s", 0.0))
                            kv_s = float(res.get("total_kv_commit_s", 0.0))
                            vae_s = float(res.get("vae_decode_s", 0.0))
                            aud_s = float(res.get("audio_decode_s", 0.0))
                            frames = int(res.get("frames", 124))
                            gen_s = prefill_s + denoise_s + kv_s + vae_s + aud_s
                            base_rec = {
                                "model": "h3", "case_id": cid, "size_label": str(s),
                                "short_side": s, "scale": 1,
                                "base_width": w, "base_height": h,
                                "out_width": w, "out_height": h,
                                "frames": 120, "raw_frames": frames,
                                "status": "ok",
                                "video_rel": str(out_mp4.relative_to(BENCH_ROOT)).replace("\\", "/"),
                                "poster_rel": str(out_mp4.with_suffix(".jpg").relative_to(BENCH_ROOT)).replace("\\", "/"),
                                "wall_s": round(wall_s, 3),
                                "warm_s": round(gen_s, 3),
                                "fps": round(frames / max(gen_s, 1e-6), 3),
                                "steady_chunk_fps": round(float(res.get("steady_chunk_fps", 0.0)), 3),
                                "ttff_s": round(float(res.get("ttff_s", 0.0)), 3),
                                "peak_gpu_gib": round(float(res.get("peak_gpu_gib", 0.0)), 3),
                                "dxgi_peak_gpu_gib": round(float(res.get("dxgi_peak_gpu_gib", 0.0)), 3),
                                "dit_resident_gib": round(float(res.get("dit_resident_gib", 0.0)), 3),
                                "session_cache_hit": bool(res.get("session_cache_hit", False)),
                                "stages": {
                                    "condition_encode_s": round(cond_s, 3),
                                    "text_encode_s": round(text_s, 3),
                                    "prefill_s": round(prefill_s, 3),
                                    "denoise_s": round(denoise_s, 3),
                                    "kv_commit_s": round(kv_s, 3),
                                    "vae_decode_s": round(vae_s, 3),
                                    "audio_decode_s": round(aud_s, 3),
                                    "nanovsr_s": 0.0,
                                    "mux_s": round(mux_s, 3),
                                },
                            }
                        except Exception as e:
                            w, h = compute_wh(case["orig_width"], case["orig_height"], s)
                            base_rec = {
                                "model": "h3", "case_id": cid, "size_label": str(s),
                                "short_side": s, "scale": 1,
                                "base_width": w, "base_height": h, "out_width": w, "out_height": h,
                                "status": "error", "error": str(e)[-400:],
                            }
                            daemon.close()  # restart clean daemon after any error/OOM
                        append_result(base_rec)
                        existing[key_base] = base_rec
                        print(f"    -> {base_rec['status']} | steady_fps={base_rec.get('steady_chunk_fps','-')} | gen={base_rec.get('warm_s','-')}s | peak_gpu={base_rec.get('peak_gpu_gib','-')} GiB (DXGI {base_rec.get('dxgi_peak_gpu_gib','-')} GiB)", flush=True)

                    if s in upscale_set and base_rec.get("status") == "ok":
                        lbl2x = f"{s}+2x"
                        key_2x = ("h3", cid, lbl2x)
                        if not (key_2x in existing and existing[key_2x].get("status") == "ok"):
                            h3_2x_queue.append((case, s, base_rec))
                rebuild_html()
        finally:
            daemon.close()

        # Run H3 +2x NanoVSR pass after daemon closes (100% isolated VRAM!)
        if h3_2x_queue:
            print(f"=== Running H3 NanoVSR 2x pass ({len(h3_2x_queue)} videos) ===", flush=True)
            for case, s, base_rec in h3_2x_queue:
                cid = case["id"]
                lbl2x = f"{s}+2x"
                key_2x = ("h3", cid, lbl2x)
                base_mp4 = BENCH_ROOT / base_rec["video_rel"]
                out_mp4 = BENCH_ROOT / "videos" / "h3" / cid / lbl2x / "output.mp4"
                audio_wav = base_mp4.parent / ("source_audio.wav" if case["h3_mode"] == "refa2v" else "audio.wav")
                print(f"  [RUN H3 2x] {cid} {lbl2x} ...", flush=True)
                try:
                    vsr = run_nanovsr_on_mp4(base_mp4, audio_wav if audio_wav.is_file() else None, out_mp4,
                                             base_rec["base_width"], base_rec["base_height"], 120)
                    st = dict(base_rec["stages"])
                    st["nanovsr_s"] = round(float(vsr["nanovsr_s"]), 3)
                    tot_warm = base_rec["warm_s"] + float(vsr["nanovsr_s"])
                    tot_wall = base_rec["wall_s"] + float(vsr["load_s"]) + float(vsr["nanovsr_s"])
                    rec2x = {
                        "model": "h3", "case_id": cid, "size_label": lbl2x,
                        "short_side": s, "scale": 2,
                        "base_width": base_rec["base_width"], "base_height": base_rec["base_height"],
                        "out_width": base_rec["base_width"] * 2, "out_height": base_rec["base_height"] * 2,
                        "frames": 120,
                        "status": "ok",
                        "video_rel": str(out_mp4.relative_to(BENCH_ROOT)).replace("\\", "/"),
                        "poster_rel": str(out_mp4.with_suffix(".jpg").relative_to(BENCH_ROOT)).replace("\\", "/"),
                        "wall_s": round(tot_wall, 3),
                        "warm_s": round(tot_warm, 3),
                        "fps": round(120.0 / max(tot_warm, 1e-6), 3),
                        "steady_chunk_fps": round(120.0 / max(120.0 / max(base_rec.get("steady_chunk_fps", 1e-6), 1e-6) + float(vsr["nanovsr_s"]), 1e-6), 3),
                        "ttff_s": base_rec.get("ttff_s", 0.0),
                        "peak_gpu_gib": round(max(base_rec["peak_gpu_gib"], float(vsr["peak_gpu_gib"])), 3),
                        "dxgi_peak_gpu_gib": base_rec.get("dxgi_peak_gpu_gib", 0.0),
                        "stages": st,
                        "nanovsr_fps": round(float(vsr["nanovsr_fps"]), 2),
                    }
                except Exception as e:
                    rec2x = {
                        "model": "h3", "case_id": cid, "size_label": lbl2x,
                        "short_side": s, "scale": 2,
                        "base_width": base_rec["base_width"], "base_height": base_rec["base_height"],
                        "out_width": base_rec["base_width"] * 2, "out_height": base_rec["base_height"] * 2,
                        "status": "error", "error": str(e),
                    }
                append_result(rec2x)
                existing[key_2x] = rec2x
            rebuild_html()

    rebuild_html()
    print("=== Benchmark run finished ===", flush=True)


if __name__ == "__main__":
    main()
