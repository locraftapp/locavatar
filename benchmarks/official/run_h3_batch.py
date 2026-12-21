#!/usr/bin/env python3
"""Batch runner for SenseNova-Realita-V1.0 (H3) + FAST8 VAE across all 18 official cases x 12 sizes.

Portable across RTX 4090 (SM89, 24 GiB, ConvRot-256 NVFP4 via INT8 TC) and
RTX 5090 (SM120, 32 GiB, SVDQuant-r32 NVFP4 hardware FP4 TC):
- Phase 2A: Persistent `h3_stream_daemon --daemon` (4-step Renoise + FAST8 VAE + SageAttention)
            with disk Qwen3-VL condition caching and 20 ms NVML GPU VRAM peak sampling.
- Phase 2B: After daemon exits, runs native NanoVSR-644k GPU 2x upscaling on lossless raw RGB
            for the five +2x presets (288+2x .. 544+2x).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from _bench_common import (
    BASE_SPECS,
    H3_SCRIPTS_DIR,
    NvmlSampler,
    build_cuda_env,
    default_benchmark_dir,
    default_h3_models,
    detect_gpu_info,
    find_repo_binary,
    h3_stream_vram_budget,
    sha256_file,
)

if str(H3_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS_DIR))

from h3_bundle import resolve_bundle
from h3_live_worker import NanoVSRGpuUpscaler
from h3_references import prepare as prepare_refs
from h3_tokenizer import configure as configure_tokenizer

# 17*7 + 5 = 124 frames (5.167 s at 24 fps); muxed MP4 trimmed to exact 120 frames (5.000 s)
GEN_FRAMES = 124
DELIVER_FRAMES = 120


def prepare_driving_audio_pcm(driving_audio: Path, out: Path, frames: int) -> tuple[Path, Path]:
    samples = (math.ceil(frames / 24.0 * 32000.0) + 799) // 800 * 800
    data = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(driving_audio), "-t", str(frames / 24.0),
            "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
        ]
    )
    pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    planar = np.zeros((2, samples), dtype="<f4")
    n = min(len(pcm), samples)
    if n > 0:
        planar[:, :n] = pcm[:n].T
    pcm_path = out / "source_audio.pcm.f32"
    pcm_path.write_bytes(planar.tobytes())
    wav_path = out / "source_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", "32000", "-ac", "2",
            "-i", "pipe:0", "-t", "5.0", "-c:a", "pcm_f32le", str(wav_path),
        ],
        input=planar.T.tobytes(),
        check=True,
    )
    return pcm_path, wav_path


def mux_raw_rgb_to_mp4(rgb_path: Path, audio_wav: Path | None, width: int, height: int, out_mp4: Path) -> float:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", "24", "-i", str(rgb_path),
    ]
    if audio_wav is not None and audio_wav.is_file():
        cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += [
        "-t", "5.0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return time.monotonic() - t0


def is_done(mp4: Path) -> bool:
    jp = mp4.with_suffix(".json")
    if not (mp4.is_file() and mp4.stat().st_size > 10000 and jp.is_file()):
        return False
    try:
        return json.loads(jp.read_text(encoding="utf-8")).get("status") == "passed"
    except Exception:
        return False


class H3DaemonClient:
    def __init__(self, binary: Path, extra_env: dict[str, str] | None = None):
        self.binary = binary
        self.extra_env = dict(extra_env or {})
        self.proc = None
        self.start()

    def start(self):
        self.stop()
        env = build_cuda_env(self.extra_env)
        self.proc = subprocess.Popen(
            [str(self.binary), "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )

    def run_request(self, req_path: Path) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        msg = json.dumps({"cmd": "run_request", "request_path": str(req_path)})
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(msg + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"h3_stream_daemon exited unexpectedly with rc={rc}")
            s = line.strip()
            if not s.startswith("{"):
                continue
            compact = s.replace(" ", "")
            if '"event":"error"' in compact or '"status":"failed"' in compact:
                try:
                    data = json.loads(s)
                    raise RuntimeError(data.get("error", s))
                except json.JSONDecodeError:
                    raise RuntimeError(s)
            if '"event":"done"' in compact or '"status":"streaming_complete"' in compact:
                return json.loads(s)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        self.proc = None


def main() -> None:
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--h3-models", type=Path, default=default_h3_models())
    ap.add_argument("--daemon-bin", type=Path, default=None, help="Path to compiled h3_stream_daemon")
    ap.add_argument("--variant", default="nvfp4-auto", help="DiT variant (nvfp4-auto|nvfp4-base|nvfp4-svdquant|int8)")
    ap.add_argument("--cases", type=str, default="", help="Comma-separated case IDs")
    ap.add_argument("--sizes", type=str, default="", help="Comma-separated short_side values, e.g. 384,480")
    ap.add_argument("--force", action="store_true", help="Re-run even if output mp4/json already exist")
    cli = ap.parse_args()

    bench_dir = cli.benchmark_dir.expanduser().resolve()
    h3_models = cli.h3_models.expanduser().resolve()
    manifest_path = bench_dir / "cases_manifest.json"
    size_table_path = bench_dir / "size_table.json"
    h3_out_dir = bench_dir / "outputs" / "h3"
    h3_raw_dir = bench_dir / "scratch_h3_raw"
    h3_cond_cache = bench_dir / "h3_cond_cache"

    gpu_info = detect_gpu_info()
    daemon_bin = find_repo_binary("h3_stream_daemon", cli.daemon_bin, gpu_info)

    case_filter = {x.strip() for x in cli.cases.split(",") if x.strip()} if cli.cases else set()
    size_filter = {int(x) for x in cli.sizes.split(",") if x.strip()} if cli.sizes else set()

    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    if case_filter:
        cases = [c for c in cases if c["id"] in case_filter]
    size_table = json.loads(size_table_path.read_text(encoding="utf-8"))
    bundle = resolve_bundle(h3_models, variant=cli.variant, vae="fast8")
    math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))

    h3_out_dir.mkdir(parents=True, exist_ok=True)
    h3_raw_dir.mkdir(parents=True, exist_ok=True)
    h3_cond_cache.mkdir(parents=True, exist_ok=True)

    nvml = NvmlSampler(0)
    gpu_total_mib = nvml.total_mib
    print(
        f"H3 batch starting on {gpu_info['name']} ({gpu_info['sm']}, {gpu_total_mib:.0f} MiB) | "
        f"DiT={bundle.dit.name} ({math_mode}) | TE={bundle.text_encoder.name} | "
        f"binary={daemon_bin} | cases={len(cases)}",
        flush=True,
    )

    case_cond_stats: dict[str, dict] = {}
    pending_2x: list[dict] = []

    daemon = None
    active_specs = [sp for sp in BASE_SPECS if (not size_filter or sp[0] in size_filter)]
    total_base = len(cases) * len(active_specs)
    idx_done = 0
    warmup_done = False

    spec_passes = [
        [sp for sp in active_specs if sp[0] <= 544],
        [sp for sp in active_specs if sp[0] == 640],
        [sp for sp in active_specs if sp[0] >= 768],
    ]
    spec_passes = [p for p in spec_passes if p]

    for pass_idx, pass_specs in enumerate(spec_passes):
        if pass_idx > 0 and daemon is not None:
            daemon.stop()
            daemon = None
            warmup_done = False
        for c in cases:
            cid = c["id"]
            task_mode = "RefA2V"
            case_prep_dir = h3_raw_dir / "_prep" / cid
            case_prep_dir.mkdir(parents=True, exist_ok=True)

            ref_req_by_px: dict[int, dict] = {}
            drv_pcm: Path | None = None
            drv_wav: Path | None = None

            for short_side, do_2x in pass_specs:
                idx_done += 1
                sz_1x = str(short_side)
                sz_2x = f"{short_side}+2x" if do_2x else ""
                w, h = size_table[cid][sz_1x]
                out_1x = h3_out_dir / cid / f"{sz_1x}.mp4"
                out_2x = (h3_out_dir / cid / f"{sz_2x}.mp4") if do_2x else None
                raw_dir = h3_raw_dir / cid / sz_1x
                raw_rgb = raw_dir / "video.rgb"
                raw_audio = raw_dir / "source_audio.wav"

                need_1x = cli.force or (not is_done(out_1x))
                need_2x = bool(do_2x and out_2x is not None and (cli.force or not is_done(out_2x)))

                if not need_1x and not need_2x:
                    continue

                if not need_1x and need_2x and raw_rgb.is_file() and raw_rgb.stat().st_size == GEN_FRAMES * w * h * 3:
                    pending_2x.append({
                        "case_id": cid, "size_label_1x": sz_1x, "size_label_2x": sz_2x,
                        "w": w, "h": h, "raw_rgb": str(raw_rgb),
                        "audio_wav": str(raw_audio) if raw_audio.is_file() else c["driving_audio"],
                        "json_1x": str(out_1x.with_suffix(".json")),
                        "out_2x": str(out_2x), "task_mode": task_mode,
                    })
                    continue

                if daemon is None:
                    daemon = H3DaemonClient(daemon_bin, extra_env={"H3_INT8_WEIGHT_CACHE": "0"})

                ref_max_px = 262144 if short_side <= 384 else (458752 if short_side <= 544 else 1032192)
                if ref_max_px not in ref_req_by_px:
                    class RefArgs:
                        pass
                    ra = RefArgs()
                    ra.first_frame = None
                    ra.last_frame = None
                    ra.reference = [Path(c["image"])]
                    ra.reference_video = []
                    ra.reference_audio = []
                    ra.reference_max_pixels = ref_max_px
                    ra.reference_video_max_pixels = 65536
                    ra.reference_audio_duration = 30.0
                    ra.width = w
                    ra.height = h
                    ra.frames = GEN_FRAMES
                    ra.schedule = "euler"
                    ra.prompt = c["h3_prompt"].strip()
                    ra.ic = False
                    tier_prep_dir = case_prep_dir / f"px_{ref_max_px}"
                    tier_prep_dir.mkdir(parents=True, exist_ok=True)
                    tpl: dict = {}
                    prepare_refs(ra, tier_prep_dir, tok, tpl, {}, sha256_file)
                    if "tokens" not in tpl:
                        ids = tok.encode(c["h3_prompt"].strip(), add_special_tokens=False).ids
                        tpl["tokens"] = ids
                        tpl["text_tags"] = [1] * len(ids)
                    ref_req_by_px[ref_max_px] = tpl
                ref_req_template = ref_req_by_px[ref_max_px]
                if drv_pcm is None:
                    drv_pcm, drv_wav = prepare_driving_audio_pcm(Path(c["driving_audio"]), case_prep_dir, GEN_FRAMES)

                raw_dir.mkdir(parents=True, exist_ok=True)
                budget = h3_stream_vram_budget(short_side, w, h, gpu_total_mib)
                prompt_sig = hashlib.sha1(c["h3_prompt"].strip().encode("utf-8")).hexdigest()[:6]
                case_seed = int(c.get("h3_seed", 42))
                req = {
                    "prompt": c["h3_prompt"].strip(),
                    "width": w,
                    "height": h,
                    "frames": GEN_FRAMES,
                    "fps": 24,
                    "steps": 4,
                    "seed": case_seed,
                    "schedule": "euler",
                    "sampler": "renoise",
                    "video_shift": 5.0,
                    "audio_shift": 3.0,
                    "pi_max_raw_t": 1.0,
                    "pi_final_step_size_scale": 0.5,
                    "math_mode": math_mode,
                    "attention_backend": "sage-int8",
                    "qwen_weight_loading": "mmap",
                    "video_vae_tile_size": 16,
                    "reuse_last_step_kv": (short_side >= 480),
                    "sink_chunk_num": (0 if short_side >= 480 else 1),
                    "async_vae": budget["async_vae"],
                    "dit_weight_cache_mib": budget["dit_weight_cache_mib"],
                    "dit_weight_cache_reserve_mib": budget["dit_weight_cache_reserve_mib"],
                    "mlp_chunk_rows": budget["mlp_chunk_rows"],
                    "force_vae": True,
                    "driving_audio": True,
                    "source_audio_pcm": str(drv_pcm),
                    "session_cache_key": f"official_v4_{cid}_px{ref_max_px}_{prompt_sig}",
                    "condition_cache_dir": str(h3_cond_cache.resolve()),
                    "output_dir": str(raw_dir.resolve()),
                    "models": bundle.to_engine_models_dict(include_audio_vae=True),
                }
                req.update(ref_req_template)
                raw_segs = c.get("h3_motion_segments") or []
                if raw_segs:
                    tok_segs = []
                    for seg in raw_segs:
                        mt = re.sub(r"<Image (\d+)>", r"<Picture \1>", (seg.get("motion_text") or "").strip())
                        if mt:
                            tok_segs.append({
                                "end_frame": int(seg.get("end_frame", 999999)),
                                "motion_prompt": mt,
                                "tokens": tok.encode(mt, add_special_tokens=False).ids,
                            })
                    if tok_segs:
                        req["motion_segments"] = tok_segs
                        req["motion_prompt"] = tok_segs[0]["motion_prompt"]
                        req["motion_tokens"] = tok_segs[0]["tokens"]
                else:
                    mp_raw = (c.get("h3_motion_prompt") or "").strip()
                    if mp_raw:
                        mp = re.sub(r"<Image (\d+)>", r"<Picture \1>", mp_raw)
                        req["motion_prompt"] = mp
                        req["motion_tokens"] = tok.encode(mp, add_special_tokens=False).ids

                req_path = raw_dir / "request.json"
                req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

                if not warmup_done:
                    warmup_done = True
                    w_req = dict(req, width=288, height=512, frames=39, video_vae_tile_size=16, skip_disk_rgb=True)
                    w_dir = h3_raw_dir / "_warmup"
                    w_dir.mkdir(parents=True, exist_ok=True)
                    w_req["output_dir"] = str(w_dir.resolve())
                    w_path = w_dir / "request.json"
                    w_path.write_text(json.dumps(w_req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    _ = daemon.run_request(w_path)

                try:
                    t_call0 = time.monotonic()
                    try:
                        with nvml.sample_peak() as pk:
                            res = daemon.run_request(req_path)
                        run_peak_mib = pk.peak_mib
                    except Exception as first_err:
                        if "out of memory" not in str(first_err).lower():
                            raise
                        print(f"[H3 OOM-RETRY] {cid} {sz_1x} ({w}x{h}): {first_err} -> retrying safe VRAM budget", flush=True)
                        daemon.start()
                        req["async_vae"] = False
                        req["video_vae_tile_size"] = 16
                        req["dit_weight_cache_mib"] = 1024 if short_side >= 640 else 6144
                        req["dit_weight_cache_reserve_mib"] = 10240
                        req["mlp_chunk_rows"] = 4096
                        req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        w_retry = dict(req, width=288, height=512, frames=22, skip_disk_rgb=True)
                        w_dir = h3_raw_dir / "_warmup"
                        w_dir.mkdir(parents=True, exist_ok=True)
                        w_retry["output_dir"] = str(w_dir.resolve())
                        w_rpath = w_dir / "request_retry.json"
                        w_rpath.write_text(json.dumps(w_retry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        _ = daemon.run_request(w_rpath)
                        t_call0 = time.monotonic()
                        with nvml.sample_peak() as pk:
                            res = daemon.run_request(req_path)
                        run_peak_mib = pk.peak_mib
                    call_s = time.monotonic() - t_call0

                    chunks = res.get("chunk_reports") or []
                    dit_denoise_s = sum(ch.get("denoise_s", 0.0) + ch.get("kv_commit_s", 0.0) for ch in chunks)
                    chunk_dec_s = sum(ch.get("decode_s", 0.0) for ch in chunks)
                    vae_s = res.get("vae_decode_s", chunk_dec_s)
                    vae_drain_s = res.get("vae_drain_s", 0.0)
                    stream_loop_s = res.get("stream_loop_s", 0.0)
                    prefill_s = res.get("prefill_s", 0.0)
                    audio_vae_s = res.get("audio_decode_s", 0.0)
                    text_s = res.get("text_encode_s", 0.0)
                    cond_s = res.get("condition_encode_s", 0.0)
                    cache_hit = bool(res.get("session_cache_hit", False))

                    if not cache_hit and text_s > 0.05:
                        case_cond_stats[cid] = {"qwen_cond_s": text_s, "qwen_peak_mib": run_peak_mib}

                    if stream_loop_s > 0:
                        gen_1x_s = prefill_s + stream_loop_s + audio_vae_s
                    else:
                        gen_1x_s = prefill_s + dit_denoise_s + vae_s + audio_vae_s
                    if gen_1x_s <= 0:
                        gen_1x_s = res.get("wall_s", call_s)
                    fps_1x = GEN_FRAMES / max(gen_1x_s, 1e-6)

                    if drv_wav is not None and not raw_audio.exists():
                        shutil.copy2(drv_wav, raw_audio)
                    mux_s = mux_raw_rgb_to_mp4(raw_rgb, drv_wav, w, h, out_1x)

                    daemon_vram = res.get("vram_mib") or {}
                    rep_1x = {
                        "status": "passed",
                        "gpu_name": gpu_info["name"],
                        "gpu_sm": gpu_info["sm"],
                        "engine": "realita-h3",
                        "task_mode": task_mode,
                        "case_id": cid,
                        "size_label": sz_1x,
                        "base_size": [w, h],
                        "output_size": [w, h],
                        "upscale": 1,
                        "frames": DELIVER_FRAMES,
                        "generated_frames": GEN_FRAMES,
                        "fps": 24,
                        "seed": case_seed,
                        "dit_checkpoint": bundle.dit.name,
                        "nvfp4_backend": res.get("nvfp4_backend", ""),
                        "dit_resident_gib": res.get("dit_resident_gib", 0.0),
                        "session_cache_hit": cache_hit,
                        "steady_chunk_fps": res.get("steady_chunk_fps", 0.0),
                        "e2e_stream_fps": res.get("e2e_stream_fps", 0.0),
                        "ttff_s": res.get("ttff_s", 0.0),
                        "stage_timings_s": {
                            "qwen_cond": text_s,
                            "audio_ref_prep": max(0.0, cond_s - text_s),
                            "prefill": prefill_s,
                            "dit_denoise": dit_denoise_s,
                            "video_vae": vae_s,
                            "vae_drain": vae_drain_s,
                            "audio_vae": audio_vae_s,
                            "nanovsr": 0.0,
                            "mux": mux_s,
                        },
                        "vram_mib": {
                            "qwen_peak": case_cond_stats.get(cid, {}).get("qwen_peak_mib", 0.0),
                            "prefill_peak": daemon_vram.get("after_prefill", 0.0),
                            "dit_peak": daemon_vram.get("chunk_peak", run_peak_mib),
                            "nanovsr_peak": 0.0,
                            "run_peak": run_peak_mib,
                            "gpu_total": gpu_total_mib,
                        },
                        "generation_seconds": gen_1x_s,
                        "generation_fps": fps_1x,
                        "wall_s": res.get("wall_s", call_s),
                        "chunk_reports": chunks,
                    }
                    out_1x.with_suffix(".json").write_text(
                        json.dumps(rep_1x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )

                    if need_2x and out_2x is not None:
                        pending_2x.append({
                            "case_id": cid, "size_label_1x": sz_1x, "size_label_2x": sz_2x,
                            "w": w, "h": h, "raw_rgb": str(raw_rgb),
                            "audio_wav": str(drv_wav) if drv_wav else c["driving_audio"],
                            "json_1x": str(out_1x.with_suffix(".json")),
                            "out_2x": str(out_2x), "task_mode": task_mode,
                        })
                    else:
                        raw_rgb.unlink(missing_ok=True)

                    print(
                        f"[H3 2A {idx_done}/{total_base}] {cid} {sz_1x} ({w}x{h}): "
                        f"gen={gen_1x_s:.2f}s ({fps_1x:.2f} fps, steady={res.get('steady_chunk_fps', 0):.2f} fps) "
                        f"vram_peak={run_peak_mib:.0f} MiB backend={res.get('nvfp4_backend', '')}",
                        flush=True,
                    )
                except Exception as err:
                    print(f"[H3 ERR {idx_done}/{total_base}] {cid} {sz_1x} ({w}x{h}): {err}", flush=True)
                    err_rep = {
                        "status": "failed", "engine": "realita-h3", "task_mode": task_mode,
                        "case_id": cid, "size_label": sz_1x, "base_size": [w, h], "upscale": 1,
                        "error": str(err),
                    }
                    out_1x.parent.mkdir(parents=True, exist_ok=True)
                    out_1x.with_suffix(".json").write_text(
                        json.dumps(err_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    if need_2x and out_2x is not None:
                        out_2x.with_suffix(".json").write_text(
                            json.dumps(dict(err_rep, size_label=sz_2x, upscale=2), ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                    raw_rgb.unlink(missing_ok=True)
                    if daemon is not None:
                        daemon.start()

    if daemon is not None:
        daemon.stop()
        time.sleep(1.0)
    print(f"Phase 2A complete! Starting Phase 2B (NanoVSR 2x on {len(pending_2x)} clips)...", flush=True)

    if pending_2x:
        import torch
        nanovsr_weights = bundle.nanovsr or (h3_models / "upscale_models" / "nanovsr_644k_x4.safetensors")
        upscaler = NanoVSRGpuUpscaler(nanovsr_weights, device="cuda:0")
        pending_2x.sort(key=lambda x: (x["w"], x["h"], x["case_id"]))
        warmed_sr: set[tuple[int, int]] = set()

        for k, item in enumerate(pending_2x, 1):
            cid = item["case_id"]
            w, h = item["w"], item["h"]
            raw_rgb = Path(item["raw_rgb"])
            out_2x = Path(item["out_2x"])
            audio_wav = Path(item["audio_wav"]) if item["audio_wav"] else None
            rep_1x = json.loads(Path(item["json_1x"]).read_text(encoding="utf-8"))
            try:
                rgb_bytes = raw_rgb.read_bytes()
                n_raw_frames = len(rgb_bytes) // (w * h * 3)
                use_frames = min(DELIVER_FRAMES, n_raw_frames)
                rgb_use = rgb_bytes[: use_frames * w * h * 3]

                if (w, h) not in warmed_sr:
                    _ = upscaler.upscale(rgb_use[: min(15, use_frames) * w * h * 3], min(15, use_frames), w, h, 2)
                    torch.cuda.synchronize()
                    warmed_sr.add((w, h))

                torch.cuda.synchronize()
                with nvml.sample_peak() as pk:
                    t0 = time.monotonic()
                    up_bytes = upscaler.upscale(rgb_use, use_frames, w, h, 2)
                    torch.cuda.synchronize()
                    sr_s = time.monotonic() - t0
                sr_peak_mib = pk.peak_mib

                up_rgb_path = raw_rgb.with_name("video_2x.rgb")
                up_rgb_path.write_bytes(up_bytes)
                mux_s = mux_raw_rgb_to_mp4(up_rgb_path, audio_wav, w * 2, h * 2, out_2x)
                up_rgb_path.unlink(missing_ok=True)
                raw_rgb.unlink(missing_ok=True)

                base_gen_s = rep_1x["generation_seconds"]
                base_5s_equiv = base_gen_s * (use_frames / max(rep_1x.get("generated_frames", GEN_FRAMES), 1))
                total_2x_s = base_5s_equiv + sr_s
                fps_2x = use_frames / max(total_2x_s, 1e-6)

                st = dict(rep_1x["stage_timings_s"])
                st["nanovsr"] = sr_s
                st["mux"] = mux_s
                vr = dict(rep_1x["vram_mib"])
                vr["nanovsr_peak"] = sr_peak_mib
                vr["run_peak"] = max(vr.get("dit_peak", 0.0), sr_peak_mib)

                rep_2x = dict(rep_1x)
                rep_2x.update({
                    "size_label": item["size_label_2x"],
                    "output_size": [w * 2, h * 2],
                    "upscale": 2,
                    "stage_timings_s": st,
                    "vram_mib": vr,
                    "generation_seconds": total_2x_s,
                    "generation_fps": fps_2x,
                })
                out_2x.with_suffix(".json").write_text(
                    json.dumps(rep_2x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"[H3 2B {k}/{len(pending_2x)}] {cid} {item['size_label_2x']} ({w*2}x{h*2}): "
                    f"sr={sr_s:.2f}s total={total_2x_s:.2f}s ({fps_2x:.2f} fps) sr_vram={sr_peak_mib:.0f} MiB",
                    flush=True,
                )
            except Exception as err:
                print(f"[H3 2B ERR {k}/{len(pending_2x)}] {cid} {item['size_label_2x']}: {err}", flush=True)
                err_2x = {
                    "status": "failed", "engine": "realita-h3", "task_mode": item["task_mode"],
                    "case_id": cid, "size_label": item["size_label_2x"], "base_size": [w, h], "upscale": 2,
                    "error": str(err),
                }
                out_2x.with_suffix(".json").write_text(
                    json.dumps(err_2x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                raw_rgb.unlink(missing_ok=True)

    nvml.close()
    print("H3 batch complete!", flush=True)


if __name__ == "__main__":
    main()
