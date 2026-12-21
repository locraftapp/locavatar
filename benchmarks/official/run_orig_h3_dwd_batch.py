#!/usr/bin/env python3
"""Batch runner for Original MiniMax-H3 REF2VA + Pi-H3 1.5 2-step DWD (NVFP4 ConvRot-256 folded)
across all 18 official cases x 12 short-side sizes (288..768, incl. 5 +2x NanoVSR presets).

Portable across RTX 4090 (SM89, 24 GiB) and RTX 5090 (SM120, 32 GiB):
- Phase 2A: Native `h3_generate` with 4-bit NVFP4 Qwen3-VL + NVFP4 ConvRot-256 folded Pi 2-step DWD
            (0 Video VAE decode; step1/step2 timing + 20 ms NVML peak VRAM + automatic 24G/32G cache sizing).
- Phase 2B: Native NanoVSR-644k GPU 2x upscaling on lossless raw RGB for the five +2x presets.
"""
from __future__ import annotations

import argparse
import json
import math
import re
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
    default_orig_h3_dit,
    detect_gpu_info,
    find_repo_binary,
    h3_dwd_vram_budget,
    sha256_file,
)

if str(H3_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS_DIR))

from h3_bundle import resolve_bundle
from h3_live_worker import NanoVSRGpuUpscaler
from h3_references import prepare as prepare_refs
from h3_tokenizer import configure as configure_tokenizer

GEN_FRAMES = 124
DELIVER_FRAMES = 120


def prepare_driving_pcm(wav_path: Path, out: Path, frames: int) -> Path:
    samples = (math.ceil(frames / 24.0 * 32000.0) + 799) // 800 * 800
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(wav_path), "-t", str(frames / 24.0),
        "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
    ])
    pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    planar = np.zeros((2, samples), dtype="<f4")
    n = min(len(pcm), samples)
    if n > 0:
        planar[:, :n] = pcm[:n].T
    p = out / "source_audio.pcm.f32"
    p.write_bytes(planar.tobytes())
    return p


def mux_mp4(raw_rgb: Path, audio_wav: Path, w: int, h: int, out_mp4: Path) -> float:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", "24", "-i", str(raw_rgb),
        "-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0",
        "-t", "5.0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_mp4),
    ], check=True)
    return time.monotonic() - t0


def is_done(mp4: Path) -> bool:
    jp = mp4.with_suffix(".json")
    if not (mp4.is_file() and mp4.stat().st_size > 10000 and jp.is_file()):
        return False
    try:
        return json.loads(jp.read_text(encoding="utf-8")).get("status") == "passed"
    except Exception:
        return False


def run_h3_generate(h3_gen_bin: Path, req_path: Path, env: dict[str, str], nvml: NvmlSampler) -> tuple[int, dict, float, float, list[str]]:
    marks: dict[str, float] = {}
    tail: list[str] = []
    t0 = time.monotonic()
    with nvml.sample_peak() as pk:
        proc = subprocess.Popen(
            [str(h3_gen_bin), str(req_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                tail.append(s)
                if len(tail) > 25:
                    tail.pop(0)
            if s.startswith("denoise step 1/"):
                marks["s1"] = time.monotonic()
            elif s.startswith("denoise step 2/"):
                marks["s2"] = time.monotonic()
            elif "decode native DWD" in s:
                marks["dec"] = time.monotonic()
        rc = proc.wait()
    wall_s = time.monotonic() - t0
    return rc, marks, wall_s, pk.peak_mib, tail


def main() -> None:
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--h3-models", type=Path, default=default_h3_models())
    ap.add_argument("--dit", type=Path, default=default_orig_h3_dit(),
                    help="Folded Original H3 REF2VA + Pi-H3 1.5 2-step DWD NVFP4 checkpoint")
    ap.add_argument("--h3-bin", type=Path, default=None, help="Path to compiled h3_generate")
    ap.add_argument("--cases", type=str, default="")
    ap.add_argument("--sizes", type=str, default="")
    ap.add_argument("--force", action="store_true")
    cli = ap.parse_args()

    bench_dir = cli.benchmark_dir.expanduser().resolve()
    h3_models = cli.h3_models.expanduser().resolve()
    orig_dwd_dit = cli.dit.expanduser().resolve()
    if not orig_dwd_dit.is_file():
        raise FileNotFoundError(
            f"Missing folded Original H3 Pi 2-step DWD DiT: {orig_dwd_dit}\n"
            f"Generate it with engines/nvidia/h3/scripts/quantize_realita_nvfp4.py "
            f"--dit minimax_h3_ref2va_pruned_int8_convrot.safetensors "
            f"--merge-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors --output {orig_dwd_dit}"
        )

    gpu_info = detect_gpu_info()
    h3_gen_bin = find_repo_binary("h3_generate", cli.h3_bin, gpu_info)
    bundle = resolve_bundle(h3_models, explicit_dit=orig_dwd_dit, vae="fast8")
    math_mode = "nvfp4" if "nvfp4" in orig_dwd_dit.name.lower() else "int8"

    manifest_path = bench_dir / "cases_manifest.json"
    size_table_path = bench_dir / "size_table.json"
    out_dir = bench_dir / "outputs" / "orig_h3_dwd"
    raw_root = bench_dir / "scratch_orig_h3_dwd"

    case_filter = {x.strip() for x in cli.cases.split(",") if x.strip()} if cli.cases else set()
    size_filter = {int(x) for x in cli.sizes.split(",") if x.strip()} if cli.sizes else set()

    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    if case_filter:
        cases = [c for c in cases if c["id"] in case_filter]
    size_table = json.loads(size_table_path.read_text(encoding="utf-8"))
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    nvml = NvmlSampler(0)
    env = build_cuda_env({"H3_DIT_MMAP_WEIGHTS": "1", "H3_INT8_WEIGHT_CACHE": "0"})

    active_specs = [sp for sp in BASE_SPECS if (not size_filter or sp[0] in size_filter)]
    total_base = len(cases) * len(active_specs)
    idx_done = 0
    pending_2x: list[dict] = []

    print(
        f"Orig H3 + Pi 2-step DWD ({math_mode}) batch starting on {gpu_info['name']} "
        f"({gpu_info['sm']}, {nvml.total_mib:.0f} MiB) | DiT={orig_dwd_dit.name} | "
        f"TE={bundle.text_encoder.name} | cases={len(cases)}, base_jobs={total_base}",
        flush=True,
    )

    for c in cases:
        cid = c["id"]
        full_prompt = c["h3_prompt"].strip()
        mp = (c.get("h3_motion_prompt") or "").strip()
        if mp and mp not in full_prompt:
            full_prompt = full_prompt + "\n\n" + re.sub(r"<Image (\d+)>", r"<Picture \1>", mp)
        case_seed = int(c.get("h3_seed", 42))

        prep_dir = raw_root / "_prep" / cid
        prep_dir.mkdir(parents=True, exist_ok=True)
        drv_pcm: Path | None = None
        ref_by_px: dict[int, dict] = {}

        for short_side, do_2x in active_specs:
            idx_done += 1
            sz_1x = str(short_side)
            sz_2x = f"{short_side}+2x" if do_2x else ""
            w, h = size_table[cid][sz_1x]
            out_1x = out_dir / cid / f"{sz_1x}.mp4"
            out_2x = (out_dir / cid / f"{sz_2x}.mp4") if do_2x else None
            raw_dir = raw_root / cid / sz_1x
            raw_rgb = raw_dir / "video.rgb"

            need_1x = cli.force or (not is_done(out_1x))
            need_2x = bool(do_2x and out_2x is not None and (cli.force or not is_done(out_2x)))
            if not need_1x and not need_2x:
                continue

            if not need_1x and need_2x and raw_rgb.is_file() and raw_rgb.stat().st_size == GEN_FRAMES * w * h * 3:
                pending_2x.append({
                    "case_id": cid, "size_label_1x": sz_1x, "size_label_2x": sz_2x,
                    "w": w, "h": h, "raw_rgb": str(raw_rgb),
                    "audio_wav": c["driving_audio"],
                    "json_1x": str(out_1x.with_suffix(".json")),
                    "out_2x": str(out_2x),
                })
                continue

            ref_max_px = 262144 if short_side <= 384 else (458752 if short_side <= 544 else 1032192)
            if ref_max_px not in ref_by_px:
                class RA:
                    pass
                ra = RA()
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
                ra.schedule = "piflow"
                ra.prompt = full_prompt
                ra.ic = False
                tier_dir = prep_dir / f"px_{ref_max_px}"
                tier_dir.mkdir(parents=True, exist_ok=True)
                tpl: dict = {}
                prepare_refs(ra, tier_dir, tok, tpl, {}, sha256_file)
                ref_by_px[ref_max_px] = tpl

            if drv_pcm is None:
                drv_pcm = prepare_driving_pcm(Path(c["driving_audio"]), prep_dir, GEN_FRAMES)

            raw_dir.mkdir(parents=True, exist_ok=True)
            budget = h3_dwd_vram_budget(short_side, w, h, nvml.total_mib)
            req = {
                "mode": "ref2va",
                "prompt": full_prompt,
                "width": w,
                "height": h,
                "frames": GEN_FRAMES,
                "fps": 24,
                "steps": 2,
                "seed": case_seed,
                "schedule": "piflow",
                "video_shift": 12.0,
                "audio_shift": 3.0,
                "pi_max_raw_t": 1.0,
                "pi_final_step_size_scale": 0.5,
                "math_mode": math_mode,
                "attention_backend": "sage-int8",
                "qwen_weight_loading": "mmap",
                "video_vae_tile_size": 16,
                "dit_weight_cache_mib": budget["dit_weight_cache_mib"],
                "dit_weight_cache_reserve_mib": budget["dit_weight_cache_reserve_mib"],
                "mlp_chunk_rows": budget["mlp_chunk_rows"],
                "attention_group_heads": 0,
                "driving_audio": True,
                "source_audio_pcm": str(drv_pcm),
                "output_dir": str(raw_dir.resolve()),
                "models": bundle.to_engine_models_dict(include_audio_vae=True),
            }
            req.update(ref_by_px[ref_max_px])
            req_path = raw_dir / "request.json"
            req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            try:
                rc, marks, wall_s, peak_mib, tail = run_h3_generate(h3_gen_bin, req_path, env, nvml)
                if rc != 0 and any("out of memory" in t.lower() for t in tail):
                    print(f"[ORIG OOM-RETRY] {cid} {sz_1x} ({w}x{h}) -> lowering cache", flush=True)
                    req["dit_weight_cache_mib"] = 1024 if short_side >= 640 else 4096
                    req["dit_weight_cache_reserve_mib"] = 9216
                    req["mlp_chunk_rows"] = 4096
                    req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    rc, marks, wall_s, peak_mib, tail = run_h3_generate(h3_gen_bin, req_path, env, nvml)
                if rc != 0:
                    raise RuntimeError(f"h3_generate rc={rc}: {' | '.join(tail[-5:])}")

                gm = json.loads((raw_dir / "generation.json").read_text(encoding="utf-8"))
                raw_dit_s = float(gm.get("denoise_seconds", 0.0))
                s1 = (marks["s2"] - marks["s1"]) if ("s1" in marks and "s2" in marks) else (raw_dit_s / 2.0)
                s2 = (marks["dec"] - marks["s2"]) if ("s2" in marks and "dec" in marks) else (raw_dit_s / 2.0)
                steady_dit_s = 2.0 * s2 if (s2 > 0.05 and s2 < raw_dit_s) else raw_dit_s
                dec_s = float(gm.get("video_decode_seconds", 0.0))
                text_s = float(gm.get("text_encode_seconds", 0.0))
                cond_s = float(gm.get("condition_encode_seconds", 0.0))
                gen_1x_s = steady_dit_s + dec_s
                fps_1x = GEN_FRAMES / max(gen_1x_s, 1e-6)

                mux_s = mux_mp4(raw_rgb, Path(c["driving_audio"]), w, h, out_1x)
                for tmpf in raw_dir.glob("*.f32"):
                    tmpf.unlink(missing_ok=True)

                rep_1x = {
                    "status": "passed",
                    "gpu_name": gpu_info["name"],
                    "gpu_sm": gpu_info["sm"],
                    "engine": "orig-h3-pi2-dwd",
                    "task_mode": "RefA2V (Pi 2-step DWD)",
                    "case_id": cid,
                    "size_label": sz_1x,
                    "base_size": [w, h],
                    "output_size": [w, h],
                    "upscale": 1,
                    "frames": DELIVER_FRAMES,
                    "generated_frames": GEN_FRAMES,
                    "fps": 24,
                    "steps": 2,
                    "seed": case_seed,
                    "dit_checkpoint": orig_dwd_dit.name,
                    "generation_seconds": gen_1x_s,
                    "generation_fps": fps_1x,
                    "steady_chunk_fps": fps_1x,
                    "wall_s": wall_s,
                    "stage_timings_s": {
                        "qwen_cond": text_s,
                        "audio_ref_prep": cond_s,
                        "step1_cold": s1,
                        "step2_warm": s2,
                        "dit_denoise": steady_dit_s,
                        "dit_raw_total": raw_dit_s,
                        "dwd_decode": dec_s,
                        "nanovsr": 0.0,
                        "mux": mux_s,
                    },
                    "vram_mib": {
                        "run_peak": peak_mib,
                        "dit_peak": peak_mib,
                        "nanovsr_peak": 0.0,
                        "gpu_total": nvml.total_mib,
                    },
                }
                out_1x.with_suffix(".json").write_text(
                    json.dumps(rep_1x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )

                if need_2x and out_2x is not None:
                    pending_2x.append({
                        "case_id": cid, "size_label_1x": sz_1x, "size_label_2x": sz_2x,
                        "w": w, "h": h, "raw_rgb": str(raw_rgb),
                        "audio_wav": c["driving_audio"],
                        "json_1x": str(out_1x.with_suffix(".json")),
                        "out_2x": str(out_2x),
                    })
                else:
                    raw_rgb.unlink(missing_ok=True)

                print(
                    f"[ORIG 2A {idx_done:3d}/{total_base}] {cid:<20s} {sz_1x:<3s} ({w}x{h}) | "
                    f"s1={s1:4.2f}s s2={s2:4.2f}s dit2={steady_dit_s:5.2f}s dwd={dec_s:4.2f}s -> "
                    f"gen={gen_1x_s:5.2f}s ({fps_1x:5.2f} fps) | wall={wall_s:4.1f}s vram={peak_mib/1024:5.2f}G",
                    flush=True,
                )
            except Exception as err:
                print(f"[ORIG ERR {idx_done:3d}/{total_base}] {cid} {sz_1x} ({w}x{h}): {err}", flush=True)
                err_rep = {
                    "status": "failed", "engine": "orig-h3-pi2-dwd", "case_id": cid,
                    "size_label": sz_1x, "base_size": [w, h], "upscale": 1, "error": str(err),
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

    print(f"Phase 2A complete! Starting Phase 2B (NanoVSR 2x on {len(pending_2x)} clips)...", flush=True)

    if pending_2x:
        import torch
        nanovsr_weights = bundle.nanovsr or (h3_models / "upscale_models" / "nanovsr_644k_x4.safetensors")
        upscaler = NanoVSRGpuUpscaler(nanovsr_weights, device="cuda:0")
        pending_2x.sort(key=lambda x: (x["w"], x["h"], x["case_id"]))
        warmed: set[tuple[int, int]] = set()

        for k, item in enumerate(pending_2x, 1):
            cid = item["case_id"]
            w, h = item["w"], item["h"]
            raw_rgb = Path(item["raw_rgb"])
            out_2x = Path(item["out_2x"])
            audio_wav = Path(item["audio_wav"])
            rep_1x = json.loads(Path(item["json_1x"]).read_text(encoding="utf-8"))
            try:
                rgb_bytes = raw_rgb.read_bytes()
                n_raw = len(rgb_bytes) // (w * h * 3)
                use_frames = min(DELIVER_FRAMES, n_raw)
                rgb_use = rgb_bytes[: use_frames * w * h * 3]

                if (w, h) not in warmed:
                    _ = upscaler.upscale(rgb_use[: min(15, use_frames) * w * h * 3], min(15, use_frames), w, h, 2)
                    torch.cuda.synchronize()
                    warmed.add((w, h))

                torch.cuda.synchronize()
                with nvml.sample_peak() as pk:
                    t0 = time.monotonic()
                    up_bytes = upscaler.upscale(rgb_use, use_frames, w, h, 2)
                    torch.cuda.synchronize()
                    sr_s = time.monotonic() - t0
                sr_peak = pk.peak_mib

                up_rgb = raw_rgb.with_name("video_2x.rgb")
                up_rgb.write_bytes(up_bytes)
                mux_s = mux_mp4(up_rgb, audio_wav, w * 2, h * 2, out_2x)
                up_rgb.unlink(missing_ok=True)
                raw_rgb.unlink(missing_ok=True)

                base_5s_equiv = rep_1x["generation_seconds"] * (use_frames / max(rep_1x.get("generated_frames", GEN_FRAMES), 1))
                total_2x_s = base_5s_equiv + sr_s
                fps_2x = use_frames / max(total_2x_s, 1e-6)

                st = dict(rep_1x["stage_timings_s"])
                st["nanovsr"] = sr_s
                st["mux"] = mux_s
                vr = dict(rep_1x["vram_mib"])
                vr["nanovsr_peak"] = sr_peak
                vr["run_peak"] = max(vr.get("dit_peak", 0.0), sr_peak)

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
                    f"[ORIG 2B {k:2d}/{len(pending_2x)}] {cid:<20s} {item['size_label_2x']:<6s} ({w*2}x{h*2}) | "
                    f"sr={sr_s:.2f}s total={total_2x_s:.2f}s ({fps_2x:.2f} fps) sr_vram={sr_peak/1024:.2f}G",
                    flush=True,
                )
            except Exception as err:
                print(f"[ORIG 2B ERR {k}/{len(pending_2x)}] {cid} {item['size_label_2x']}: {err}", flush=True)
                raw_rgb.unlink(missing_ok=True)

    nvml.close()
    print("Orig H3 + Pi 2-step DWD batch complete!", flush=True)


if __name__ == "__main__":
    main()
