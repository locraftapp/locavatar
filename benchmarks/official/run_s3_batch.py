#!/usr/bin/env python3
"""Run all 18 official test cases x 12 sizes on Vidu S3 via `vidu_generate --batch-daemon`.

Automatically adapts cache flags for Blackwell SM120 (RTX 5090: MXFP8 + BF16 text) vs
Ada SM89 (RTX 4090 24 GiB: BF16 backbone/refiner + SageAttention, streaming INT4 text).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from _bench_common import (
    build_cuda_env,
    default_benchmark_dir,
    detect_gpu_info,
    find_repo_binary,
    s3_gpu_profile_flags,
)


def start_daemon(vidu_bin: Path, cfg: dict, gpu_flags: list[str]) -> subprocess.Popen:
    env = build_cuda_env()
    scratch = Path(cfg["scratch_dir"]) / "daemon_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(vidu_bin),
        "--batch-daemon",
        "--model-root", cfg["model_root"],
        "--nanovsr", cfg["nanovsr"],
        "--upscale", "2",
        "--weight-cache", cfg["weight_cache"],
        *gpu_flags,
        "--cpu-threads", str(cfg.get("cpu_threads", 12)),
        "--output", str(scratch),
    ]
    print(f"[daemon] launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    msg = read_event(proc, expected={"batch_daemon_started"})
    print(f"[daemon] started: {msg}", flush=True)
    return proc


def send_cmd(proc: subprocess.Popen, payload: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
    proc.stdin.flush()


def read_event(proc: subprocess.Popen, expected: set[str] | None = None) -> dict:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"vidu_generate daemon exited unexpectedly (rc={proc.poll()}): {err[-2000:]}")
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            print(f"[daemon-log] {line}", flush=True)
            continue
        ev = obj.get("event")
        if expected is None or ev in expected or ev == "error":
            return obj


def preencode_and_load(proc: subprocess.Popen, jobs: list[dict]) -> tuple[dict, dict]:
    seen = {}
    items = []
    for j in jobs:
        cid = j["case_id"]
        if cid in seen:
            continue
        seen[cid] = True
        items.append({
            "key": cid,
            "prompt": j.get("prompt") or "",
            "prompt_file": j.get("prompt_file") or "",
            "duration": float(j.get("duration", 5.0)),
        })
    send_cmd(proc, {"cmd": "preencode_prompts", "items": items})
    p_ev = read_event(proc, expected={"prompts_ready"})
    print(
        f"[daemon] prompts_ready: count={p_ev.get('count')} total_s={p_ev.get('total_s', 0):.2f}s "
        f"vram_text={p_ev.get('vram_text_mib', 0):.0f} MiB",
        flush=True,
    )
    send_cmd(proc, {"cmd": "load_models"})
    r_ev = read_event(proc, expected={"ready"})
    print(
        f"[daemon] ready: model_load_s={r_ev.get('model_load_s', 0):.2f}s "
        f"vram_idle={r_ev.get('vram_idle_mib', 0):.0f} MiB",
        flush=True,
    )
    return p_ev, r_ev


def write_job_jsons(job: dict, ev: dict, gpu_info: dict) -> None:
    st = ev["stages"]
    vr = ev["vram_mib"]
    w, h = int(job["width"]), int(job["height"])
    frames = int(ev.get("frames", 120))
    fps = int(ev.get("fps", 24))
    gpu_total_mib = float(gpu_info["total_mib"])

    vram_1x = {
        "t5_text_peak": vr.get("text_encoder", 0.0),
        "audio_peak": vr.get("audio", 0.0),
        "image_encode_peak": vr.get("encode_pixels", 0.0),
        "backbone_peak": vr.get("backbone", 0.0),
        "refiner_decode_peak": vr.get("refiner_decode", 0.0),
        "nanovsr_peak": 0.0,
        "run_peak": max(
            vr.get("audio", 0.0),
            vr.get("encode_pixels", 0.0),
            vr.get("backbone", 0.0),
            vr.get("refiner_decode", 0.0),
        ),
        "overall_peak_with_t5": max(
            vr.get("text_encoder", 0.0),
            vr.get("audio", 0.0),
            vr.get("encode_pixels", 0.0),
            vr.get("backbone", 0.0),
            vr.get("refiner_decode", 0.0),
        ),
        "gpu_total": gpu_total_mib,
    }
    rec_1x = {
        "cudnn9_batch_v2": True,
        "gpu_name": gpu_info["name"],
        "gpu_sm": gpu_info["sm"],
        "case_id": job["case_id"],
        "engine": "vidu-s3",
        "size_label": job["size_label_1x"],
        "status": "passed",
        "base_size": [w, h],
        "output_size": [w, h],
        "frames": frames,
        "fps": fps,
        "upscale": 1,
        "seed": int(job.get("seed", 42)),
        "generation_seconds": st["gen_1x_s"],
        "generation_fps": ev["fps_1x"],
        "stage_timings_s": {
            "text_encode": st["text_encode_s"],
            "audio_encode": st["audio_encode_s"],
            "image_encode": st["encode_pixels_s"],
            "backbone_prefetch": st.get("backbone_prefetch_s", 0.0),
            "backbone": st["backbone_s"],
            "refiner_prefetch": st.get("refiner_prefetch_s", 0.0),
            "refiner_dit": st["refiner_infer_s"],
            "lightvae_decode": st["lightvae_decode_s"],
            "feedback_vae": st["feedback_encode_s"],
            "refiner_decode_feedback": st["refiner_stage_s"],
            "nanovsr": 0.0,
            "mux": st["mux_1x_s"],
        },
        "vram_mib": vram_1x,
    }
    Path(job["out_1x"]).with_suffix(".json").write_text(
        json.dumps(rec_1x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if job["do_2x"] and job.get("out_2x"):
        vram_2x = dict(vram_1x)
        vram_2x["nanovsr_peak"] = vr.get("nanovsr_2x", 0.0)
        vram_2x["run_peak"] = max(vram_1x["run_peak"], vr.get("nanovsr_2x", 0.0))
        vram_2x["overall_peak_with_t5"] = max(vram_1x["overall_peak_with_t5"], vr.get("nanovsr_2x", 0.0))
        rec_2x = {
            "cudnn9_batch_v2": True,
            "gpu_name": gpu_info["name"],
            "gpu_sm": gpu_info["sm"],
            "case_id": job["case_id"],
            "engine": "vidu-s3",
            "size_label": job["size_label_2x"],
            "status": "passed",
            "base_size": [w, h],
            "output_size": [w * 2, h * 2],
            "frames": frames,
            "fps": fps,
            "upscale": 2,
            "seed": int(job.get("seed", 42)),
            "generation_seconds": st["gen_2x_s"],
            "generation_fps": ev["fps_2x"],
            "stage_timings_s": {
                "text_encode": st["text_encode_s"],
                "audio_encode": st["audio_encode_s"],
                "image_encode": st["encode_pixels_s"],
                "backbone_prefetch": st.get("backbone_prefetch_s", 0.0),
                "backbone": st["backbone_s"],
                "refiner_prefetch": st.get("refiner_prefetch_s", 0.0),
                "refiner_dit": st["refiner_infer_s"],
                "lightvae_decode": st["lightvae_decode_s"],
                "feedback_vae": st["feedback_encode_s"],
                "refiner_decode_feedback": st["refiner_stage_s"],
                "nanovsr": st["nanovsr_2x_s"],
                "mux": st["mux_2x_s"],
            },
            "vram_mib": vram_2x,
        }
        Path(job["out_2x"]).with_suffix(".json").write_text(
            json.dumps(rec_2x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def already_done(job: dict) -> bool:
    p1 = Path(job["out_1x"])
    j1 = p1.with_suffix(".json")
    if not (p1.exists() and j1.exists()):
        return False
    try:
        d1 = json.loads(j1.read_text(encoding="utf-8"))
        if not d1.get("cudnn9_batch_v2") or d1.get("status") != "passed":
            return False
    except Exception:
        return False
    if job["do_2x"] and job.get("out_2x"):
        p2 = Path(job["out_2x"])
        j2 = p2.with_suffix(".json")
        if not (p2.exists() and j2.exists()):
            return False
        try:
            d2 = json.loads(j2.read_text(encoding="utf-8"))
            if not d2.get("cudnn9_batch_v2") or d2.get("status") != "passed":
                return False
        except Exception:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--vidu-bin", type=Path, default=None, help="Path to compiled vidu_generate")
    ap.add_argument("--gpu-profile", choices=("auto", "sm120", "sm89"), default="auto")
    ap.add_argument("--resume", action="store_true", help="Skip jobs already completed")
    ap.add_argument("--sizes", type=str, default="", help="Comma-separated short_side filter, e.g. 384,480")
    ap.add_argument("--cases", type=str, default="", help="Comma-separated case_id filter")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    bench_dir = args.benchmark_dir.expanduser().resolve()
    s3_jobs_path = bench_dir / "s3_jobs.json"
    gpu_info = detect_gpu_info()
    vidu_bin = find_repo_binary("vidu_generate", args.vidu_bin, gpu_info)
    gpu_flags = s3_gpu_profile_flags(vidu_bin, gpu_info, override=args.gpu_profile)

    cfg = json.loads(s3_jobs_path.read_text(encoding="utf-8"))
    all_jobs = cfg["jobs"]

    size_filter = {int(x) for x in args.sizes.split(",") if x.strip()} if args.sizes else set()
    case_filter = {x.strip() for x in args.cases.split(",") if x.strip()} if args.cases else set()

    jobs = [
        j for j in all_jobs
        if (not size_filter or int(j["short_side"]) in size_filter)
        and (not case_filter or j["case_id"] in case_filter)
    ]
    jobs.sort(key=lambda j: (int(j["short_side"]), int(j["width"]), int(j["height"]), j["case_id"]))

    if args.resume:
        todo = [j for j in jobs if not already_done(j)]
        print(f"[plan] resume: {len(todo)}/{len(jobs)} base jobs remaining on {gpu_info['name']} ({gpu_info['sm']})", flush=True)
    else:
        todo = jobs
        print(
            f"[plan] running {len(todo)} base jobs ({sum(2 if j['do_2x'] else 1 for j in todo)} clips) "
            f"on {gpu_info['name']} ({gpu_info['sm']}, {gpu_info['vram_gib']:.1f} GiB)",
            flush=True,
        )

    if not todo:
        print("[plan] nothing to do!", flush=True)
        return

    # On <28 GiB GPUs (e.g. RTX 4090 22-24 GiB), BF16 backbone cache (~15.2 GiB) fits <=384
    # cleanly, while >=480 activations need packed INT4 backbone (~4.5 GiB) to avoid OOM.
    batches: list[tuple[str, list[dict], list[str]]] = []
    if float(gpu_info.get("vram_gib", 0.0)) < 28.0 and "--cache-backbone-bf16" in gpu_flags:
        small_jobs = [j for j in todo if int(j["short_side"]) <= 384]
        large_jobs = [j for j in todo if int(j["short_side"]) > 384]
        if small_jobs:
            batches.append(("<=384 (bf16-bb)", small_jobs, list(gpu_flags)))
        if large_jobs:
            compact_flags = [f for f in gpu_flags if f != "--cache-backbone-bf16"]
            batches.append((">=480 (int4-bb)", large_jobs, compact_flags))
    else:
        batches.append(("all", todo, list(gpu_flags)))

    t_start = time.time()
    passed = 0
    failed = 0
    warm_dir = Path(cfg["scratch_dir"]) / "warmup"

    for batch_label, batch_jobs, batch_flags in batches:
        print(f"\n[batch] starting '{batch_label}' ({len(batch_jobs)} base jobs) flags={batch_flags}", flush=True)
        proc = start_daemon(vidu_bin, cfg, batch_flags)
        preencode_and_load(proc, all_jobs)

        if not args.no_warmup:
            wjob = next((j for j in batch_jobs if j["do_2x"]), batch_jobs[0])
            warm_dir.mkdir(parents=True, exist_ok=True)
            w1 = warm_dir / "w1.mp4"
            w2 = warm_dir / "w2.mp4"
            for p in (w1, w2):
                p.unlink(missing_ok=True)
            print(f"[warmup-bb] {wjob['case_id']} {wjob['width']}x{wjob['height']}...", flush=True)
            send_cmd(proc, {
                "cmd": "run_backbone",
                "job_id": "__warmup__",
                "prompt_key": wjob["case_id"],
                "image": wjob["image"],
                "audio": wjob["audio"],
                "width": int(wjob["width"]),
                "height": int(wjob["height"]),
                "duration": float(wjob.get("duration", 5.0)),
                "seed": int(wjob.get("seed", 42)),
                "output_1x": str(w1),
                "output_2x": str(w2) if wjob["do_2x"] else None,
            })
            wev = read_event(proc, expected={"backbone_done"})
            print(f"[warmup-bb] done: bb={wev.get('backbone_s', 0):.2f}s vram={wev.get('vram_backbone_mib', 0):.0f}MiB", flush=True)

        pending_ids: list[tuple[str, dict]] = []
        for idx, job in enumerate(batch_jobs, 1):
            jid = f"{job['case_id']}__{job['size_label_1x']}"
            out_1x = Path(job["out_1x"])
            out_2x = Path(job["out_2x"]) if (job["do_2x"] and job.get("out_2x")) else None
            out_1x.parent.mkdir(parents=True, exist_ok=True)
            out_1x.unlink(missing_ok=True)
            if out_2x:
                out_2x.unlink(missing_ok=True)

            send_cmd(proc, {
                "cmd": "run_backbone",
                "job_id": jid,
                "prompt_key": job["case_id"],
                "image": job["image"],
                "audio": job["audio"],
                "width": int(job["width"]),
                "height": int(job["height"]),
                "duration": float(job.get("duration", 5.0)),
                "seed": int(job.get("seed", 42)),
                "output_1x": str(out_1x),
                "output_2x": str(out_2x) if out_2x else None,
            })
            ev = read_event(proc, expected={"backbone_done"})
            if ev.get("event") == "backbone_done" and ev.get("status") == "passed":
                pending_ids.append((jid, job))
                print(
                    f"[BB {idx:3d}/{len(batch_jobs)}] {job['case_id']:<22s} {job['width']:3d}x{job['height']:<4d} "
                    f"bb={ev['backbone_s']:.2f}s | vram={ev['vram_backbone_mib']:.0f}MiB",
                    flush=True,
                )
            else:
                failed += 1
                print(f"[BB {idx:3d}/{len(batch_jobs)}] FAILED {jid}: {ev}", flush=True)

        if not args.no_warmup and pending_ids:
            print("[warmup-ref] running Refiner + NanoVSR warmup...", flush=True)
            send_cmd(proc, {"cmd": "run_refiner", "job_id": "__warmup__"})
            wev = read_event(proc, expected={"done"})
            if wev.get("event") == "done":
                st = wev["stages"]
                print(
                    f"[warmup-ref] done: 1x={wev['fps_1x']:.2f}fps ({st['gen_1x_s']:.2f}s) "
                    f"2x={wev['fps_2x']:.2f}fps ({st['gen_2x_s']:.2f}s) "
                    f"peak_vram={wev['vram_mib']['peak']:.0f}MiB",
                    flush=True,
                )
            for p in (warm_dir / "w1.mp4", warm_dir / "w2.mp4"):
                p.unlink(missing_ok=True)

        t_ref_start = time.time()
        for idx, (jid, job) in enumerate(pending_ids, 1):
            out_2x = Path(job["out_2x"]) if (job["do_2x"] and job.get("out_2x")) else None
            send_cmd(proc, {"cmd": "run_refiner", "job_id": jid})
            ev = read_event(proc, expected={"done"})
            if ev.get("event") == "done" and ev.get("status") == "passed":
                write_job_jsons(job, ev, gpu_info)
                passed += 1
                st = ev["stages"]
                vr = ev["vram_mib"]
                elapsed = time.time() - t_ref_start
                eta = (elapsed / idx) * (len(pending_ids) - idx)
                s2_str = f" | 2x={ev['fps_2x']:.2f}fps ({st['gen_2x_s']:.2f}s, sr={st['nanovsr_2x_s']:.2f}s)" if out_2x else ""
                print(
                    f"[RF {idx:3d}/{len(pending_ids)}] {job['case_id']:<22s} {job['width']:3d}x{job['height']:<4d} "
                    f"1x={ev['fps_1x']:.2f}fps ({st['gen_1x_s']:.2f}s: bb={st['backbone_s']:.2f}s ref={st['refiner_stage_s']:.2f}s)"
                    f"{s2_str} | peak={vr['peak']:.0f}MiB | ETA {eta/60:.1f}m",
                    flush=True,
                )
            else:
                failed += 1
                print(f"[RF {idx:3d}/{len(pending_ids)}] FAILED {jid}: {ev}", flush=True)

        try:
            send_cmd(proc, {"cmd": "quit"})
            read_event(proc, expected={"bye"})
        except Exception:
            pass
        proc.wait(timeout=15)

    print(f"[done] passed={passed} failed={failed} total_wall={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
