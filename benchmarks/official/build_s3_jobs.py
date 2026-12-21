#!/usr/bin/env python3
"""Prepare 32-px aligned images, size_table.json, and S3 batch jobs manifest for all 18 cases x 12 size variants."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bench_common import (
    BASE_SPECS,
    REPO_ROOT,
    WEB_SERVER_DIR,
    default_benchmark_dir,
    default_s3_models,
    detect_gpu_info,
)

if str(WEB_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_SERVER_DIR))
import vidu_live_portrait as portraits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--s3-models", type=Path, default=default_s3_models())
    ap.add_argument("--weight-cache", type=Path, default=REPO_ROOT / "runs" / "weight-cache")
    ap.add_argument("--cpu-threads", type=int, default=12)
    args = ap.parse_args()

    bench_dir = args.benchmark_dir.expanduser().resolve()
    s3_models = args.s3_models.expanduser().resolve()
    manifest_path = bench_dir / "cases_manifest.json"
    fitted_dir = bench_dir / "fitted_inputs"
    s3_out_dir = bench_dir / "outputs" / "s3"

    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    fitted_dir.mkdir(parents=True, exist_ok=True)
    s3_out_dir.mkdir(parents=True, exist_ok=True)
    args.weight_cache.expanduser().resolve().mkdir(parents=True, exist_ok=True)

    gpu = detect_gpu_info()
    jobs = []
    size_table = {}
    for c in cases:
        cid = c["id"]
        img_bytes = Path(c["image"]).read_bytes()
        size_table[cid] = {}
        for short_side, do_2x in BASE_SPECS:
            fit_png = fitted_dir / cid / f"ref_{short_side}.png"
            fit_png.parent.mkdir(parents=True, exist_ok=True)
            png_bytes, w, h = portraits.fit_portrait(img_bytes, short_side, fit="pad")
            if not fit_png.exists():
                fit_png.write_bytes(png_bytes)

            size_label_1x = str(short_side)
            size_label_2x = f"{short_side}+2x" if do_2x else ""
            out_1x = s3_out_dir / cid / f"{size_label_1x}.mp4"
            out_2x = (s3_out_dir / cid / f"{size_label_2x}.mp4") if do_2x else None

            size_table[cid][size_label_1x] = [w, h]
            if do_2x:
                size_table[cid][size_label_2x] = [w * 2, h * 2]

            jobs.append({
                "case_id": cid,
                "short_side": short_side,
                "size_label_1x": size_label_1x,
                "size_label_2x": size_label_2x,
                "image": str(fit_png),
                "audio": c["driving_audio"],
                "prompt": c["s3_prompt"],
                "prompt_file": c.get("s3_prompt_file"),
                "width": w,
                "height": h,
                "duration": 5.0,
                "seed": 42,
                "do_1x": True,
                "do_2x": do_2x,
                "out_1x": str(out_1x),
                "out_2x": str(out_2x) if out_2x else "",
            })

    s3_manifest = {
        "model_root": str(s3_models),
        "nanovsr": str(s3_models / "upscale_models" / "nanovsr_644k_x4.safetensors"),
        "weight_cache": str(args.weight_cache.expanduser().resolve()),
        "scratch_dir": str(bench_dir / "scratch_s3"),
        "cpu_threads": int(args.cpu_threads),
        "backbone_math": 4 if gpu["is_blackwell"] else 3,  # 4=MXFP8 (SM120), 3=BF16 (SM89)
        "refiner_cache": 2 if gpu["is_blackwell"] else 1,  # 2=MXFP8 (SM120), 1=BF16 (SM89)
        "sage_attention": 2,  # all
        "seed": 42,
        "duration": 5.0,
        "jobs": jobs,
    }
    out_path = bench_dir / "s3_jobs.json"
    out_path.write_text(json.dumps(s3_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (bench_dir / "size_table.json").write_text(json.dumps(size_table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(jobs)} base jobs ({sum(2 if j['do_2x'] else 1 for j in jobs)} total videos) "
        f"for {gpu['name']} ({gpu['sm']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
