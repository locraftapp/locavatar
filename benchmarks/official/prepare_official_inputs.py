#!/usr/bin/env python3
"""Download and prepare all 18 official test cases (unified inputs) for S3 / Realita H3 / Orig H3 benchmarks.

Uses `cases_config.json` (committed in this directory) so every machine (RTX 4090 / RTX 5090)
reproduces the exact same 18 reference portraits, unified 5s 32 kHz stereo driving WAVs,
hardened prompts, motion segments, seeds, and verified official 5s reference clips.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _bench_common import (
    BENCH_SCRIPTS_DIR,
    REPO_ROOT,
    default_benchmark_dir,
)

CASES_CONFIG = BENCH_SCRIPTS_DIR / "cases_config.json"


def curl_download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    is_cn = any(d in url for d in ("sensenova.ai", "aliyun.vidu.zone", "vidu.cn"))
    env_direct = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env_proxy = dict(os.environ)
    order = [env_direct, env_proxy] if is_cn else [env_proxy, env_direct]
    last_err = None
    for env in order:
        for _attempt in range(3):
            try:
                subprocess.run(
                    ["curl", "-fSL", "--connect-timeout", "20", "--max-time", "300", "-o", str(tmp), url],
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if tmp.exists() and tmp.stat().st_size > 100:
                    tmp.replace(dst)
                    return
            except Exception as err:
                last_err = err
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def probe_image_size(path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
        ],
        text=True,
    ).strip()
    w, h = out.split("x")
    return int(w), int(h)


def make_5s_clip(src_mp4: Path, dst_mp4: Path) -> None:
    if dst_mp4.exists() and dst_mp4.stat().st_size > 1000:
        return
    tmp = dst_mp4.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(src_mp4), "-t", "5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp),
        ],
        check=True,
    )
    tmp.replace(dst_mp4)


def fetch_official_5s_stream(url: str, dst_mp4: Path) -> bool:
    if dst_mp4.exists() and dst_mp4.stat().st_size > 1000:
        return True
    env_direct = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    tmp = dst_mp4.with_suffix(".tmp.mp4")
    for env in (env_direct, dict(os.environ)):
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-t", "5", "-i", url,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp),
                ],
                env=env,
                check=True,
                timeout=120,
            )
            if tmp.exists() and tmp.stat().st_size > 1000:
                tmp.replace(dst_mp4)
                return True
        except Exception as err:
            print(f"[WARN] stream 5s failed for {url}: {err}", flush=True)
            tmp.unlink(missing_ok=True)
    return False


def prepare_case(c: dict, inputs_dir: Path) -> dict:
    cid = c["id"]
    cdir = inputs_dir / cid
    cdir.mkdir(parents=True, exist_ok=True)

    ref_png = cdir / "ref.png"
    driving_wav = cdir / "driving_5s.wav"
    official_full = cdir / "official_full.mp4"
    official_5s = cdir / "official_5s.mp4"
    ref_audio_path: Path | None = None
    prompt_file_path: Path | None = None
    has_official = False

    if c.get("local_repo_demo"):
        # Vidu S3 GitHub repo demo (assets/demo/avatar_example_*)
        src_img = REPO_ROOT / "assets" / "demo" / "avatar_example_image.png"
        src_aud = REPO_ROOT / "assets" / "demo" / "avatar_example_audio.wav"
        src_prompt = REPO_ROOT / "assets" / "demo" / "avatar_example_prompt.json"
        if not ref_png.exists():
            shutil.copy2(src_img, ref_png)
        if not driving_wav.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(src_aud), "-t", "5",
                    "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(driving_wav),
                ],
                check=True,
            )
        prompt_file_path = cdir / "prompt.json"
        if src_prompt.is_file():
            shutil.copy2(src_prompt, prompt_file_path)
    elif c.get("image_url"):
        # SenseNova-Realita H3 official case (RefA2V / RefA2VA)
        img_ext = Path(c["image_url"]).suffix or ".png"
        raw_img = cdir / f"reference{img_ext}"
        raw_aud = cdir / "audio.wav"
        curl_download(c["image_url"], raw_img)
        curl_download(c["audio_url"], raw_aud)
        if c["mode"] == "RefA2VA":
            ref_audio_path = raw_aud

        off_url = c.get("official_url")
        if off_url:
            if official_5s.exists() and official_5s.stat().st_size > 1000:
                has_official = True
            elif official_full.exists() and official_full.stat().st_size > 1000:
                make_5s_clip(official_full, official_5s)
                has_official = True
            elif "sensenova.ai" in off_url:
                has_official = fetch_official_5s_stream(off_url, official_5s)
            else:
                curl_download(off_url, official_full)
                make_5s_clip(official_full, official_5s)
                has_official = True

        if not ref_png.exists():
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw_img), str(ref_png)], check=True)

        if not driving_wav.exists():
            if c["mode"] == "RefA2V":
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(raw_aud), "-t", "5",
                        "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(driving_wav),
                    ],
                    check=True,
                )
            elif has_official:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(official_5s), "-t", "5",
                        "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(driving_wav),
                    ],
                    check=True,
                )
            else:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-i", str(raw_aud), "-t", "5",
                        "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(driving_wav),
                    ],
                    check=True,
                )
    else:
        # Vidu S3 showcase MP4 -> extract first frame as ref.png + first 5s audio as driving_5s.wav
        off_url = c["official_url"]
        curl_download(off_url, official_full)
        make_5s_clip(official_full, official_5s)
        has_official = True
        if not ref_png.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(official_full), "-vframes", "1", str(ref_png)],
                check=True,
            )
        if not driving_wav.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(official_full), "-t", "5",
                    "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(driving_wav),
                ],
                check=True,
            )

    w, h = probe_image_size(ref_png)
    print(f"[OK] {cid:24s} {w:4d}x{h:<4d} mode={c['mode']:7s} official_5s={has_official}", flush=True)
    return {
        "id": cid,
        "group": c["group"],
        "title": c["title"],
        "mode": c["mode"],
        "h3_seed": int(c.get("h3_seed", 42)),
        "source_width": w,
        "source_height": h,
        "image": str(ref_png.resolve()),
        "driving_audio": str(driving_wav.resolve()),
        "reference_audio": str(ref_audio_path.resolve()) if ref_audio_path else None,
        "official_5s": str(official_5s.resolve()) if has_official else None,
        "s3_prompt": c["s3_prompt"],
        "s3_prompt_file": str(prompt_file_path.resolve()) if prompt_file_path else None,
        "h3_prompt": c["h3_prompt"],
        "h3_motion_prompt": c.get("h3_motion_prompt", ""),
        "h3_motion_segments": c.get("h3_motion_segments", []),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir(),
                    help="Root directory for inputs/, outputs/, and HTML reports")
    ap.add_argument("--cases", type=str, default="", help="Optional comma-separated case_id filter")
    ap.add_argument("--workers", type=int, default=6, help="Parallel download workers")
    ap.add_argument("--skip-s3-jobs", action="store_true", help="Do not run build_s3_jobs.py after preparing inputs")
    args = ap.parse_args()

    bench_dir = args.benchmark_dir.expanduser().resolve()
    inputs_dir = bench_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    configs = json.loads(CASES_CONFIG.read_text(encoding="utf-8"))
    case_filter = {x.strip() for x in args.cases.split(",") if x.strip()} if args.cases else set()
    if case_filter:
        configs = [c for c in configs if c["id"] in case_filter]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [(c["id"], ex.submit(prepare_case, c, inputs_dir)) for c in configs]
        for _cid, fut in futs:
            results.append(fut.result())

    manifest = bench_dir / "cases_manifest.json"
    manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nPrepared {len(results)} official test cases -> {manifest}", flush=True)

    if not args.skip_s3_jobs:
        cmd = [sys.executable, str(BENCH_SCRIPTS_DIR / "build_s3_jobs.py"), "--benchmark-dir", str(bench_dir)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
