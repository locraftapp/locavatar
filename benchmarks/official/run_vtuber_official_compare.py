#!/usr/bin/env python3
"""Run all 10 official DiffSynth-Studio/Vidu-S3-VTuber examples on LocAvatar's pure C++/CUDA engine
and generate an interactive synchronized HTML comparison report (Pose | Official | LocAvatar C++/CUDA).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "apps" / "web" / "server"))
from vtuber_live import OFFICIAL_PRESETS  # noqa: E402


def default_ld_path() -> str:
    parts = [str(p) for p in sorted((REPO_ROOT / ".venv" / "lib").glob("python*/site-packages/nvidia/*/lib")) if p.is_dir()]
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if cur:
        parts.append(cur)
    return ":".join(parts)


def wait_for_gpu(min_free_mib: int = 18000, max_util: int = 15, poll_s: int = 15) -> None:
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            util, free_m, used_m, tot_m = [int(x.strip()) for x in out.split(",")]
            if free_m >= min_free_mib and util <= max_util:
                print(f"[gpu] Free! util={util}% free={free_m} MiB / {tot_m} MiB", flush=True)
                return
            print(f"[gpu] Busy (util={util}%, used={used_m}/{tot_m} MiB, free={free_m} MiB < {min_free_mib} MiB). Waiting {poll_s}s...", flush=True)
        except Exception as e:
            print(f"[gpu] nvidia-smi check error: {e}; retrying in {poll_s}s...", flush=True)
        time.sleep(poll_s)


def build_html(out_dir: Path, assets_dir: Path, results: list[dict], mode_tag: str) -> Path:
    rows_html = []
    summary_rows = []
    for r in results:
        cid = r["id"]
        m1 = r.get("metrics_1x") or {}
        m2 = r.get("metrics_2x") or {}
        fps1 = f"{m1['steady_fps']:.2f} fps" if m1.get("steady_fps") else "—"
        ttff1 = f"{m1['ttff_s']:.2f} s" if m1.get("ttff_s") else "—"
        vram1 = f"{m1['peak_vram_gib']:.2f} GiB" if m1.get("peak_vram_gib") else "—"
        sz1 = f"{m1['output_size'][0]}×{m1['output_size'][1]}" if m1.get("output_size") else "—"

        fps2 = f"{m2['steady_fps']:.2f} fps" if m2.get("steady_fps") else "—"
        ttff2 = f"{m2['ttff_s']:.2f} s" if m2.get("ttff_s") else "—"
        vram2 = f"{m2['peak_vram_gib']:.2f} GiB" if m2.get("peak_vram_gib") else "—"
        sz2 = f"{m2['output_size'][0]}×{m2['output_size'][1]}" if m2.get("output_size") else "—"

        summary_rows.append(
            f"<tr><td><b>{html.escape(r['title_zh'])}</b><br><small>{html.escape(cid)}</small></td>"
            f"<td>{sz1}</td><td><b>{fps1}</b></td><td>{ttff1}</td><td>{vram1}</td>"
            f"<td>{sz2}</td><td><b>{fps2}</b></td><td>{ttff2}</td><td>{vram2}</td></tr>"
        )

        has_1x = (out_dir / "outputs" / f"{cid}_1x.mp4").is_file()
        has_2x = (out_dir / "outputs" / f"{cid}_2x.mp4").is_file()

        cols = [
            f"""<div class="vid-col">
              <div class="col-hdr">驱动姿态视频 (Pose Video)</div>
              <video src="assets/{html.escape(r['pose_rel'])}" controls loop muted playsinline preload="metadata"></video>
            </div>""",
            (
                f"""<div class="vid-col">
                  <div class="col-hdr accent">LocAvatar C++/CUDA 1× ({sz1} · {fps1} · TTFF {ttff1})</div>
                  <video src="outputs/{html.escape(cid)}_1x.mp4" controls loop playsinline preload="metadata"></video>
                </div>"""
                if has_1x
                else """<div class="vid-col">
                  <div class="col-hdr accent">LocAvatar C++/CUDA 1× (待运行)</div>
                  <div class="pending-box">GPU 空闲后运行<br><code>engines/nvidia/vidu-s3/scripts/run_vtuber_all_official.sh</code><br>自动生成并刷新本页</div>
                </div>"""
            ),
        ]
        if has_2x:
            cols.append(
                f"""<div class="vid-col">
                  <div class="col-hdr accent2">LocAvatar C++/CUDA 2× Refiner ({sz2} · {fps2} · TTFF {ttff2})</div>
                  <video src="outputs/{html.escape(cid)}_2x.mp4" controls loop muted playsinline preload="metadata"></video>
                </div>"""
            )
        cols.append(
            f"""<div class="vid-col">
              <div class="col-hdr">官方参考输出 (DiffSynth Official)</div>
              <video src="assets/{html.escape(r['official_rel'])}" controls loop muted playsinline preload="metadata"></video>
            </div>"""
        )

        rows_html.append(f"""
        <section class="case-card" id="{html.escape(cid)}">
          <div class="case-head">
            <img class="char-thumb" src="assets/{html.escape(r['image_rel'])}" alt="{html.escape(cid)}" />
            <div>
              <div class="group-tag">{html.escape(r['group_zh'])} · {html.escape(r['group_en'])}</div>
              <h3>{html.escape(r['title_zh'])} <span class="en">{html.escape(r['title_en'])}</span></h3>
              <div class="meta-line">
                1× Fast: <b>{fps1}</b> ({sz1}, TTFF {ttff1}, VRAM {vram1})
                {f' &nbsp;|&nbsp; 2× High-Res: <b>{fps2}</b> ({sz2}, TTFF {ttff2}, VRAM {vram2})' if m2 else ''}
              </div>
            </div>
            <button class="sync-btn" onclick="syncSection('{html.escape(cid)}')">▶ 同步播放本组</button>
          </div>
          <div class="vid-grid cols-{len(cols)}">
            {''.join(cols)}
          </div>
        </section>
        """)

    # Try symlink for standalone file:// opening; on FUSE filesystems without symlinks, HTTP route serves assets/
    assets_link = out_dir / "assets"
    if not assets_link.exists() and not assets_link.is_symlink():
        try:
            os.symlink(assets_dir.resolve(), assets_link)
        except OSError:
            pass

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LocAvatar Live VTuber (Vidu-S3-VTuber C++/CUDA) · 官方全部 10 组示例对照报告</title>
<style>
  :root {{ --bg:#0d1017; --card:#151a24; --line:#263042; --ink:#eef2f7; --muted:#9aa6bc; --accent:#38bdf8; --accent2:#a78bfa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--ink); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  header {{ max-width:1560px; margin:0 auto 20px; display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; }}
  h1 {{ margin:0; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .badge {{ background:#1e293b; border:1px solid var(--line); padding:6px 12px; border-radius:999px; font-size:12px; color:var(--accent); text-decoration:none; }}
  table {{ width:100%; max-width:1560px; margin:0 auto 24px; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ background:#1c2333; color:var(--muted); font-weight:600; }}
  .case-card {{ max-width:1560px; margin:0 auto 22px; background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px; }}
  .case-head {{ display:flex; align-items:center; gap:14px; margin-bottom:12px; flex-wrap:wrap; }}
  .char-thumb {{ width:64px; height:64px; border-radius:10px; object-fit:cover; border:1px solid var(--line); }}
  .group-tag {{ font-size:11px; color:var(--accent); font-weight:600; }}
  h3 {{ margin:2px 0; font-size:16px; }}
  .en {{ color:var(--muted); font-weight:400; font-size:13px; margin-left:6px; }}
  .meta-line {{ font-size:12px; color:var(--muted); }}
  .sync-btn {{ margin-left:auto; background:var(--accent); color:#04111d; border:none; border-radius:8px; padding:8px 14px; font-weight:700; cursor:pointer; }}
  .vid-grid {{ display:grid; gap:12px; }}
  .cols-3 {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }}
  .cols-4 {{ grid-template-columns:repeat(4, minmax(0, 1fr)); }}
  .vid-col {{ background:#0b0e14; border:1px solid var(--line); border-radius:10px; padding:8px; }}
  .col-hdr {{ font-size:12px; color:var(--muted); margin-bottom:6px; font-weight:600; }}
  .col-hdr.accent {{ color:var(--accent); }}
  .col-hdr.accent2 {{ color:var(--accent2); }}
  video {{ width:100%; max-height:460px; border-radius:6px; background:#000; display:block; }}
  .pending-box {{ min-height:220px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; gap:8px; padding:18px; color:var(--muted); font-size:12px; border:1px dashed var(--line); border-radius:6px; }}
  .pending-box code {{ color:var(--accent); font-size:11px; }}
  @media (max-width:960px) {{ .cols-3, .cols-4 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <div>
    <h1>LocAvatar · Live VTuber (Vidu-S3-VTuber 纯 C++/CUDA 原生引擎) 官方全部 10 组示例对照报告</h1>
    <div class="sub">硬件：NVIDIA GeForce RTX 4090 (24 GB) · 模型：DiffSynth-Studio/Vidu-S3-VTuber (INT4 g128 + SageAttention) · 模式：{html.escape(mode_tag)}</div>
  </div>
  <a class="badge" href="https://github.com/locraftapp/locavatar" target="_blank">github.com/locraftapp/locavatar</a>
</header>

<table>
  <thead>
    <tr>
      <th>官方示例</th>
      <th>1× 分辨率</th><th>1× 稳态 FPS</th><th>1× TTFF</th><th>1× 峰值显存</th>
      <th>2× Refiner 分辨率</th><th>2× 稳态 FPS</th><th>2× TTFF</th><th>2× 峰值显存</th>
    </tr>
  </thead>
  <tbody>{''.join(summary_rows)}</tbody>
</table>

{''.join(rows_html)}

<script>
function syncSection(id) {{
  const vids = document.querySelectorAll('#' + id + ' video');
  vids.forEach(v => {{ v.currentTime = 0; v.play().catch(() => {{}}); }});
}}
</script>
</body>
</html>
"""
    html_path = out_dir / "index.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=REPO_ROOT / "build-sm89" / "bin" / "vidu_vtuber_generate")
    ap.add_argument("--model-root", type=Path, default=Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/vtuber-int4"))
    ap.add_argument("--assets-dir", type=Path, default=Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/vidu-s3-vtuber/assets"))
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/vtuber_official_compare"))
    ap.add_argument("--ex1-duration", type=float, default=10.0, help="Duration (s) for example_1 (0 = full 66s)")
    ap.add_argument("--ex2-duration", type=float, default=15.0, help="Duration (s) for example_2 (0 = full 15s)")
    ap.add_argument("--run-2x", action="store_true", help="Also run 2x Refiner high-res pass")
    ap.add_argument("--run-2x-ids", type=str, default="", help="Comma-separated preset IDs to run 2x Refiner on")
    ap.add_argument("--audio-driven", action="store_true", help="Enable Wav2Vec2 + DAC audio-driven lip sync from pose video")
    ap.add_argument("--only", type=str, default="", help="Comma-separated preset IDs to run")
    ap.add_argument("--no-wait-gpu", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="CPU-only: write prompts, manifest.json, and preview HTML without running GPU")
    args = ap.parse_args()

    out_dir = args.out_dir
    (out_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (out_dir / "prompts").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = default_ld_path()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    run_2x_set = {x.strip() for x in args.run_2x_ids.split(",") if x.strip()}

    results = []
    for p in OFFICIAL_PRESETS:
        cid = p["id"]
        if only_set and cid not in only_set:
            continue
        dur = args.ex1_duration if p["group"] == "example_1" else args.ex2_duration
        prompt_file = out_dir / "prompts" / f"{cid}.txt"
        prompt_file.write_text(p["prompt"], encoding="utf-8")

        rec = dict(p)
        if args.prepare_only:
            j1 = out_dir / "outputs" / f"{cid}_1x.json"
            j2 = out_dir / "outputs" / f"{cid}_2x.json"
            rec["metrics_1x"] = json.loads(j1.read_text(encoding="utf-8")) if j1.is_file() else None
            rec["metrics_2x"] = json.loads(j2.read_text(encoding="utf-8")) if j2.is_file() else None
            results.append(rec)
            continue

        def run_one(suffix: str, use_refiner: bool) -> dict | None:
            out_mp4 = out_dir / "outputs" / f"{cid}_{suffix}.mp4"
            out_json = out_mp4.with_suffix(".json")
            if args.skip_existing and out_mp4.is_file() and out_json.is_file():
                print(f"[skip] {cid}_{suffix} already exists", flush=True)
                return json.loads(out_json.read_text(encoding="utf-8"))
            if not args.no_wait_gpu:
                wait_for_gpu(min_free_mib=18500 if use_refiner else 14500)
            cmd = [
                str(args.bin),
                "--model-root", str(args.model_root),
                "--image", str(args.assets_dir / p["image_rel"]),
                "--pose-video", str(args.assets_dir / p["pose_rel"]),
                "--prompt-file", str(prompt_file),
                "--seed", "42",
                "--sage-attention", "all",
                "--overwrite",
                "--output", str(out_mp4),
            ]
            if dur > 0:
                cmd.extend(["--duration", f"{dur:.1f}"])
            if use_refiner:
                cmd.append("--use-refiner")
            if args.audio_driven:
                cmd.append("--use-pose-audio")
            print(f"\n=== Running {cid} ({suffix}, dur={dur}s, refiner={use_refiner}) ===", flush=True)
            subprocess.run(cmd, env=env, check=True)
            return json.loads(out_json.read_text(encoding="utf-8"))

        rec["metrics_1x"] = run_one("1x", use_refiner=False)
        if args.run_2x or cid in run_2x_set:
            rec["metrics_2x"] = run_one("2x", use_refiner=True)
        elif (out_dir / "outputs" / f"{cid}_2x.json").is_file():
            rec["metrics_2x"] = json.loads((out_dir / "outputs" / f"{cid}_2x.json").read_text(encoding="utf-8"))
        results.append(rec)

        # Incrementally update HTML + summary JSON after each case!
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        build_html(out_dir, args.assets_dir, results, "1× Streaming + 2× Refiner" if (args.run_2x or run_2x_set) else "1× Fast Streaming")

    (out_dir / "manifest.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    mode_label = "素材与官方基准已就绪（待 GPU 评测）" if args.prepare_only else ("1× Streaming + 2× Refiner" if (args.run_2x or run_2x_set) else "1× Fast Streaming")
    html_p = build_html(out_dir, args.assets_dir, results, mode_label)
    print(f"\n[DONE] Saved comparison report -> {html_p}", flush=True)


if __name__ == "__main__":
    main()
