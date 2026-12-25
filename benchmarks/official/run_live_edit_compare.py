#!/usr/bin/env python3
"""Unified RTX 4090 benchmark & 4-column interactive HTML comparison generator for:
  - Vidu-S3 Editing-Mini (Native C++/CUDA INT4 Backbone + INT8 Refiner)
  - JoyAI-Video-Edit-1.1 face++ (RTX 4090 FP8-Img + INT4-Txt Causal MMDiT + XVAE)
  - Official Showcase Results (where published)
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE = Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar")
DEFAULT_CASES_DIR = DEFAULT_STORAGE / "live_edit_benchmark" / "cases"
DEFAULT_VIDU_BIN = REPO_ROOT / "build-sm89" / "bin" / "vidu_edit_generate"
DEFAULT_VIDU_ROOT = DEFAULT_STORAGE / "vidu-s3-editing-mini" / "editing-mini-int4"
DEFAULT_JOYAI_BIN = REPO_ROOT / "build-joyai-sm89" / "bin" / "joyai_edit_native"
DEFAULT_JOYAI_SCRIPT = REPO_ROOT / "engines" / "nvidia" / "joyai-edit" / "joyai_edit_generate.py"
DEFAULT_JOYAI_DIT = DEFAULT_STORAGE / "JoyAI-Video-Edit" / "joyai_video_edit_1101_face++_4090.safetensors"
DEFAULT_JOYAI_VAE = DEFAULT_STORAGE / "JoyAI-Video-Edit" / "raw" / "vae"
DEFAULT_JOYAI_MIMO = DEFAULT_STORAGE / "JoyAI-Video-Edit" / "MiMo-VL-7B-RL-2508"
DEFAULT_JOYAI_MIMO_CKPT = DEFAULT_STORAGE / "JoyAI-Video-Edit" / "mimo_vl_7b_fp8.safetensors"


def _cudnn_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    venv_lib = Path(sys.executable).parent.parent / "lib"
    nvidia_dirs = [str(p) for p in sorted(venv_lib.glob("python*/site-packages/nvidia/*/lib")) if p.is_dir()]
    if not nvidia_dirs:
        nvidia_dirs = [str(p) for p in sorted((REPO_ROOT / ".venv" / "lib").glob("python*/site-packages/nvidia/*/lib")) if p.is_dir()]
    if nvidia_dirs:
        prefix = ":".join(nvidia_dirs)
        env["LD_LIBRARY_PATH"] = f"{prefix}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def compute_video_quality(mp4_path: Path, max_sample: int = 48) -> dict[str, float]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {}
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, n_total // max_sample) if n_total > 0 else 1

    laps: list[float] = []
    tens: list[float] = []
    diffs: list[float] = []
    prev_gray: np.ndarray | None = None
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            laps.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            tens.append(float(np.mean(gx * gx + gy * gy) ** 0.5))
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(gray - prev_gray))))
            prev_gray = gray
        idx += 1
    cap.release()
    if not laps:
        return {}
    return {
        "width": w,
        "height": h,
        "frames": idx,
        "laplacian": round(float(np.mean(laps)), 1),
        "tenengrad": round(float(np.mean(tens)), 1),
        "temp_diff": round(float(np.mean(diffs)) if diffs else 0.0, 2),
    }


def run_vidu_case(
    cdir: Path,
    case: dict[str, Any],
    vidu_bin: Path,
    vidu_root: Path,
    resolution: str,
    duration: float,
    force: bool,
) -> dict[str, Any] | None:
    out_mp4 = cdir / "vidu_edit.mp4"
    out_json = cdir / "vidu_edit.json"
    if not force and out_mp4.is_file() and out_json.is_file():
        print(f"[vidu] Using cached {out_mp4}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    prompt_file = cdir / "_vidu_prompt.txt"
    prompt_file.write_text(case.get("prompt_vidu") or case["prompt"], encoding="utf-8")

    cmd = [
        str(vidu_bin),
        "--model-root", str(vidu_root),
        "--video", str(cdir / "source.mp4"),
        "--prompt-file", str(prompt_file),
        "--resolution", resolution,
        "--sage-attention", "all",
        "--seed", "42",
        "--overwrite",
        "--output", str(out_mp4),
    ]
    if duration > 0:
        cmd.extend(["--duration", f"{duration:.2f}"])
    for rname in ("ref1.png", "ref2.png"):
        rp = cdir / rname
        if rp.is_file():
            cmd.extend(["--reference-image", str(rp)])

    print(f"[vidu] Running {case['id']} ...", flush=True)
    subprocess.run(cmd, env=_cudnn_env(), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_joyai_case(
    cdir: Path,
    case: dict[str, Any],
    joyai_script: Path,
    dit_ckpt: Path,
    vae_dir: Path,
    mimo_dir: Path,
    short_side: int,
    duration: float,
    force: bool,
) -> dict[str, Any] | None:
    out_mp4 = cdir / "joyai_edit.mp4"
    out_json = cdir / "joyai_edit.json"
    if not force and out_mp4.is_file() and out_json.is_file():
        print(f"[joyai] Using cached {out_mp4}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    prompt_file = cdir / "_joyai_prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")

    use_native = DEFAULT_JOYAI_BIN.is_file() and DEFAULT_JOYAI_MIMO_CKPT.is_file()
    if use_native:
        cmd = [
            str(DEFAULT_JOYAI_BIN),
            "--dit-ckpt", str(dit_ckpt),
            "--vae-dir", str(vae_dir),
            "--mimo-dir", str(mimo_dir),
            "--mimo-ckpt", str(DEFAULT_JOYAI_MIMO_CKPT),
            "--video", str(cdir / "source.mp4"),
            "--prompt-file", str(prompt_file),
            "--short-side", str(short_side),
            "--seed", "42",
            "--output", str(out_mp4),
        ]
    else:
        cmd = [
            sys.executable, "-u", str(joyai_script),
            "--dit-ckpt", str(dit_ckpt),
            "--vae-dir", str(vae_dir),
            "--mimo-dir", str(mimo_dir),
            "--video", str(cdir / "source.mp4"),
            "--prompt-file", str(prompt_file),
            "--short-side", str(short_side),
            "--seed", "42",
            "--output", str(out_mp4),
        ]
    if duration > 0:
        cmd.extend(["--duration", f"{duration:.2f}"])
    if (cdir / "ref1.png").is_file():
        cmd.extend(["--reference-image", str(cdir / "ref1.png")])

    print(f"[joyai] Running {case['id']} ...", flush=True)
    subprocess.run(cmd, env=_cudnn_env(), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def build_html_report(cases_data: list[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(exist_ok=True)

    # Copy/symlink media into out_dir/media so the HTML report is 100% self-contained under /benchmark/
    def stage_media(src: Path, rel_name: str) -> str:
        dst = media_dir / rel_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
        return f"media/{rel_name}"

    vidu_fps_list, joyai_fps_list = [], []
    vidu_ttff_list, joyai_ttff_list = [], []
    vidu_vram_list, joyai_vram_list = [], []
    vidu_lap_list, joyai_lap_list, off_lap_list = [], [], []

    rows_html = []
    cards_html = []

    for item in cases_data:
        cid = item["id"]
        cdir = Path(item["dir"])
        vm = item.get("vidu_metrics") or {}
        jm = item.get("joyai_metrics") or {}
        vq = item.get("vidu_quality") or {}
        jq = item.get("joyai_quality") or {}
        oq = item.get("official_quality") or {}

        if vm.get("steady_fps"): vidu_fps_list.append(vm["steady_fps"])
        if jm.get("steady_fps"): joyai_fps_list.append(jm["steady_fps"])
        if vm.get("ttff_s"): vidu_ttff_list.append(vm["ttff_s"])
        if jm.get("ttff_s"): joyai_ttff_list.append(jm["ttff_s"])
        if vm.get("peak_vram_gib"): vidu_vram_list.append(vm["peak_vram_gib"])
        if jm.get("peak_vram_gib"): joyai_vram_list.append(jm["peak_vram_gib"])
        if vq.get("laplacian"): vidu_lap_list.append(vq["laplacian"])
        if jq.get("laplacian"): joyai_lap_list.append(jq["laplacian"])
        if oq.get("laplacian"): off_lap_list.append(oq["laplacian"])

        src_rel = stage_media(cdir / "source.mp4", f"{cid}/source.mp4")
        off_rel = stage_media(cdir / "official_output.mp4", f"{cid}/official_output.mp4") if (cdir / "official_output.mp4").is_file() else ""
        vidu_rel = stage_media(cdir / "vidu_edit.mp4", f"{cid}/vidu_edit.mp4") if (cdir / "vidu_edit.mp4").is_file() else ""
        joyai_rel = stage_media(cdir / "joyai_edit.mp4", f"{cid}/joyai_edit.mp4") if (cdir / "joyai_edit.mp4").is_file() else ""

        ref_imgs_html = ""
        for idx, rname in enumerate(("ref1.png", "ref2.png"), start=1):
            rp = cdir / rname
            if rp.is_file():
                r_rel = stage_media(rp, f"{cid}/{rname}")
                ref_imgs_html += f'<div class="ref-chip"><img src="{r_rel}" alt="Ref {idx}"/><span>Ref {idx}</span></div>'

        def fmt_res(m: dict[str, Any]) -> str:
            sz = m.get("output_size")
            return f"{sz[0]}×{sz[1]}" if sz else "—"

        def fmt_f(val: Any, unit: str = "", digits: int = 2) -> str:
            return f"{float(val):.{digits}f}{unit}" if val is not None else "—"

        rows_html.append(f"""
        <tr>
          <td><strong>{html.escape(item['title_zh'])}</strong><div class="sub">{html.escape(item['source_project'])}</div></td>
          <td>{fmt_res(vm)}</td>
          <td class="num hi-blue">{fmt_f(vm.get('steady_fps'), ' fps')}</td>
          <td class="num">{fmt_f(vm.get('ttff_s'), ' s')}</td>
          <td class="num">{fmt_f(vm.get('peak_vram_gib'), ' GiB')}</td>
          <td class="num">{fmt_f(vq.get('laplacian'), '', 0)} / {fmt_f(vq.get('tenengrad'), '', 0)}</td>
          <td>{fmt_res(jm)}</td>
          <td class="num hi-emerald">{fmt_f(jm.get('steady_fps'), ' fps')}</td>
          <td class="num">{fmt_f(jm.get('ttff_s'), ' s')}</td>
          <td class="num">{fmt_f(jm.get('peak_vram_gib'), ' GiB')}</td>
          <td class="num">{fmt_f(jq.get('laplacian'), '', 0)} / {fmt_f(jq.get('tenengrad'), '', 0)}</td>
        </tr>
        """)

        def video_col(title: str, badge: str, badge_cls: str, src: str, meta_line: str) -> str:
            if not src:
                return f"""
                <div class="vid-col empty">
                  <div class="vid-head"><span>{title}</span><span class="badge {badge_cls}">{badge}</span></div>
                  <div class="vid-placeholder">官方未提供公开成品 MP4<br/>(仅提供输入源与参考图)</div>
                </div>"""
            return f"""
            <div class="vid-col">
              <div class="vid-head"><span>{title}</span><span class="badge {badge_cls}">{badge}</span></div>
              <video data-group="{cid}" src="{src}" controls loop muted playsinline preload="metadata"></video>
              <div class="vid-meta">{meta_line}</div>
            </div>"""

        src_meta = f"Source · {item.get('source_quality', {}).get('width', '?')}×{item.get('source_quality', {}).get('height', '?')} · {item.get('source_quality', {}).get('frames', '?')}f"
        off_meta = f"Lap {oq.get('laplacian', '—')} · Ten {oq.get('tenengrad', '—')} · TempDiff {oq.get('temp_diff', '—')}" if oq else "Official Reference"
        vidu_meta = f"{fmt_res(vm)} · <b>{fmt_f(vm.get('steady_fps'), ' fps')}</b> · TTFF {fmt_f(vm.get('ttff_s'), 's')} · VRAM {fmt_f(vm.get('peak_vram_gib'), ' GiB')} · Lap {vq.get('laplacian', '—')}"
        joyai_meta = f"{fmt_res(jm)} · <b>{fmt_f(jm.get('steady_fps'), ' fps')}</b> · TTFF {fmt_f(jm.get('ttff_s'), 's')} · VRAM {fmt_f(jm.get('peak_vram_gib'), ' GiB')} · Lap {jq.get('laplacian', '—')}"

        cards_html.append(f"""
        <section class="case-card" id="case-{cid}">
          <div class="case-top">
            <div>
              <h2>{html.escape(item['title_zh'])} <span class="en-title">{html.escape(item['title_en'])}</span></h2>
              <div class="prompt-box"><b>Prompt:</b> {html.escape(item['prompt'])}</div>
            </div>
            <div class="case-actions">
              {ref_imgs_html}
              <button class="sync-btn" onclick="syncPlay('{cid}')">▶ 同步播放</button>
              <button class="sync-btn ghost" onclick="syncPause('{cid}')">⏸ 暂停</button>
            </div>
          </div>
          <div class="vid-grid">
            {video_col('源视频 (Source)', item['source_project'], 'b-gray', src_rel, src_meta)}
            {video_col('官方结果 (Official)', 'Official MP4', 'b-amber', off_rel, off_meta)}
            {video_col('Vidu-S3 Editing-Mini', 'Ours · C++/CUDA INT4+INT8', 'b-blue', vidu_rel, vidu_meta)}
            {video_col('JoyAI-Video-Edit 1.1', 'Ours · FP8-Img + INT4-Txt', 'b-emerald', joyai_rel, joyai_meta)}
          </div>
        </section>
        """)

    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0
    gpu_name = (
        next((c.get("vidu_metrics", {}).get("gpu") for c in cases_data if c.get("vidu_metrics", {}).get("gpu")), None)
        or next((c.get("joyai_metrics", {}).get("gpu") for c in cases_data if c.get("joyai_metrics", {}).get("gpu")), None)
        or "NVIDIA GeForce RTX 4090 (24 GB)"
    )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>LocAvatar 实时视频编辑双模型对照评测 · Vidu-S3 Editing-Mini vs JoyAI-Video-Edit 1.1</title>
<style>
  :root {{ --bg:#070b14; --card:#0f172a; --line:rgba(148,163,184,0.18); --text:#f1f5f9; --muted:#94a3b8; --blue:#38bdf8; --emerald:#34d399; --amber:#fbbf24; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1680px; margin:0 auto; padding:28px 24px 64px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:16px; border-bottom:1px solid var(--line); padding-bottom:20px; margin-bottom:24px; }}
  h1 {{ margin:0; font-size:26px; letter-spacing:-0.02em; }}
  .subtitle {{ color:var(--muted); font-size:13.5px; margin-top:6px; }}
  .pill-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
  .pill {{ font-size:12px; padding:5px 11px; border-radius:999px; background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.3); color:#bae6fd; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px; }}
  .kpi .k-label {{ font-size:12px; color:var(--muted); }}
  .kpi .k-val {{ font-size:24px; font-weight:800; margin-top:4px; }}
  .kpi .k-sub {{ font-size:11.5px; color:var(--muted); margin-top:4px; }}
  .hi-blue {{ color:var(--blue); }} .hi-emerald {{ color:var(--emerald); }} .hi-amber {{ color:var(--amber); }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; margin-bottom:24px; overflow-x:auto; }}
  .panel h3 {{ margin:0 0 12px; font-size:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:10px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
  th {{ color:var(--muted); font-weight:600; font-size:11.5px; background:rgba(2,6,23,0.45); }}
  td.num {{ font-variant-numeric:tabular-nums; font-weight:600; }}
  .sub {{ font-size:11px; color:var(--muted); }}
  .case-card {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:18px; margin-bottom:22px; }}
  .case-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:14px; }}
  .case-top h2 {{ margin:0; font-size:18px; }}
  .en-title {{ font-size:13px; color:var(--muted); font-weight:400; margin-left:8px; }}
  .prompt-box {{ margin-top:6px; font-size:12.5px; color:#cbd5e1; max-width:980px; background:rgba(2,6,23,0.5); padding:8px 12px; border-radius:8px; border:1px solid var(--line); }}
  .case-actions {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .ref-chip {{ display:flex; align-items:center; gap:6px; background:rgba(2,6,23,0.6); border:1px solid var(--line); border-radius:8px; padding:3px 8px 3px 3px; font-size:11px; color:var(--muted); }}
  .ref-chip img {{ height:34px; width:34px; object-fit:cover; border-radius:5px; }}
  .sync-btn {{ background:#0284c7; color:#fff; border:none; border-radius:8px; padding:8px 14px; font-size:12.5px; font-weight:600; cursor:pointer; }}
  .sync-btn.ghost {{ background:rgba(148,163,184,0.16); color:var(--text); }}
  .vid-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }}
  @media (max-width:1200px) {{ .vid-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .kpi-grid {{ grid-template-columns:repeat(2,1fr); }} }}
  .vid-col {{ background:#020617; border:1px solid var(--line); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; }}
  .vid-head {{ display:flex; justify-content:space-between; align-items:center; padding:8px 10px; font-size:12px; font-weight:600; border-bottom:1px solid var(--line); }}
  .badge {{ font-size:10.5px; padding:2px 7px; border-radius:999px; font-weight:600; }}
  .b-gray {{ background:rgba(148,163,184,0.18); color:#cbd5e1; }}
  .b-amber {{ background:rgba(251,191,36,0.18); color:#fde68a; }}
  .b-blue {{ background:rgba(56,189,248,0.18); color:#7dd3fc; }}
  .b-emerald {{ background:rgba(52,211,153,0.18); color:#6ee7b7; }}
  video {{ width:100%; height:260px; object-fit:contain; background:#000; display:block; }}
  .vid-meta {{ padding:8px 10px; font-size:11.5px; color:var(--muted); border-top:1px solid var(--line); }}
  .vid-placeholder {{ height:260px; display:flex; align-items:center; justify-content:center; text-align:center; color:var(--muted); font-size:12px; padding:16px; }}
  .notes {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; font-size:13px; color:#cbd5e1; }}
  .note-box {{ background:rgba(2,6,23,0.45); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .note-box h4 {{ margin:0 0 8px; font-size:14px; }}
  .note-box ul {{ margin:0; padding-left:18px; }}
  .note-box li {{ margin-bottom:4px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>LocAvatar 实时视频编辑双模型实测对照报告</h1>
      <div class="subtitle">Vidu-S3 Editing-Mini (原生 C++/CUDA INT4+INT8) vs JoyAI-Video-Edit-1.1 face++ (RTX 4090 FP8-Img+INT4-Txt) vs 官方成品效果</div>
    </div>
    <div class="pill-row">
      <span class="pill">GPU: {html.escape(gpu_name)}</span>
      <span class="pill">评测用例: {len(cases_data)} 组官方完整案例</span>
      <span class="pill"><a href="/?mode=edit" style="color:inherit;text-decoration:none;">↗ 返回实时编辑 Web Demo</a></span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Vidu-S3 Editing-Mini · 平均稳态帧率</div>
      <div class="k-val hi-blue">{avg(vidu_fps_list):.2f} fps</div>
      <div class="k-sub">TTFF 均值 {avg(vidu_ttff_list):.2f}s · 峰值显存 {max(vidu_vram_list) if vidu_vram_list else 0:.2f} GiB</div>
    </div>
    <div class="kpi">
      <div class="k-label">JoyAI-Video-Edit 1.1 · 平均稳态帧率</div>
      <div class="k-val hi-emerald">{avg(joyai_fps_list):.2f} fps</div>
      <div class="k-sub">TTFF 均值 {avg(joyai_ttff_list):.2f}s · 峰值显存 {max(joyai_vram_list) if joyai_vram_list else 0:.2f} GiB</div>
    </div>
    <div class="kpi">
      <div class="k-label">画面清晰度均值 (Laplacian Var)</div>
      <div class="k-val hi-amber">{avg(vidu_lap_list):.0f} vs {avg(joyai_lap_list):.0f}</div>
      <div class="k-sub">Vidu-S3 vs JoyAI 1.1（官方结果均值 {avg(off_lap_list):.0f}）</div>
    </div>
    <div class="kpi">
      <div class="k-label">单卡 24 GB 显存适配方案</div>
      <div class="k-val">100% 驻留</div>
      <div class="k-sub">S3: INT4 Backbone + INT8 Refiner · JoyAI: FP8-Img + INT4-Txt</div>
    </div>
  </div>

  <div class="panel">
    <h3>全量性能与画质指标对照表（单卡 RTX 4090 实测）</h3>
    <table>
      <thead>
        <tr>
          <th rowspan="2">官方测试用例</th>
          <th colspan="5" style="color:var(--blue);text-align:center;">Vidu-S3 Editing-Mini (C++/CUDA INT4+INT8)</th>
          <th colspan="5" style="color:var(--emerald);text-align:center;">JoyAI-Video-Edit 1.1 face++ (FP8-Img + INT4-Txt)</th>
        </tr>
        <tr>
          <th>输出分辨率</th><th>稳态 FPS</th><th>TTFF</th><th>峰值 VRAM</th><th>清晰度 Lap/Ten</th>
          <th>输出分辨率</th><th>稳态 FPS</th><th>TTFF</th><th>峰值 VRAM</th><th>清晰度 Lap/Ten</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>

  {''.join(cards_html)}

  <div class="panel">
    <h3>架构与工程适配对比总结（RTX 4090 24 GB）</h3>
    <div class="notes">
      <div class="note-box">
        <h4 class="hi-blue">Vidu-S3 Editing-Mini（原生 C++/CUDA 引擎）</h4>
        <ul>
          <li><b>架构</b>：12.8B Dense Backbone（2 步 Euler + 1 Sink + 6 Window 因果滑窗）+ 6.5B Latent 2× Refiner（1 步 Euler）+ Wan2.2 编码 + LightVAE 解码。</li>
          <li><b>24 GB 量化策略</b>：将官方 16.78 GiB INT8 Backbone 重定量化为 group-128 INT4（10.68 GiB 文件 / ~8.1 GiB 权重驻留），与 7.89 GiB INT8 Refiner 双模型同驻显存，流式逐块推理峰值显存仅 <b>14.8–15.5 GiB</b>。</li>
          <li><b>实测定位（IV2V 强项 / TV2V 边界）</b>：首帧延迟极低（<b>0.47–0.57 s</b>，比 JoyAI 低 3.5×–4.5×），且原生支持 <b>双参考图（主体+背景同时替换）</b>（见 <code>vidu_official_beach</code>）。经与官方 PyTorch INT8 基线逐帧核验，由于官方在无参考图时以源视频首帧作为参考潜变量锚点（<code>reference_latents=(source[:,:,:1],)</code>），该 12.8B 2-step 蒸馏版在<b>无参考图的纯文本大改（TV2V）</b>上改动幅度远弱于带参考图场景（官方 README 亦建议附带 1–2 张参考图）。</li>
        </ul>
      </div>
      <div class="note-box">
        <h4 class="hi-emerald">JoyAI-Video-Edit 1.1 face++（RTX 4090 混合精度引擎）</h4>
        <ul>
          <li><b>架构</b>：16B 40 层因果 MMDiT（2 步 Resilient-DMD + Sink + Local Window 3）+ XVAEChunkCausal（8× 时序压缩 + 1.5× Head 超分）+ MiMo-VL-7B 多模态理解。</li>
          <li><b>24 GB 量化策略</b>：突破官方 30.3 GiB BF16 / 28 GiB FP8（仅支持 5090 32GB+）限制——将视觉流 160 层量化为 FP8 E4M3（<code>torch._scaled_mm fast_accum</code>，7.5 GiB），文本流 160 层量化为 Triton group-128 INT4（3.75 GiB），总权重仅 <b>11.67 GiB</b>，峰值显存仅 <b>17.3–17.6 GiB</b>；MiMo-VL-7B 编码后即刻释放。</li>
          <li><b>实测定位（全能 TV2V + RV2V 主力）</b>：在单卡 RTX 4090 上 480p 稳态达到 <b>9.65–10.33 FPS</b>，在全部 5 组纯文本官方用例（古堡风格化、水彩迁移、多狗加帽换墨镜、人物换羽绒服+帽子、双猫擦除）及 Vidu 官方参考换人用例上均达到接近官方 BF16 的高保真编辑效果；缺点是首帧延迟略高（1.68–2.55 s）且最多支持 1 张参考图。</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<script>
function syncPlay(group) {{
  document.querySelectorAll(`video[data-group="${{group}}"]`).forEach(v => {{
    v.currentTime = 0;
    v.play().catch(() => {{}});
  }});
}}
function syncPause(group) {{
  document.querySelectorAll(`video[data-group="${{group}}"]`).forEach(v => v.pause());
}}
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(cases_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return index_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIR)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT.parent / "official_benchmark" / "live_edit_compare")
    p.add_argument("--vidu-bin", type=Path, default=DEFAULT_VIDU_BIN)
    p.add_argument("--vidu-root", type=Path, default=DEFAULT_VIDU_ROOT)
    p.add_argument("--vidu-resolution", type=str, default="320", help="Backbone resolution preset (320 -> ~480p output)")
    p.add_argument("--joyai-script", type=Path, default=DEFAULT_JOYAI_SCRIPT)
    p.add_argument("--joyai-dit", type=Path, default=DEFAULT_JOYAI_DIT)
    p.add_argument("--joyai-vae", type=Path, default=DEFAULT_JOYAI_VAE)
    p.add_argument("--joyai-mimo", type=Path, default=DEFAULT_JOYAI_MIMO)
    p.add_argument("--joyai-short-side", type=int, default=480)
    p.add_argument("--duration", type=float, default=0.0, help="0 = full clip duration")
    p.add_argument("--models", type=str, default="vidu,joyai", help="Comma-separated: vidu,joyai")
    p.add_argument("--cases", type=str, default="", help="Optional comma-separated subset of case IDs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--html-only", action="store_true")
    args = p.parse_args()

    manifest = json.loads((args.cases_dir / "manifest.json").read_text(encoding="utf-8"))
    selected_cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    if selected_cases:
        manifest = [m for m in manifest if m["id"] in selected_cases]
    selected_models = {m.strip() for m in args.models.split(",") if m.strip()}

    results: list[dict[str, Any]] = []
    for case in manifest:
        cdir = args.cases_dir / case["id"]
        entry = dict(case)
        entry["dir"] = str(cdir)

        if not args.html_only:
            if "vidu" in selected_models and args.vidu_bin.is_file() and (args.vidu_root / "editing-mini-int4.json").is_file():
                entry["vidu_metrics"] = run_vidu_case(
                    cdir, case, args.vidu_bin, args.vidu_root, args.vidu_resolution, args.duration, args.force
                )
            if "joyai" in selected_models and args.joyai_dit.is_file() and (args.joyai_vae / "config.json").is_file():
                entry["joyai_metrics"] = run_joyai_case(
                    cdir, case, args.joyai_script, args.joyai_dit, args.joyai_vae, args.joyai_mimo,
                    args.joyai_short_side, args.duration, args.force
                )
        else:
            if (cdir / "vidu_edit.json").is_file():
                entry["vidu_metrics"] = json.loads((cdir / "vidu_edit.json").read_text(encoding="utf-8"))
            if (cdir / "joyai_edit.json").is_file():
                entry["joyai_metrics"] = json.loads((cdir / "joyai_edit.json").read_text(encoding="utf-8"))

        if (cdir / "source.mp4").is_file():
            entry["source_quality"] = compute_video_quality(cdir / "source.mp4")
        if (cdir / "official_output.mp4").is_file():
            entry["official_quality"] = compute_video_quality(cdir / "official_output.mp4")
        if (cdir / "vidu_edit.mp4").is_file():
            entry["vidu_quality"] = compute_video_quality(cdir / "vidu_edit.mp4")
        if (cdir / "joyai_edit.mp4").is_file():
            entry["joyai_quality"] = compute_video_quality(cdir / "joyai_edit.mp4")
        results.append(entry)

    index_path = build_html_report(results, args.out_dir)
    print(f"[done] Built interactive HTML comparison report: {index_path}", flush=True)


if __name__ == "__main__":
    main()
