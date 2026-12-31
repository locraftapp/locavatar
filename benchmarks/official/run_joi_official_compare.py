#!/usr/bin/env python3
"""Run all 6 official joi.qq.com showcase examples on Joi C1-Avatar Turbo (RTX 4090 / 5090)
and build an interactive synchronized HTML comparison report:
  Inputs (Portrait + Driving Audio + Prompt) | Joi C1-Avatar Turbo (sr528 / h3only352) | Official joi.qq.com Reference.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "apps" / "web" / "server"))
from joi_live import DEFAULT_JOI_BASE, OFFICIAL_PRESETS  # noqa: E402


def build_html(out_dir: Path, demos_dir: Path, results: list[dict[str, Any]], profiles: list[str]) -> Path:
    summary_rows: list[str] = []
    cards_html: list[str] = []

    for r in results:
        cid = r["id"]
        m528 = r.get("metrics_sr528") or {}
        m352 = r.get("metrics_h3only352") or {}
        m720 = r.get("metrics_recavsr720") or {}
        mnano = r.get("metrics_full36_nanovsr") or {}

        def _fmt(m: dict[str, Any], k: str, unit: str = "") -> str:
            v = m.get(k)
            if v is None:
                return "—"
            if isinstance(v, list) and len(v) == 2:
                return f"{v[0]}×{v[1]}"
            if isinstance(v, float):
                return f"{v:.2f}{unit}"
            return f"{v}{unit}"

        def _nano_vram(m: dict[str, Any]) -> str:
            if not m:
                return "—"
            if m.get("co_resident"):
                return f"全驻 {_fmt(m, 'peak_vram_gib', ' GiB')}"
            return f"SR {_fmt(m, 'sr_peak_vram_gib', ' GiB')} / 峰 {_fmt(m, 'peak_vram_gib', ' GiB')}"

        summary_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(r['title_zh'])}</b><br><small>{html.escape(cid)} · 官方 {html.escape(r['official_res'])}</small></td>"
            f"<td>{_fmt(mnano, 'output_size')}</td>"
            f"<td><b>{_fmt(mnano, 'steady_fps', ' fps')}</b><br><small>VAE {_fmt(mnano, 'stage1_vae_s', 's')} · SR {_fmt(mnano, 'sr_fps', ' fps')}</small></td>"
            f"<td>{_nano_vram(mnano)}</td>"
            f"<td>{_fmt(m720, 'output_size')}</td>"
            f"<td><b>{_fmt(m720, 'steady_fps', ' fps')}</b><br><small>SR {_fmt(m720, 'sr_fps', ' fps')}</small></td>"
            f"<td>{_fmt(m720, 'sr_peak_vram_gib', ' GiB')}</td>"
            f"<td>{_fmt(m528, 'output_size')} / <b>{_fmt(m528, 'steady_fps', ' fps')}</b></td>"
            f"</tr>"
        )

        has_528 = (out_dir / "outputs" / f"{cid}_sr528.mp4").is_file()
        has_352 = (out_dir / "outputs" / f"{cid}_h3only352.mp4").is_file()
        has_720 = (out_dir / "outputs" / f"{cid}_recavsr720.mp4").is_file()
        has_nano = (out_dir / "outputs" / f"{cid}_full36_nanovsr.mp4").is_file()

        cols: list[str] = [
            f"""<div class="vid-col input-col">
              <div class="col-hdr">输入首帧与 8s 驱动语音 (Inputs)</div>
              <div class="input-preview">
                <img src="demos/{html.escape(r['image_rel'])}" alt="{html.escape(cid)} portrait" />
              </div>
              <audio controls preload="metadata" src="demos/{html.escape(r['audio_rel'])}"></audio>
              <div class="prompt-box">{html.escape(r['prompt'])}</div>
            </div>""",
        ]

        if has_nano or "full36_nanovsr" in profiles:
            cols.append(
                f"""<div class="vid-col">
                  <div class="col-hdr nanovsr">纯 C++ Full-36L + 重叠窗 NanoVSR 2× ({_fmt(mnano, 'output_size')} · SR {_fmt(mnano, 'sr_fps', ' fps')} · {_nano_vram(mnano)})</div>
                  <video src="outputs/{html.escape(cid)}_full36_nanovsr.mp4" controls loop playsinline preload="metadata"></video>
                </div>"""
                if has_nano
                else """<div class="vid-col">
                  <div class="col-hdr nanovsr">纯 C++ Full-36L + 重叠窗 NanoVSR 2× (待生成)</div>
                  <div class="pending-box">运行 <code>joi_native --vae full36 --mode nanovsr2x --cas 0.0</code></div>
                </div>"""
            )

        if has_720 or "recavsr720" in profiles:
            cols.append(
                f"""<div class="vid-col">
                  <div class="col-hdr refiner">纯 C++ ReCaVSR-5B 720p ({_fmt(m720, 'output_size')} · SR {_fmt(m720, 'sr_fps', ' fps')} · 显存 {_fmt(m720, 'sr_peak_vram_gib', ' GiB')})</div>
                  <video src="outputs/{html.escape(cid)}_recavsr720.mp4" controls loop playsinline preload="metadata"></video>
                </div>"""
                if has_720
                else """<div class="vid-col">
                  <div class="col-hdr refiner">纯 C++ ReCaVSR-5B 720p (待生成)</div>
                  <div class="pending-box">运行 <code>build-joi-sm89/bin/recavsr720_native</code></div>
                </div>"""
            )

        if not has_nano and has_528:
            cols.append(
                f"""<div class="vid-col">
                  <div class="col-hdr accent">Joi Turbo sr528 540p ({_fmt(m528, 'output_size')} · {_fmt(m528, 'steady_fps', ' fps')} · {_fmt(m528, 'peak_vram_gib', ' GiB')})</div>
                  <video src="outputs/{html.escape(cid)}_sr528.mp4" controls loop playsinline preload="metadata"></video>
                </div>"""
            )

        cols.append(
            f"""<div class="vid-col">
              <div class="col-hdr official">官方参考视频 (joi.qq.com · {html.escape(r['official_res'])})</div>
              <video src="demos/{html.escape(r['official_rel'])}" controls loop playsinline preload="metadata"></video>
            </div>"""
        )

        slider_sources: list[dict[str, str]] = []
        if has_nano:
            slider_sources.append({"id": "full36_nanovsr", "label": "Full-36L + 重叠窗 NanoVSR 2×", "src": f"outputs/{cid}_full36_nanovsr.mp4"})
        if has_720:
            slider_sources.append({"id": "recavsr720", "label": "ReCaVSR-5B 720p", "src": f"outputs/{cid}_recavsr720.mp4"})
        if has_528:
            slider_sources.append({"id": "sr528", "label": "Joi Turbo 540p (QuickSR)", "src": f"outputs/{cid}_sr528.mp4"})
        slider_sources.append({"id": "official", "label": f"官方参考 (joi.qq.com {r['official_res']})", "src": f"demos/{r['official_rel']}"})
        slider_json = html.escape(json.dumps(slider_sources, ensure_ascii=False))

        cards_html.append(
            f"""<section class="case-card" id="case-{html.escape(cid)}" data-sources="{slider_json}">
              <div class="case-head">
                <div>
                  <span class="badge">{html.escape(r['group_zh'])}</span>
                  <h2>{html.escape(r['title_zh'])} <small>{html.escape(r['title_en'])}</small></h2>
                </div>
                <div class="case-actions">
                  <button type="button" class="btn-slider" onclick="openSlider('case-{html.escape(cid)}', '{html.escape(r['title_zh'])}')">🎚 滑块对比</button>
                  <button type="button" onclick="syncCard('case-{html.escape(cid)}')">▶ 同步播放本组</button>
                  <button type="button" onclick="pauseCard('case-{html.escape(cid)}')">⏸ 暂停</button>
                  <a class="ext-link" href="{html.escape(r['source_url'])}" target="_blank" rel="noreferrer">官网原片 ↗</a>
                </div>
              </div>
              <div class="vid-grid cols-{len(cols)}">
                {''.join(cols)}
              </div>
            </section>"""
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Joi C1-Avatar Turbo 官方示例对照报告 · LocAvatar</title>
  <style>
    :root {{
      --bg: #0b1020; --card: #121a30; --border: #263354;
      --text: #e8eefc; --muted: #93a4c9; --accent: #6366f1; --accent2: #06b6d4;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
    header {{ padding: 22px 28px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #111936 0%, #0b1020 100%); }}
    header h1 {{ margin: 0 0 6px; font-size: 22px; }}
    header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
    header a {{ color: #93c5fd; text-decoration: none; }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 20px 24px 60px; }}
    .summary {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 22px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .case-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 20px; }}
    .case-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
    .case-head h2 {{ margin: 4px 0 0; font-size: 17px; }}
    .case-head small {{ color: var(--muted); font-weight: 400; font-size: 13px; }}
    .badge {{ display: inline-block; background: rgba(99,102,241,0.2); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.4); border-radius: 999px; font-size: 11px; padding: 2px 9px; }}
    .case-actions {{ display: flex; gap: 8px; align-items: center; }}
    .case-actions button, .ext-link {{ background: #1c2747; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; text-decoration: none; }}
    .case-actions button:hover, .ext-link:hover {{ border-color: var(--accent); }}
    .vid-grid {{ display: grid; gap: 12px; }}
    .vid-grid.cols-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    .vid-grid.cols-4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    @media (max-width: 980px) {{ .vid-grid.cols-3, .vid-grid.cols-4 {{ grid-template-columns: 1fr; }} }}
    .vid-col {{ background: #0d1426; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
    .col-hdr {{ padding: 8px 11px; font-size: 12px; font-weight: 600; background: #16203a; border-bottom: 1px solid var(--border); }}
    .col-hdr.accent {{ background: rgba(99,102,241,0.22); color: #c7d2fe; }}
    .col-hdr.accent2 {{ background: rgba(6,182,212,0.18); color: #a5f3fc; }}
    .col-hdr.nanovsr {{ background: rgba(236,72,153,0.22); color: #fbcfe8; }}
    .col-hdr.refiner {{ background: rgba(245,158,11,0.22); color: #fde68a; }}
    .col-hdr.official {{ background: rgba(16,185,129,0.16); color: #a7f3d0; }}
    .btn-slider {{ background: linear-gradient(135deg, #db2777, #6366f1) !important; border-color: #f472b6 !important; color: #fff !important; font-weight: 600; }}
    .slider-modal {{ position: fixed; inset: 0; background: rgba(5,8,18,0.88); backdrop-filter: blur(8px); z-index: 9999; display: none; align-items: center; justify-content: center; padding: 18px; }}
    .slider-modal.open {{ display: flex; }}
    .slider-dialog {{ background: #10182d; border: 1px solid #334168; border-radius: 16px; width: min(920px, 96vw); max-height: 94vh; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 24px 60px rgba(0,0,0,0.65); }}
    .slider-top {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
    .slider-top select, .slider-top button {{ background: #1c2747; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }}
    .slider-stage {{ position: relative; width: 100%; height: min(68vh, 660px); background: #000; overflow: hidden; user-select: none; cursor: ew-resize; }}
    .slider-stage video {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }}
    .slider-divider {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; box-shadow: 0 0 12px rgba(0,0,0,0.9); pointer-events: none; left: 50%; }}
    .slider-knob {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 34px; height: 34px; border-radius: 50%; background: rgba(15,23,42,0.92); border: 2px solid #fff; color: #fff; display: flex; align-items: center; justify-content: center; font-size: 13px; pointer-events: none; }}
    .slider-tag {{ position: absolute; top: 12px; padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; background: rgba(11,16,32,0.78); border: 1px solid rgba(255,255,255,0.22); pointer-events: none; }}
    .slider-tag.left {{ left: 12px; color: #fbcfe8; }}
    .slider-tag.right {{ right: 12px; color: #a7f3d0; }}
    .slider-ctrl {{ display: flex; align-items: center; gap: 10px; padding: 10px 16px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); }}
    .slider-ctrl input[type=range] {{ flex: 1; accent-color: #ec4899; }}
    .vid-col video {{ width: 100%; max-height: 460px; background: #000; display: block; object-fit: contain; }}
    .input-preview {{ flex: 1; display: flex; align-items: center; justify-content: center; background: #050812; padding: 8px; min-height: 240px; }}
    .input-preview img {{ max-width: 100%; max-height: 310px; border-radius: 8px; object-fit: contain; }}
    .input-col audio {{ width: 100%; padding: 6px 8px; }}
    .prompt-box {{ padding: 8px 11px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); background: #10182d; }}
    .pending-box {{ flex: 1; min-height: 260px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 18px; color: var(--muted); font-size: 13px; gap: 8px; }}
    code {{ background: #1c2747; color: #c7d2fe; padding: 2px 6px; border-radius: 5px; font-size: 12px; }}
  </style>
</head>
<body>
  <header style="display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;">
    <div>
    <h1>Joi C1-Avatar Turbo 官方示例对照报告（LocAvatar）</h1>
    <p>
      模型：<a href="https://huggingface.co/tencent/Joi-C1-Avatar" target="_blank" rel="noreferrer">tencent/Joi-C1-Avatar</a>（44L 剪枝 MiniMax-H3 · W4A8 ConvRot + <b>Full-36L VAE (tile=16) + 纯 C++20/CUDA 重叠窗 NanoVSR 2×</b> / ReCaVSR-5B 720p Refiner） ·
      代码：<a href="https://github.com/Tencent/Joi-C1-Avatar" target="_blank" rel="noreferrer">Tencent/Joi-C1-Avatar</a> ·
      官网：<a href="https://joi.qq.com/" target="_blank" rel="noreferrer">joi.qq.com</a>
    </p>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <a href="tiers/index.html" style="background:#4f46e5;border:1px solid #818cf8;color:#fff;padding:7px 12px;border-radius:9px;font-size:12px;font-weight:600;">⚡ 540p 实时 &amp; 720p 官方四档对照 →</a>
      <a href="/?mode=joi" style="background:#1c2747;border:1px solid #263354;color:#e8eefc;padding:7px 12px;border-radius:9px;font-size:12px;font-weight:600;">Web Demo</a>
    </div>
  </header>
  <main>
    <section class="summary">
      <table>
        <thead>
          <tr>
            <th>官方示例 (joi.qq.com)</th>
            <th>Full-36L + NanoVSR 2×</th><th>端到端 / VAE · SR FPS</th><th>显存 (SR/全驻)</th>
            <th>ReCaVSR-5B 720p</th><th>720p 综合 / SR FPS</th><th>ReCaVSR 显存</th>
            <th>sr528 540p / FPS</th>
          </tr>
        </thead>
        <tbody>
          {''.join(summary_rows)}
        </tbody>
      </table>
    </section>
    {''.join(cards_html)}
  </main>
  <div class="slider-modal" id="sliderModal">
    <div class="slider-dialog">
      <div class="slider-top">
        <strong id="sliderTitle">滑块对比</strong>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <label>左侧 <select id="selLeft" onchange="updateSliderSources()"></select></label>
          <label>右侧 <select id="selRight" onchange="updateSliderSources()"></select></label>
          <button type="button" onclick="toggleSliderPlay()">▶ / ⏸ 同步</button>
          <button type="button" onclick="restartSlider()">↺ 重播</button>
          <button type="button" onclick="closeSlider()">✕ 关闭</button>
        </div>
      </div>
      <div class="slider-stage" id="sliderStage">
        <video id="vidRight" loop playsinline></video>
        <video id="vidLeft" loop muted playsinline></video>
        <div class="slider-divider" id="sliderDivider"></div>
        <div class="slider-knob" id="sliderKnob">⇔</div>
        <div class="slider-tag left" id="tagLeft"></div>
        <div class="slider-tag right" id="tagRight"></div>
      </div>
      <div class="slider-ctrl">
        <span>左右拖动画面或滑动条对比画质</span>
        <input type="range" id="splitRange" min="0" max="100" value="50" oninput="setSplit(this.value)" />
        <span id="splitPct">50%</span>
      </div>
    </div>
  </div>
  <script>
    function syncCard(id) {{
      const root = document.getElementById(id);
      if (!root) return;
      const vids = Array.from(root.querySelectorAll('video'));
      vids.forEach((v, i) => {{ v.currentTime = 0; v.muted = i !== 0; v.play().catch(() => {{}}); }});
    }}
    function pauseCard(id) {{
      const root = document.getElementById(id);
      if (!root) return;
      root.querySelectorAll('video').forEach(v => v.pause());
    }}
    let _sliderSources = [], _dragging = false;
    function setSplit(pct) {{
      const p = Math.max(0, Math.min(100, Number(pct)));
      document.getElementById('vidLeft').style.clipPath = `inset(0 ${{100 - p}}% 0 0)`;
      document.getElementById('sliderDivider').style.left = p + '%';
      document.getElementById('sliderKnob').style.left = p + '%';
      document.getElementById('splitRange').value = p;
      document.getElementById('splitPct').textContent = Math.round(p) + '%';
    }}
    function openSlider(cardId, title) {{
      const card = document.getElementById(cardId);
      if (!card) return;
      _sliderSources = JSON.parse(card.dataset.sources || '[]');
      document.getElementById('sliderTitle').textContent = '🎚 ' + title;
      const selL = document.getElementById('selLeft'), selR = document.getElementById('selRight');
      selL.innerHTML = ''; selR.innerHTML = '';
      _sliderSources.forEach((s, idx) => {{
        selL.add(new Option(s.label, idx));
        selR.add(new Option(s.label, idx));
      }});
      selL.value = 0;
      selR.value = _sliderSources.length - 1;
      updateSliderSources();
      setSplit(50);
      document.getElementById('sliderModal').classList.add('open');
    }}
    function updateSliderSources() {{
      const sL = _sliderSources[Number(document.getElementById('selLeft').value)];
      const sR = _sliderSources[Number(document.getElementById('selRight').value)];
      const vL = document.getElementById('vidLeft'), vR = document.getElementById('vidRight');
      if (sL) {{ vL.src = sL.src; document.getElementById('tagLeft').textContent = '左：' + sL.label; }}
      if (sR) {{ vR.src = sR.src; document.getElementById('tagRight').textContent = '右：' + sR.label; }}
      vL.currentTime = 0; vR.currentTime = 0;
      vL.play().catch(() => {{}}); vR.play().catch(() => {{}});
    }}
    function toggleSliderPlay() {{
      const vL = document.getElementById('vidLeft'), vR = document.getElementById('vidRight');
      if (vR.paused) {{ vL.currentTime = vR.currentTime; vL.play().catch(() => {{}}); vR.play().catch(() => {{}}); }}
      else {{ vL.pause(); vR.pause(); }}
    }}
    function restartSlider() {{
      const vL = document.getElementById('vidLeft'), vR = document.getElementById('vidRight');
      vL.currentTime = 0; vR.currentTime = 0;
      vL.play().catch(() => {{}}); vR.play().catch(() => {{}});
    }}
    function closeSlider() {{
      document.getElementById('vidLeft').pause();
      document.getElementById('vidRight').pause();
      document.getElementById('sliderModal').classList.remove('open');
    }}
    (function() {{
      const st = document.getElementById('sliderStage');
      const move = e => {{
        const r = st.getBoundingClientRect();
        const cx = e.touches ? e.touches[0].clientX : e.clientX;
        setSplit(((cx - r.left) / r.width) * 100);
      }};
      st.addEventListener('mousedown', e => {{ _dragging = true; move(e); }});
      window.addEventListener('mousemove', e => {{ if (_dragging) move(e); }});
      window.addEventListener('mouseup', () => {{ _dragging = false; }});
      st.addEventListener('touchstart', e => {{ _dragging = true; move(e); }}, {{ passive: true }});
      window.addEventListener('touchmove', e => {{ if (_dragging) move(e); }}, {{ passive: true }});
      window.addEventListener('touchend', () => {{ _dragging = false; }});
      document.getElementById('sliderModal').addEventListener('click', e => {{
        if (e.target.id === 'sliderModal') closeSlider();
      }});
      const vL = document.getElementById('vidLeft'), vR = document.getElementById('vidRight');
      vR.addEventListener('timeupdate', () => {{
        if (!vR.paused && Math.abs(vL.currentTime - vR.currentTime) > 0.08) vL.currentTime = vR.currentTime;
      }});
    }})();
  </script>
</body>
</html>
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "index.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Joi C1-Avatar Turbo on all official joi.qq.com demos")
    parser.add_argument("--demos-dir", type=Path, default=DEFAULT_JOI_BASE / "official_demos")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_JOI_BASE / "official_compare")
    parser.add_argument("--profiles", default="sr528", help="Comma-separated profiles (e.g. sr528 or sr528,h3only352)")
    parser.add_argument("--cases", default="", help="Optional comma-separated preset ids")
    parser.add_argument("--render-only", action="store_true", help="Skip GPU inference and render HTML report only")
    parser.add_argument("--wait-gpu", action="store_true", help="Wait for GPU VRAM before running each job")
    args = parser.parse_args()

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    selected_ids = {c.strip() for c in args.cases.split(",") if c.strip()}
    presets = [p for p in OFFICIAL_PRESETS if not selected_ids or p["id"] in selected_ids]

    wrapper = REPO_ROOT / "engines" / "nvidia" / "joi" / "run_joi_turbo.py"
    outputs_dir = args.out_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for preset in presets:
        entry = dict(preset)
        img = args.demos_dir / preset["image_rel"]
        aud = args.demos_dir / preset["audio_rel"]
        for prof in profiles:
            out_mp4 = outputs_dir / f"{preset['id']}_{prof}.mp4"
            out_json = outputs_dir / f"{preset['id']}_{prof}.json"
            if not args.render_only:
                cmd = [
                    sys.executable,
                    str(wrapper),
                    "--profile",
                    prof,
                    "--image",
                    str(img),
                    "--audio",
                    str(aud),
                    "--prompt",
                    preset["prompt"],
                    "--out-video",
                    str(out_mp4),
                    "--out-metrics",
                    str(out_json),
                    "--work-dir",
                    str(args.out_dir / "work" / f"{preset['id']}_{prof}"),
                ]
                if args.wait_gpu:
                    cmd.append("--wait-gpu")
                subprocess.run(cmd, check=True)
            if out_json.is_file():
                entry[f"metrics_{prof}"] = json.loads(out_json.read_text(encoding="utf-8"))
        results.append(entry)

    manifest_path = args.out_dir / "results.json"
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = build_html(args.out_dir, args.demos_dir, results, profiles)
    print(f"[joi-compare] Report written to: {html_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
