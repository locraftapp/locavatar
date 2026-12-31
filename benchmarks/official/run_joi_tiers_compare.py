#!/usr/bin/env python3
"""Benchmark all 6 official joi.qq.com/#tiers cases (3x 1:1 stylized + 3x 16:9 photorealistic)
with identical inputs (1080p frame-0 portrait + original 32 kHz audio + official motion prompt):
  1) Local RTX 4090 · 540p Real-Time (`sr528`, 528x528 / 960x528)  vs  Official 4090 Turbo (540p)
  2) Local RTX 4090 · 720p Quality-First (Pure C++20/CUDA Full-44L + Full-36L VAE + ReCaVSR-5B 720p)
                                                                    vs  Official 5090 Turbo (720p)

Generates an interactive synchronized HTML comparison report with 1-click 540p & 720p split sliders.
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
DEFAULT_STORAGE_ROOT = Path(
    os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar")
)
DEFAULT_TIERS_DIR = DEFAULT_STORAGE_ROOT / "Joi-C1-Avatar" / "official_compare" / "tiers"
DEFAULT_MODEL_ROOT = DEFAULT_STORAGE_ROOT / "Joi-C1-Avatar" / "models"

TIER_CASES: list[dict[str, Any]] = [
    {
        "id": "hanfu_02_star_eyes",
        "group_zh": "风格化 · 1:1 动作特效",
        "title_zh": "01 汉服星星眼 · 捧脸惊叹",
        "title_en": "01 Star Eyes · Surprised Hanfu",
        "aspect": "1:1",
        "has_speech": False,
        "prompt": "Seeing something she loves, her eyes turn into bright sparkling stars as she cups both cheeks and exclaims in excitement.",
    },
    {
        "id": "catgirl_01_devil",
        "group_zh": "风格化 · 1:1 动作特效",
        "title_zh": "02 猫娘小恶魔角 · 蝙蝠翅膀",
        "title_en": "02 Imp Horns · Bat Wings Catgirl",
        "aspect": "1:1",
        "has_speech": False,
        "prompt": "She flashes a mischievous little grin as tiny red devil horns sprout on her head and a pair of small bat wings spreads behind her, finishing with a wink.",
    },
    {
        "id": "puppy_05_hearts_wink",
        "group_zh": "萌宠 · 1:1 动作特效",
        "title_zh": "03 卡通小狗 · 眨眼挥爪爱心",
        "title_en": "03 Wink & Paw Wave · Puppy",
        "aspect": "1:1",
        "has_speech": False,
        "prompt": "The cute puppy grins happily, winks one eye, and raises a front paw to wave at the camera while small pink hearts and sparkles float around it.",
    },
    {
        "id": "G_singing_06",
        "group_zh": "写实 16:9 · 歌唱口型",
        "title_zh": "04 歌唱舞台 · 节拍口型",
        "title_en": "04 Live Stage Singing",
        "aspect": "16:9",
        "has_speech": True,
        "prompt": "He sings expressively on stage with rhythmic head nods, a warm bright smile, and natural lip movements matching the beat.",
    },
    {
        "id": "G_emotion_01",
        "group_zh": "写实 16:9 · 情绪对白",
        "title_zh": "05 情绪表达 · 细腻微表情",
        "title_en": "05 Expressive Close-Up",
        "aspect": "16:9",
        "has_speech": True,
        "prompt": "Wearing studio headphones in front of a microphone, she speaks expressively with subtle micro-expressions, natural eye contact, and gentle hand gestures.",
    },
    {
        "id": "G_open_film_06",
        "group_zh": "写实 16:9 · 电影特写",
        "title_zh": "06 电影对白 · 光影质感",
        "title_en": "06 Cinematic Dialogue",
        "aspect": "16:9",
        "has_speech": True,
        "prompt": "In dramatic cinematic lighting, the older man speaks earnestly with nuanced facial expressions, furrowed brows, and intense, steady gaze.",
    },
]


def _fmt(m: dict[str, Any], k: str, unit: str = "") -> str:
    v = m.get(k)
    if v is None:
        return "—"
    if isinstance(v, list) and len(v) == 2:
        return f"{v[0]}×{v[1]}"
    if isinstance(v, float):
        return f"{v:.2f}{unit}"
    return f"{v}{unit}"


def build_html(tiers_dir: Path, results: list[dict[str, Any]]) -> Path:
    summary_rows: list[str] = []
    cards_html: list[str] = []

    for r in results:
        cid = r["id"]
        m540 = r.get("metrics_sr528") or {}
        m720 = r.get("metrics_hq720") or {}

        has_540 = (tiers_dir / "outputs" / f"{cid}_sr528.mp4").is_file()
        has_720 = (tiers_dir / "outputs" / f"{cid}_hq720.mp4").is_file()
        has_o4090 = (tiers_dir / "official" / f"{cid}_r4090.mp4").is_file()
        has_o5090 = (tiers_dir / "official" / f"{cid}_r5090.mp4").is_file()

        summary_rows.append(
            f"<tr>"
            f"<td><b>{html.escape(r['title_zh'])}</b><br><small>{html.escape(cid)} · {html.escape(r['aspect'])} · {'语音驱动 10s' if r['has_speech'] else '动作特效 5s'}</small></td>"
            f"<td>{_fmt(m540, 'output_size')}</td>"
            f"<td><b>{_fmt(m540, 'steady_fps', ' fps')}</b><br><small>E2E {_fmt(m540, 'e2e_fps', ' fps')} · TTFF {_fmt(m540, 'ttff_s', 's')}</small></td>"
            f"<td>{_fmt(m540, 'peak_vram_gib', ' GiB')}</td>"
            f"<td>{_fmt(m720, 'output_size')}</td>"
            f"<td><b>S1 {_fmt(m720, 'stage1_fps', ' fps')} / SR {_fmt(m720, 'sr_fps', ' fps')}</b><br><small>VAE[36L] {_fmt(m720, 'stage1_vae_s', 's')} · E2E {_fmt(m720, 'steady_fps', ' fps')}</small></td>"
            f"<td>S1 {_fmt(m720, 'stage1_vram_gib', 'G')} / SR {_fmt(m720, 'sr_peak_vram_gib', 'G')}</td>"
            f"</tr>"
        )

        slider_sources: list[dict[str, str]] = []
        if has_540:
            slider_sources.append({"id": "local_540", "label": "本机 4090 · 540p 实时 (sr528)", "src": f"outputs/{cid}_sr528.mp4"})
        if has_o4090:
            slider_sources.append({"id": "off_4090", "label": "官方 4090 Turbo · 540p 原片", "src": f"official/{cid}_r4090.mp4"})
        if has_720:
            slider_sources.append({"id": "local_720", "label": "本机 4090 · 720p 画质优先 (Full-36L + ReCaVSR-5B)", "src": f"outputs/{cid}_hq720.mp4"})
        if has_o5090:
            slider_sources.append({"id": "off_5090", "label": "官方 5090 Turbo · 720p 原片", "src": f"official/{cid}_r5090.mp4"})
        slider_json = html.escape(json.dumps(slider_sources, ensure_ascii=False))

        card_cols = [
            f"""<div class="vid-col input-col">
              <div class="col-hdr">输入条件 (1080p 首帧 + 原音 + Prompt)</div>
              <div class="input-preview">
                <img src="inputs/{html.escape(cid)}_frame0.png" alt="{html.escape(cid)}" />
              </div>
              {'<audio controls preload="metadata" src="inputs/' + html.escape(cid) + '.wav"></audio>' if r['has_speech'] else '<div class="silent-tag">无声动作特效样例（5.17s）</div>'}
              <div class="prompt-box">{html.escape(r['prompt'])}</div>
            </div>""",
            f"""<div class="vid-col">
              <div class="col-hdr rt540">本机 4090 · 540p 实时 ({_fmt(m540, 'output_size')} · <b>{_fmt(m540, 'steady_fps', ' fps')}</b> · {_fmt(m540, 'peak_vram_gib', ' GiB')})</div>
              {'<video src="outputs/' + html.escape(cid) + '_sr528.mp4" controls loop playsinline preload="metadata"></video>' if has_540 else '<div class="pending-box">待生成</div>'}
            </div>""",
            f"""<div class="vid-col">
              <div class="col-hdr off540">官方 4090 Turbo · 540p 原片 (joi.qq.com)</div>
              <video src="official/{html.escape(cid)}_r4090.mp4" controls loop playsinline preload="metadata"></video>
            </div>""",
            f"""<div class="vid-col">
              <div class="col-hdr hq720">本机 4090 · 720p 画质优先 (纯 C++ Full-44L+36L+ReCaVSR · {_fmt(m720, 'output_size')} · SR {_fmt(m720, 'sr_fps', ' fps')})</div>
              {'<video src="outputs/' + html.escape(cid) + '_hq720.mp4" controls loop playsinline preload="metadata"></video>' if has_720 else '<div class="pending-box">待生成</div>'}
            </div>""",
            f"""<div class="vid-col">
              <div class="col-hdr off720">官方 5090 Turbo · 720p 原片 (joi.qq.com)</div>
              <video src="official/{html.escape(cid)}_r5090.mp4" controls loop playsinline preload="metadata"></video>
            </div>""",
        ]

        cards_html.append(
            f"""<section class="case-card" id="case-{html.escape(cid)}" data-sources="{slider_json}">
              <div class="case-head">
                <div>
                  <span class="badge">{html.escape(r['group_zh'])}</span>
                  <h2>{html.escape(r['title_zh'])} <small>{html.escape(r['title_en'])}</small></h2>
                </div>
                <div class="case-actions">
                  <button type="button" class="btn-slider-540" onclick="openSliderPair('case-{html.escape(cid)}', '{html.escape(r['title_zh'])} · 540p 实时对比', 'local_540', 'off_4090')">🎚 540p 滑块对比</button>
                  <button type="button" class="btn-slider-720" onclick="openSliderPair('case-{html.escape(cid)}', '{html.escape(r['title_zh'])} · 720p 画质对比', 'local_720', 'off_5090')">🎚 720p 滑块对比</button>
                  <button type="button" onclick="syncCard('case-{html.escape(cid)}')">▶ 同步播放本组</button>
                  <button type="button" onclick="pauseCard('case-{html.escape(cid)}')">⏸ 暂停</button>
                </div>
              </div>
              <div class="vid-grid cols-5">
                {''.join(card_cols)}
              </div>
            </section>"""
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Joi C1-Avatar · 540p 实时 &amp; 720p 画质优先同输入官方对照 · LocAvatar</title>
  <style>
    :root {{
      --bg: #0b1020; --card: #121a30; --border: #263354;
      --text: #e8eefc; --muted: #93a4c9; --accent: #6366f1;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
    header {{ padding: 20px 26px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #111936 0%, #0b1020 100%); display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }}
    header h1 {{ margin: 0 0 6px; font-size: 21px; }}
    header p {{ margin: 0; color: var(--muted); font-size: 13px; }}
    header a {{ color: #93c5fd; text-decoration: none; }}
    .nav-pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .nav-pills a {{ background: #1c2747; border: 1px solid var(--border); color: var(--text); padding: 7px 12px; border-radius: 9px; font-size: 12px; font-weight: 600; }}
    .nav-pills a.active {{ background: #4f46e5; border-color: #818cf8; color: #fff; }}
    main {{ max-width: 1720px; margin: 0 auto; padding: 18px 20px 60px; }}
    .summary {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 15px; margin-bottom: 20px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .case-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 15px; margin-bottom: 20px; }}
    .case-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
    .case-head h2 {{ margin: 4px 0 0; font-size: 16px; }}
    .case-head small {{ color: var(--muted); font-weight: 400; font-size: 13px; }}
    .badge {{ display: inline-block; background: rgba(99,102,241,0.2); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.4); border-radius: 999px; font-size: 11px; padding: 2px 9px; }}
    .case-actions {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
    .case-actions button {{ background: #1c2747; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; }}
    .case-actions button:hover {{ border-color: var(--accent); }}
    .btn-slider-540 {{ background: linear-gradient(135deg, #2563eb, #06b6d4) !important; border-color: #38bdf8 !important; color: #fff !important; font-weight: 600; }}
    .btn-slider-720 {{ background: linear-gradient(135deg, #d97706, #db2777) !important; border-color: #fbbf24 !important; color: #fff !important; font-weight: 600; }}
    .vid-grid.cols-5 {{ display: grid; grid-template-columns: 0.92fr 1fr 1fr 1fr 1fr; gap: 10px; }}
    @media (max-width: 1280px) {{ .vid-grid.cols-5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 720px) {{ .vid-grid.cols-5 {{ grid-template-columns: 1fr; }} }}
    .vid-col {{ background: #0d1426; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
    .col-hdr {{ padding: 7px 10px; font-size: 11.5px; font-weight: 600; background: #16203a; border-bottom: 1px solid var(--border); }}
    .col-hdr.rt540 {{ background: rgba(59,130,246,0.22); color: #bfdbfe; }}
    .col-hdr.off540 {{ background: rgba(6,182,212,0.18); color: #a5f3fc; }}
    .col-hdr.hq720 {{ background: rgba(245,158,11,0.22); color: #fde68a; }}
    .col-hdr.off720 {{ background: rgba(16,185,129,0.18); color: #a7f3d0; }}
    .vid-col video {{ width: 100%; max-height: 360px; background: #000; display: block; object-fit: contain; }}
    .input-preview {{ flex: 1; display: flex; align-items: center; justify-content: center; background: #050812; padding: 6px; min-height: 170px; }}
    .input-preview img {{ max-width: 100%; max-height: 220px; border-radius: 8px; object-fit: contain; }}
    .input-col audio {{ width: 100%; padding: 4px 6px; }}
    .silent-tag {{ padding: 5px 10px; font-size: 11px; color: #94a3b8; border-top: 1px solid var(--border); }}
    .prompt-box {{ padding: 7px 10px; font-size: 11.5px; color: var(--muted); border-top: 1px solid var(--border); background: #10182d; }}
    .pending-box {{ flex: 1; min-height: 200px; display: flex; align-items: center; justify-content: center; color: var(--muted); font-size: 13px; }}
    .slider-modal {{ position: fixed; inset: 0; background: rgba(5,8,18,0.88); backdrop-filter: blur(8px); z-index: 9999; display: none; align-items: center; justify-content: center; padding: 18px; }}
    .slider-modal.open {{ display: flex; }}
    .slider-dialog {{ background: #10182d; border: 1px solid #334168; border-radius: 16px; width: min(1040px, 96vw); max-height: 94vh; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 24px 60px rgba(0,0,0,0.65); }}
    .slider-top {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
    .slider-top select, .slider-top button {{ background: #1c2747; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }}
    .slider-stage {{ position: relative; width: 100%; height: min(68vh, 660px); background: #000; overflow: hidden; user-select: none; cursor: ew-resize; }}
    .slider-stage video {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }}
    .slider-divider {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; box-shadow: 0 0 12px rgba(0,0,0,0.9); pointer-events: none; left: 50%; }}
    .slider-knob {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 34px; height: 34px; border-radius: 50%; background: rgba(15,23,42,0.92); border: 2px solid #fff; color: #fff; display: flex; align-items: center; justify-content: center; font-size: 13px; pointer-events: none; }}
    .slider-tag {{ position: absolute; top: 12px; padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; background: rgba(11,16,32,0.78); border: 1px solid rgba(255,255,255,0.22); pointer-events: none; }}
    .slider-tag.left {{ left: 12px; color: #93c5fd; }}
    .slider-tag.right {{ right: 12px; color: #a7f3d0; }}
    .slider-ctrl {{ display: flex; align-items: center; gap: 10px; padding: 10px 16px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); }}
    .slider-ctrl input[type=range] {{ flex: 1; accent-color: #6366f1; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Joi C1-Avatar · 540p 实时 &amp; 720p 画质优先同输入官方对照（RTX 4090）</h1>
      <p>
        完全对齐 <a href="https://joi.qq.com/#tiers" target="_blank" rel="noreferrer">joi.qq.com/#tiers</a> 官方 6 组多档用例（1080p 首帧 + 原音 32 kHz + 官方动作 Prompt）：
        <b>540p 实时</b>（本机 4090 <code>sr528</code> vs 官方 4090 540p 原片）&amp;
        <b>720p 画质优先</b>（本机纯 C++ <code>Full-44L + Full-36L VAE + ReCaVSR-5B</code> vs 官方 5090 720p 原片）
      </p>
    </div>
    <div class="nav-pills">
      <a href="../index.html">← 6 旗舰示例报告</a>
      <a href="index.html" class="active">540p 实时 &amp; 720p 官方四档对照</a>
      <a href="/?mode=joi">Web Demo</a>
    </div>
  </header>
  <main>
    <section class="summary">
      <table>
        <thead>
          <tr>
            <th>官方多档用例 (joi.qq.com/#tiers)</th>
            <th>540p 实时分辨率</th><th>4090 稳态 / E2E · TTFF</th><th>540p 显存</th>
            <th>720p 画质优先分辨率</th><th>纯 C++ S1 / SR FPS</th><th>720p 显存 (S1/SR)</th>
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
    function openSliderPair(cardId, title, leftId, rightId) {{
      const card = document.getElementById(cardId);
      if (!card) return;
      _sliderSources = JSON.parse(card.dataset.sources || '[]');
      document.getElementById('sliderTitle').textContent = '🎚 ' + title;
      const selL = document.getElementById('selLeft'), selR = document.getElementById('selRight');
      selL.innerHTML = ''; selR.innerHTML = '';
      let idxL = 0, idxR = Math.max(0, _sliderSources.length - 1);
      _sliderSources.forEach((s, idx) => {{
        selL.add(new Option(s.label, idx));
        selR.add(new Option(s.label, idx));
        if (s.id === leftId) idxL = idx;
        if (s.id === rightId) idxR = idx;
      }});
      selL.value = idxL;
      selR.value = idxR;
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
    html_path = tiers_dir / "index.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark official joi.qq.com/#tiers 540p RT & 720p HQ cases")
    parser.add_argument("--tiers-dir", type=Path, default=DEFAULT_TIERS_DIR)
    parser.add_argument("--cases", default="", help="Optional comma-separated case ids")
    parser.add_argument("--skip-540", action="store_true")
    parser.add_argument("--skip-720", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()

    selected = {c.strip() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in TIER_CASES if not selected or c["id"] in selected]

    tiers_dir = args.tiers_dir.resolve()
    outputs_dir = tiers_dir / "outputs"
    samples_dir = tiers_dir / "native_samples"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    joi_py = Path("/root/venvs/joi_turbo/bin/python")
    wrapper = REPO_ROOT / "engines" / "nvidia" / "joi" / "run_joi_turbo.py"
    export_script = REPO_ROOT / "engines" / "nvidia" / "joi" / "scripts" / "export_joi_stage1.py"
    joi_native = REPO_ROOT / "build-joi-sm89" / "bin" / "joi_native"
    h3_w = DEFAULT_MODEL_ROOT / "weights" / "turbo" / "joi_44l_w4a8.safetensors"
    full36_w = DEFAULT_STORAGE_ROOT / "SenseNova-Realita-V1.0-Comfyui" / "vae" / "minimax_h3_video_vae_fp16.safetensors"
    recavsr_dit = DEFAULT_MODEL_ROOT / "weights" / "recavsr_720p" / "recavsr720_fp8.safetensors"
    recavsr_dec = DEFAULT_MODEL_ROOT / "weights" / "recavsr_720p" / "flashdecoder.safetensors"

    results: list[dict[str, Any]] = []
    for c in cases:
        cid = c["id"]
        entry = dict(c)
        img = tiers_dir / "inputs" / f"{cid}_frame0.png"
        wav = tiers_dir / "inputs" / f"{cid}.wav"
        out_540 = outputs_dir / f"{cid}_sr528.mp4"
        json_540 = outputs_dir / f"{cid}_sr528.json"
        out_720 = outputs_dir / f"{cid}_hq720.mp4"
        json_720 = outputs_dir / f"{cid}_hq720.json"
        sample_sf = samples_dir / f"{cid}.safetensors"

        if not args.render_only and not args.skip_540 and not out_540.is_file():
            print(f"\n================ [{cid}] 540p REAL-TIME (sr528) ================", flush=True)
            cmd540 = [
                sys.executable, str(wrapper),
                "--profile", "sr528",
                "--image", str(img),
                "--audio", str(wav),
                "--prompt", c["prompt"],
                "--out-video", str(out_540),
                "--out-metrics", str(json_540),
                "--work-dir", str(tiers_dir / "work" / f"{cid}_sr528"),
            ]
            subprocess.run(cmd540, check=True)

        if not args.render_only and not args.skip_720 and not out_720.is_file():
            if not sample_sf.is_file():
                print(f"\n================ [{cid}] Export Stage-1 Conditioning ================", flush=True)
                env_exp = os.environ.copy()
                env_exp["JOI_MODEL_ROOT"] = str(DEFAULT_MODEL_ROOT)
                subprocess.run(
                    [
                        str(joi_py), "-B", "-u", str(export_script),
                        "--sample-image", str(img),
                        "--sample-audio", str(wav),
                        "--sample-prompt", c["prompt"],
                        "--sample-out", str(sample_sf),
                    ],
                    env=env_exp,
                    check=True,
                )
            print(f"\n================ [{cid}] 720p QUALITY-FIRST (Full-44L + Full-36L + ReCaVSR-5B) ================", flush=True)
            env_nat = os.environ.copy()
            env_nat["H3_DETAIL_SHARPEN"] = "0.0"
            cmd720 = [
                str(joi_native),
                "--h3-weights", str(h3_w),
                "--vae", "full36",
                "--h3-vae", str(full36_w),
                "--mode", "recavsr720",
                "--recavsr-dit", str(recavsr_dit),
                "--recavsr-dec", str(recavsr_dec),
                "--sample", str(sample_sf),
                "--reuse", "0", "--clean-interval", "1", "--history", "4", "--sink", "2",
                "--metrics", str(json_720),
                "--output", str(out_720),
            ]
            subprocess.run(cmd720, env=env_nat, check=True)

        if json_540.is_file():
            entry["metrics_sr528"] = json.loads(json_540.read_text(encoding="utf-8"))
        if json_720.is_file():
            entry["metrics_hq720"] = json.loads(json_720.read_text(encoding="utf-8"))
        results.append(entry)

    (tiers_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = build_html(tiers_dir, results)
    print(f"[joi-tiers] Report written to: {html_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
