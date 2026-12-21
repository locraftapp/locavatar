#!/usr/bin/env python3
"""Generate unified interactive HTML benchmark report for Vidu S3, SenseNova-Realita H3 (FAST8),
and Original MiniMax-H3 REF2VA + Pi-H3 1.5 2-step DWD."""
from __future__ import annotations

import argparse
import html
import json
import statistics
from datetime import datetime
from pathlib import Path

from _bench_common import ALL_SIZE_LABELS, default_benchmark_dir, detect_gpu_info

SIZES = ALL_SIZE_LABELS


def load_result(bench_dir: Path, engine: str, case_id: str, size_label: str) -> dict | None:
    jp = bench_dir / "outputs" / engine / case_id / f"{size_label}.json"
    if not jp.exists():
        return None
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
        mp4 = jp.with_suffix(".mp4")
        data["_rel_mp4"] = f"{mp4.relative_to(bench_dir)}?v={int(mp4.stat().st_mtime)}" if mp4.exists() else ""
        return data
    except Exception as err:
        return {"status": "failed", "error": f"bad json: {err}"}


def fmt_s(v) -> str:
    if v is None:
        return "—"
    return f"{float(v):.2f}s"


def fmt_fps(v) -> str:
    if v is None:
        return "—"
    return f"{float(v):.2f}"


def fmt_vram(mib) -> str:
    if mib is None or float(mib) <= 0:
        return "—"
    m = float(mib)
    return f"{m/1024:.2f} GiB ({m:.0f} MiB)"


def mean_or_none(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def max_or_none(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def infer_gpu_banner(results: dict) -> str:
    for eng in ("h3", "s3", "orig_h3_dwd"):
        for r in results[eng].values():
            if r and r.get("status") == "passed" and r.get("gpu_name"):
                total_mib = (r.get("vram_mib") or {}).get("gpu_total", 0.0)
                gib = f"{total_mib/1024:.0f} GB" if total_mib else ""
                sm = r.get("gpu_sm", "")
                extra = ", ".join(x for x in (gib, sm) if x)
                return f"{r['gpu_name']} ({extra})" if extra else r["gpu_name"]
    gi = detect_gpu_info()
    return f"{gi['name']} ({gi['vram_gib']:.0f} GB, {gi['sm']})"


def stage_summary_html(engine: str, r: dict) -> str:
    st = r.get("stage_timings_s") or {}
    vr = r.get("vram_mib") or {}
    if engine == "s3":
        rows = [
            ("Text (T5Gemma)", st.get("text_encode"), vr.get("t5_text_peak")),
            ("Audio (DAC+W2V)", st.get("audio_encode"), vr.get("audio_peak")),
            ("Image Anchor VAE", st.get("image_encode"), vr.get("image_encode_peak")),
            ("Backbone DiT", st.get("backbone"), vr.get("backbone_peak")),
            ("Refiner DiT", st.get("refiner_dit"), vr.get("refiner_decode_peak")),
            ("LightVAE Decode", st.get("lightvae_decode"), None),
            ("Feedback VAE", st.get("feedback_vae"), None),
            ("NanoVSR 2x", st.get("nanovsr"), vr.get("nanovsr_peak") if st.get("nanovsr", 0) > 0 else None),
            ("Mux (H.264/AAC)", st.get("mux"), None),
        ]
    elif engine == "orig_h3_dwd":
        rows = [
            ("Qwen3-VL Cond (4-bit)", st.get("qwen_cond"), None),
            ("Audio/Ref Prep", st.get("audio_ref_prep"), None),
            ("Step-1 (含权重加载)", st.get("step1_cold"), None),
            ("Step-2 (热驻留单步)", st.get("step2_warm"), None),
            ("DiT 热稳态 (2×Step2)", st.get("dit_denoise"), vr.get("dit_peak")),
            ("Sol DWD 像素头 (0-VAE)", st.get("dwd_decode"), None),
            ("NanoVSR 2x", st.get("nanovsr"), vr.get("nanovsr_peak") if st.get("nanovsr", 0) > 0 else None),
            ("Mux (H.264/AAC)", st.get("mux"), None),
        ]
    else:
        rows = [
            ("Qwen3-VL Cond (4-bit)", st.get("qwen_cond"), vr.get("qwen_peak")),
            ("Audio/Ref Prep", st.get("audio_ref_prep"), vr.get("prep_peak")),
            ("Prefill", st.get("prefill"), vr.get("prefill_peak")),
            ("DiT Denoise", st.get("dit_denoise"), vr.get("dit_peak")),
            ("FAST8 VAE Decode", st.get("video_vae"), vr.get("vae_peak")),
            ("Audio VAE Decode", st.get("audio_vae"), None),
            ("NanoVSR 2x", st.get("nanovsr"), vr.get("nanovsr_peak") if st.get("nanovsr", 0) > 0 else None),
            ("Mux (H.264/AAC)", st.get("mux"), None),
        ]
    trs = []
    for name, sec, vm in rows:
        if sec is None and vm is None:
            continue
        trs.append(
            f"<tr><td>{html.escape(name)}</td><td class='num'>{fmt_s(sec)}</td>"
            f"<td class='num'>{fmt_vram(vm) if vm else '—'}</td></tr>"
        )
    return (
        "<table class='mini-tbl'><thead><tr><th>阶段</th><th>耗时</th><th>峰值显存</th></tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table>"
    )


def build_engine_summary_table(engine: str, title: str, cases: list[dict], results: dict) -> str:
    rows_html = []
    for sz in SIZES:
        recs = [results[engine].get((c["id"], sz)) for c in cases]
        ok = [r for r in recs if r and r.get("status") == "passed"]
        fail = [r for r in recs if r and r.get("status") != "passed"]
        if not ok and not fail:
            rows_html.append(
                f"<tr><td><b>{sz}</b></td><td colspan='10' class='muted'>待测 (0/{len(cases)})</td></tr>"
            )
            continue

        avg_gen = mean_or_none([r.get("generation_seconds") for r in ok])
        avg_fps = mean_or_none([r.get("generation_fps") for r in ok])
        avg_vram = mean_or_none([(r.get("vram_mib") or {}).get("run_peak") for r in ok])
        max_vram = max_or_none([(r.get("vram_mib") or {}).get("run_peak") for r in ok])

        if engine == "s3":
            s1 = mean_or_none([(r.get("stage_timings_s") or {}).get("backbone") for r in ok])
            s2 = mean_or_none([(r.get("stage_timings_s") or {}).get("refiner_dit") for r in ok])
            s3 = mean_or_none([(r.get("stage_timings_s") or {}).get("lightvae_decode") for r in ok])
            s4 = mean_or_none([(r.get("stage_timings_s") or {}).get("nanovsr") for r in ok])
        elif engine == "orig_h3_dwd":
            s1 = mean_or_none([(r.get("stage_timings_s") or {}).get("step2_warm") for r in ok])
            s2 = mean_or_none([(r.get("stage_timings_s") or {}).get("dit_denoise") for r in ok])
            s3 = mean_or_none([(r.get("stage_timings_s") or {}).get("dwd_decode") for r in ok])
            s4 = mean_or_none([(r.get("stage_timings_s") or {}).get("nanovsr") for r in ok])
        else:
            s1 = mean_or_none([(r.get("stage_timings_s") or {}).get("prefill") for r in ok])
            s2 = mean_or_none([(r.get("stage_timings_s") or {}).get("dit_denoise") for r in ok])
            s3 = mean_or_none([(r.get("stage_timings_s") or {}).get("video_vae") for r in ok])
            s4 = mean_or_none([(r.get("stage_timings_s") or {}).get("nanovsr") for r in ok])

        extra_cols = f"<td class='num'>{fmt_s(s1)}</td><td class='num'>{fmt_s(s2)}</td><td class='num'>{fmt_s(s3)}</td><td class='num'>{fmt_s(s4)}</td>"
        fps_cls = "ok-rt" if (avg_fps is not None and avg_fps >= 24.0) else "warn-rt"
        status_str = f"{len(ok)}/{len(cases)}" + (f" (失败 {len(fail)})" if fail else "")
        rows_html.append(
            f"<tr>"
            f"<td><b>{sz}</b></td>"
            f"<td class='num'>{status_str}</td>"
            f"<td class='num'>{fmt_s(avg_gen)}</td>"
            f"<td class='num {fps_cls}'><b>{fmt_fps(avg_fps)} fps</b></td>"
            f"{extra_cols}"
            f"<td class='num'>{fmt_vram(avg_vram)}</td>"
            f"<td class='num'>{fmt_vram(max_vram)}</td>"
            f"</tr>"
        )

    if engine == "s3":
        stage_headers = "<th>Backbone</th><th>Refiner DiT</th><th>LightVAE</th><th>NanoVSR</th>"
    elif engine == "orig_h3_dwd":
        stage_headers = "<th>热单步 (Step2)</th><th>DiT 稳态 (2步)</th><th>Sol DWD (0-VAE)</th><th>NanoVSR</th>"
    else:
        stage_headers = "<th>Prefill</th><th>DiT 去噪</th><th>FAST8 VAE</th><th>NanoVSR</th>"

    return f"""
    <div class="card">
      <h2>{html.escape(title)}</h2>
      <div class="table-wrap">
        <table class="summary-tbl">
          <thead>
            <tr>
              <th>短边规格</th>
              <th>通过数</th>
              <th>平均生成耗时 (5s)</th>
              <th>平均 FPS</th>
              {stage_headers}
              <th>平均峰值显存</th>
              <th>最大峰值显存</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """


def render_cell(engine: str, r: dict | None, badge: str) -> str:
    if r is None:
        return f"<div class='eng-box pending'><div class='eng-hdr'><span class='badge {engine}'>{badge}</span><span class='muted'>待运行</span></div></div>"
    if r.get("status") != "passed":
        err = html.escape(str(r.get("error", "unknown error")))
        return (
            f"<div class='eng-box fail'><div class='eng-hdr'><span class='badge {engine}'>{badge}</span>"
            f"<span class='err-tag'>FAILED</span></div><div class='err-msg'>{err}</div></div>"
        )

    out_sz = r.get("output_size") or [0, 0]
    gen_s = r.get("generation_seconds")
    fps = r.get("generation_fps")
    vram_run = (r.get("vram_mib") or {}).get("run_peak")
    fps_cls = "ok-rt" if (fps is not None and fps >= 24.0) else "warn-rt"
    rel_mp4 = html.escape(r.get("_rel_mp4", ""))
    mode_note = html.escape(r.get("task_mode", ""))
    mode_span = f"<span class='mode-pill'>{mode_note}</span>" if mode_note else ""
    video_html = (
        f"<video controls preload='none' playsinline src='{rel_mp4}'></video>"
        if rel_mp4 else "<div class='muted'>无 MP4 文件</div>"
    )
    details_html = stage_summary_html(engine, r)
    return f"""
    <div class="eng-box ok">
      <div class="eng-hdr">
        <span class="badge {engine}">{badge}</span>
        {mode_span}
        <span class="res-tag">{out_sz[0]}×{out_sz[1]}</span>
        <span class="fps-tag {fps_cls}">{fmt_fps(fps)} fps</span>
      </div>
      {video_html}
      <div class="metrics-bar">
        <span>耗时: <b>{fmt_s(gen_s)}</b></span>
        <span>显存峰值: <b>{fmt_vram(vram_run)}</b></span>
      </div>
      <details>
        <summary>各阶段耗时 &amp; 显存明细</summary>
        {details_html}
      </details>
    </div>
    """


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--output", type=Path, default=None, help="Output HTML path (default: <benchmark-dir>/report.html)")
    args = ap.parse_args()

    bench_dir = args.benchmark_dir.expanduser().resolve()
    manifest_path = bench_dir / "cases_manifest.json"
    out_html = (args.output.expanduser().resolve() if args.output else bench_dir / "report.html")

    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = {"s3": {}, "h3": {}, "orig_h3_dwd": {}}
    s3_ok = h3_ok = orig_ok = 0
    for c in cases:
        for sz in SIZES:
            rs = load_result(bench_dir, "s3", c["id"], sz)
            rh = load_result(bench_dir, "h3", c["id"], sz)
            ro = load_result(bench_dir, "orig_h3_dwd", c["id"], sz)
            results["s3"][(c["id"], sz)] = rs
            results["h3"][(c["id"], sz)] = rh
            results["orig_h3_dwd"][(c["id"], sz)] = ro
            if rs and rs.get("status") == "passed":
                s3_ok += 1
            if rh and rh.get("status") == "passed":
                h3_ok += 1
            if ro and ro.get("status") == "passed":
                orig_ok += 1

    total_cells = len(cases) * len(SIZES)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gpu_banner = infer_gpu_banner(results)
    groups = sorted({c["group"] for c in cases})

    s3_summary = build_engine_summary_table(
        "s3", "① Vidu-S3 Avatar Mini (SageAttention + LightVAE + NanoVSR) 各尺寸汇总", cases, results
    )
    h3_summary = build_engine_summary_table(
        "h3", "② SenseNova-Realita H3 + FAST8 VAE (CAS 0.42) (NVFP4 + 4-bit Qwen3-VL + 4步流式 + NanoVSR) 各尺寸汇总", cases, results
    )
    orig_summary = build_engine_summary_table(
        "orig_h3_dwd", "③ 原版 MiniMax-H3 REF2VA + Pi-H3 1.5 2-step DWD (NVFP4 离线折叠 + 4-bit Qwen3-VL + Sol DWD 0-VAE + NanoVSR) 各尺寸汇总", cases, results
    )

    case_sections = []
    for idx, c in enumerate(cases, 1):
        cid = c["id"]
        rel_img = str(Path(c["image"]).relative_to(bench_dir))
        rel_aud = str(Path(c["driving_audio"]).relative_to(bench_dir)) if c.get("driving_audio") else ""
        rel_off = str(Path(c["official_5s"]).relative_to(bench_dir)) if c.get("official_5s") else ""
        aud_src_desc = html.escape(c.get("audio_source_desc") or "本地统一驱动音频 (5.0s)")
        src_urls = c.get("source_urls") or {}
        src_links = " · ".join(
            f"<a href='{html.escape(u)}' target='_blank' rel='noopener' style='color:#79c0ff'>{html.escape(k)}</a>"
            for k, u in src_urls.items() if u
        )
        aud_html = (
            f"<div style='margin-top:8px'><div class='ref-lbl'>统一输入音频 (5s · {aud_src_desc})</div>"
            f"<audio controls preload='none' style='width:100%;height:32px' src='{html.escape(rel_aud)}'></audio></div>"
            if rel_aud else ""
        )
        src_html = f"<div style='margin-top:6px;font-size:11px;color:var(--muted)'>来源: {src_links}</div>" if src_links else ""
        off_video_html = (
            f"<div class='ref-box'><div class='ref-lbl'>官方参考成片 (前 5s)</div>"
            f"<video controls preload='none' playsinline src='{html.escape(rel_off)}'></video></div>"
            if rel_off else
            "<div class='ref-box'><div class='ref-lbl'>官方参考成片</div><div class='muted'>上游 GitHub 未附匹配官方 MP4</div></div>"
        )
        size_cards = []
        for sz in SIZES:
            rs = results["s3"].get((cid, sz))
            rh = results["h3"].get((cid, sz))
            ro = results["orig_h3_dwd"].get((cid, sz))
            size_cards.append(f"""
            <div class="size-card" data-size="{sz}">
              <div class="size-title">
                <span>短边 <b>{sz}</b></span>
                <div class="sync-ctrls">
                  <button type="button" class="sync-btn" data-action="toggle" title="同步播放/暂停本档三引擎">▶ 同步播放</button>
                  <button type="button" class="sync-btn" data-action="restart" title="从 0 秒同步重播">↺ 重头</button>
                  <button type="button" class="sync-btn sync-audio" data-action="audio" data-audio="h3" title="切换同步播放时的音频来源（避免多轨回声）">🔊 音频:Realita</button>
                </div>
              </div>
              <div class="pair-grid">
                <div class="eng-col" data-eng="s3">{render_cell("s3", rs, "Vidu S3")}</div>
                <div class="eng-col" data-eng="h3">{render_cell("h3", rh, "Realita H3")}</div>
                <div class="eng-col" data-eng="orig_h3_dwd">{render_cell("orig_h3_dwd", ro, "原H3 Pi2 DWD")}</div>
              </div>
            </div>
            """)

        case_sections.append(f"""
        <section class="case-block" id="case-{html.escape(cid)}" data-group="{html.escape(c['group'])}">
          <div class="case-header">
            <div>
              <h3>#{idx} · {html.escape(cid)} — {html.escape(c['title'])}</h3>
              <div class="case-meta">
                <span class="pill">{html.escape(c['group'])}</span>
                <span class="pill">模式: {html.escape(c['mode'])}</span>
                <span class="pill">原图: {c['source_width']}×{c['source_height']}</span>
              </div>
            </div>
          </div>
          <div class="ref-row">
            <div class="ref-box">
              <div class="ref-lbl">输入参考图</div>
              <img src="{html.escape(rel_img)}" loading="lazy" alt="{html.escape(cid)}" />
            </div>
            {off_video_html}
            <div class="ref-box prompt-box">
              <div class="ref-lbl">Prompt 摘要 &amp; 统一输入音频</div>
              <pre>{html.escape((c.get('h3_prompt') or c.get('s3_prompt') or '')[:900])}</pre>
              {aud_html}
              {src_html}
            </div>
          </div>
          <div class="sizes-grid">
            {''.join(size_cards)}
          </div>
        </section>
        """)

    group_opts = "".join(f"<option value='{html.escape(g)}'>{html.escape(g)}</option>" for g in groups)
    size_opts = "".join(f"<option value='{s}'>{s}</option>" for s in SIZES)
    nav_links = "".join(f"<a href='#case-{html.escape(c['id'])}'>{html.escape(c['id'])}</a>" for c in cases)

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LocAvatar 官方全量评测报告 ({html.escape(gpu_banner)})</title>
<style>
:root {{
  --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3; --muted: #8b949e;
  --s3: #388bfd; --h3: #a371f7; --ok: #3fb950; --warn: #d29922; --err: #f85149;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
header {{ padding: 24px 28px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #101726 0%, #161b22 100%); }}
header h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
.sub {{ color: var(--muted); font-size: 13px; }}
.kpi-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 16px; }}
.kpi {{ background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; min-width: 170px; }}
.kpi .k {{ font-size: 12px; color: var(--muted); }}
.kpi .v {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
main {{ max-width: 1800px; margin: 0 auto; padding: 20px 24px 60px; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
.card h2 {{ margin: 0 0 12px 0; font-size: 17px; }}
.table-wrap {{ overflow-x: auto; }}
table.summary-tbl {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
table.summary-tbl th, table.summary-tbl td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
table.summary-tbl th {{ color: var(--muted); font-weight: 600; background: #121720; }}
.num {{ text-align: right !important; font-variant-numeric: tabular-nums; }}
.ok-rt {{ color: var(--ok); }}
.warn-rt {{ color: var(--warn); }}
.muted {{ color: var(--muted); }}
.toolbar {{ position: sticky; top: 0; z-index: 20; background: rgba(13,17,23,0.95); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 12px 24px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
.toolbar label {{ font-size: 13px; color: var(--muted); display: flex; align-items: center; gap: 6px; }}
.toolbar select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 13px; }}
.case-nav {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 18px; }}
.case-nav a {{ font-size: 12px; color: #79c0ff; text-decoration: none; background: var(--card); border: 1px solid var(--border); padding: 3px 8px; border-radius: 999px; }}
.case-nav a:hover {{ border-color: #79c0ff; }}
.case-block {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 28px; }}
.case-header h3 {{ margin: 0 0 6px 0; font-size: 18px; }}
.case-meta {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
.pill {{ font-size: 12px; padding: 2px 9px; border-radius: 999px; background: #21262d; color: #c9d1d9; border: 1px solid var(--border); }}
.ref-row {{ display: grid; grid-template-columns: 200px 260px 1fr; gap: 14px; margin-bottom: 16px; }}
@media (max-width: 900px) {{ .ref-row {{ grid-template-columns: 1fr; }} }}
.ref-box {{ background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
.ref-lbl {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }}
.ref-box img, .ref-box video {{ width: 100%; max-height: 240px; object-fit: contain; border-radius: 6px; background: #000; }}
.prompt-box pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 12px; color: #c9d1d9; max-height: 220px; overflow-y: auto; }}
.sizes-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(760px, 1fr)); gap: 14px; }}
@media (max-width: 820px) {{ .sizes-grid {{ grid-template-columns: 1fr; }} }}
.size-card {{ background: #0d1117; border: 1px solid var(--border); border-radius: 9px; padding: 12px; }}
.size-title {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; font-size: 14px; margin-bottom: 8px; color: #f0f6fc; }}
.sync-ctrls {{ display: flex; align-items: center; gap: 6px; }}
.sync-btn {{ background: #21262d; color: #e6edf3; border: 1px solid var(--border); border-radius: 6px; padding: 3px 9px; font-size: 12px; cursor: pointer; transition: background 0.15s, border-color 0.15s; }}
.sync-btn:hover {{ background: #30363d; border-color: #79c0ff; }}
.sync-btn.playing {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
.sync-btn.sync-audio {{ color: #c9d1d9; font-size: 11px; }}
.pair-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.pair-grid.single {{ grid-template-columns: 1fr; }}
.eng-box {{ background: #161b22; border: 1px solid var(--border); border-radius: 8px; padding: 8px; }}
.eng-box.fail {{ border-color: var(--err); }}
.eng-hdr {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; font-size: 12px; }}
.badge {{ padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; color: #fff; }}
.badge.s3 {{ background: var(--s3); }}
.badge.h3 {{ background: var(--h3); }}
.badge.orig_h3_dwd {{ background: #2ea043; }}
.mode-pill {{ font-size: 10px; padding: 1px 5px; border-radius: 4px; background: #21262d; color: #c9d1d9; }}
.res-tag {{ color: var(--muted); font-family: monospace; }}
.fps-tag {{ margin-left: auto; font-weight: 700; font-family: monospace; }}
.err-tag {{ color: var(--err); font-weight: 700; }}
.err-msg {{ font-size: 11px; color: #ffa198; word-break: break-word; }}
.eng-box video {{ width: 100%; max-height: 260px; background: #000; border-radius: 6px; }}
.metrics-bar {{ display: flex; justify-content: space-between; font-size: 12px; margin-top: 6px; color: #c9d1d9; gap: 8px; flex-wrap: wrap; }}
details {{ margin-top: 6px; font-size: 12px; }}
details summary {{ cursor: pointer; color: #79c0ff; user-select: none; }}
.mini-tbl {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 11px; }}
.mini-tbl th, .mini-tbl td {{ padding: 3px 5px; border-bottom: 1px solid #21262d; }}
.mini-tbl th {{ color: var(--muted); }}
.hidden {{ display: none !important; }}
</style>
</head>
<body>
<header>
  <h1>LocAvatar 官方全量评测报告 — Vidu S3 vs Realita H3 (FAST8) vs 原版 H3 + Pi 2-step DWD</h1>
  <div class="sub">测试机器：{html.escape(gpu_banner)} · 每条视频 5.0 s (24 fps) · <a href="realita_36l_vs_fast8.html" style="color:#79c0ff">36L vs FAST8 对比</a> · 更新时间：{now_str}</div>
  <div class="kpi-row">
    <div class="kpi"><div class="k">官方测试用例数</div><div class="v">{len(cases)} 组</div></div>
    <div class="kpi"><div class="k">测试短边规格</div><div class="v">{len(SIZES)} 档 (288~768)</div></div>
    <div class="kpi"><div class="k">Vidu S3 完成度</div><div class="v" style="color:var(--s3)">{s3_ok} / {total_cells}</div></div>
    <div class="kpi"><div class="k">Realita H3 (FAST8) 完成度</div><div class="v" style="color:var(--h3)">{h3_ok} / {total_cells}</div></div>
    <div class="kpi"><div class="k">原版 H3 Pi2 DWD 完成度</div><div class="v" style="color:#3fb950">{orig_ok} / {total_cells}</div></div>
  </div>
</header>

<div class="toolbar">
  <label>用例分组:
    <select id="fGroup"><option value="ALL">全部 ({len(cases)})</option>{group_opts}</select>
  </label>
  <label>引擎视图:
    <select id="fEng">
      <option value="ALL">三引擎并排对比</option>
      <option value="s3">仅看 Vidu S3</option>
      <option value="h3">仅看 Realita H3 (FAST8)</option>
      <option value="orig_h3_dwd">仅看 原版 H3 Pi2 DWD</option>
    </select>
  </label>
  <label>短边尺寸:
    <select id="fSize"><option value="ALL">全部 12 档</option>{size_opts}</select>
  </label>
</div>

<main>
  {s3_summary}
  {h3_summary}
  {orig_summary}
  <div class="case-nav">{nav_links}</div>
  {''.join(case_sections)}
</main>

<script>
const fGroup = document.getElementById('fGroup');
const fEng = document.getElementById('fEng');
const fSize = document.getElementById('fSize');
function applyFilters() {{
  const g = fGroup.value, e = fEng.value, s = fSize.value;
  document.querySelectorAll('.case-block').forEach(el => {{
    el.classList.toggle('hidden', g !== 'ALL' && el.dataset.group !== g);
  }});
  document.querySelectorAll('.size-card').forEach(el => {{
    el.classList.toggle('hidden', s !== 'ALL' && el.dataset.size !== s);
  }});
  document.querySelectorAll('.pair-grid').forEach(el => {{
    el.classList.toggle('single', e !== 'ALL');
  }});
  document.querySelectorAll('.eng-col').forEach(el => {{
    el.classList.toggle('hidden', e !== 'ALL' && el.dataset.eng !== e);
  }});
}}
[fGroup, fEng, fSize].forEach(el => el.addEventListener('change', applyFilters));

function getCardVideos(card) {{
  return Array.from(card.querySelectorAll('.eng-col:not(.hidden) video'));
}}
function applyAudioMode(card, mode) {{
  card.querySelectorAll('.eng-col').forEach(col => {{
    const v = col.querySelector('video');
    if (v) v.muted = (mode === 'mute' || col.dataset.eng !== mode);
  }});
}}
function ensureReady(v) {{
  return new Promise(resolve => {{
    if (v.readyState >= 2) return resolve();
    const done = () => {{ v.removeEventListener('canplay', done); v.removeEventListener('loadeddata', done); v.removeEventListener('error', done); resolve(); }};
    v.addEventListener('canplay', done, {{ once: true }});
    v.addEventListener('loadeddata', done, {{ once: true }});
    v.addEventListener('error', done, {{ once: true }});
    v.preload = 'auto';
    v.load();
  }});
}}
async function syncPlay(card, restart) {{
  const vids = getCardVideos(card);
  if (!vids.length) return;
  const audioBtn = card.querySelector('.sync-btn[data-action="audio"]');
  const mode = audioBtn ? audioBtn.dataset.audio : 'h3';
  applyAudioMode(card, mode);
  await Promise.all(vids.map(ensureReady));
  const t = restart ? 0 : Math.min(...vids.map(v => v.ended ? 0 : v.currentTime));
  vids.forEach(v => {{ try {{ v.currentTime = t; }} catch (_) {{}} }});
  await Promise.all(vids.map(v => v.play().catch(() => {{}})));
  const tgl = card.querySelector('.sync-btn[data-action="toggle"]');
  if (tgl) {{ tgl.textContent = '⏸ 暂停同步'; tgl.classList.add('playing'); }}
}}
function syncPause(card) {{
  getCardVideos(card).forEach(v => v.pause());
  const tgl = card.querySelector('.sync-btn[data-action="toggle"]');
  if (tgl) {{ tgl.textContent = '▶ 同步播放'; tgl.classList.remove('playing'); }}
}}
document.querySelectorAll('.size-card').forEach(card => {{
  const vids = Array.from(card.querySelectorAll('.eng-col video'));
  let syncingSeek = false;
  vids.forEach(v => {{
    v.addEventListener('ended', () => {{
      const active = getCardVideos(card);
      if (active.every(x => x.paused || x.ended)) {{
        const tgl = card.querySelector('.sync-btn[data-action="toggle"]');
        if (tgl) {{ tgl.textContent = '▶ 同步播放'; tgl.classList.remove('playing'); }}
      }}
    }});
    v.addEventListener('seeked', () => {{
      if (syncingSeek) return;
      syncingSeek = true;
      const target = v.currentTime;
      getCardVideos(card).forEach(other => {{
        if (other !== v && Math.abs(other.currentTime - target) > 0.08) {{
          try {{ other.currentTime = target; }} catch (_) {{}}
        }}
      }});
      setTimeout(() => {{ syncingSeek = false; }}, 80);
    }});
  }});
  card.addEventListener('click', ev => {{
    const btn = ev.target.closest('.sync-btn');
    if (!btn) return;
    const act = btn.dataset.action;
    if (act === 'toggle') {{
      const active = getCardVideos(card);
      const anyPlaying = active.some(v => !v.paused && !v.ended);
      if (anyPlaying) syncPause(card);
      else syncPlay(card, false);
    }} else if (act === 'restart') {{
      syncPlay(card, true);
    }} else if (act === 'audio') {{
      const order = ['h3', 'orig_h3_dwd', 's3', 'mute'];
      const labels = {{ h3: '🔊 音频:Realita', orig_h3_dwd: '🔊 音频:原H3', s3: '🔊 音频:S3', mute: '🔇 静音' }};
      const next = order[(order.indexOf(btn.dataset.audio || 'h3') + 1) % order.length];
      btn.dataset.audio = next;
      btn.textContent = labels[next];
      applyAudioMode(card, next);
    }}
  }});
}});
</script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Generated HTML report -> {out_html} (S3: {s3_ok}/{total_cells}, Realita H3: {h3_ok}/{total_cells}, Orig H3 DWD: {orig_ok}/{total_cells})")


if __name__ == "__main__":
    main()
