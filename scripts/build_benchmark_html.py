#!/usr/bin/env python3
"""Build single unified interactive HTML report for S3 vs H3 official benchmark results."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "runs" / "official_inputs" / "cases_manifest.json"
BENCH_ROOT = REPO_ROOT / "runs" / "official_benchmark"
RESULTS_JSONL = BENCH_ROOT / "results.jsonl"
OUT_HTML = BENCH_ROOT / "official_benchmark_report.html"

SIZE_ORDER = [
    "288", "288+2x", "384", "384+2x", "480", "480+2x",
    "512", "512+2x", "544", "544+2x", "640", "768",
]


def load_results() -> dict[tuple[str, str, str], dict]:
    out: dict[tuple[str, str, str], dict] = {}
    if not RESULTS_JSONL.is_file():
        return out
    for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            out[(r["model"], r["case_id"], r["size_label"])] = r
        except Exception:
            continue
    return out


def rel_url(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if p.is_absolute():
        try:
            return os.path.relpath(p, BENCH_ROOT).replace("\\", "/")
        except Exception:
            return p.as_uri()
    return path_str.replace("\\", "/")


def main() -> None:
    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else []
    results = load_results()

    # Build summary stats per (model, size)
    summary_rows = []
    for sz in SIZE_ORDER:
        row = {"size": sz}
        for mdl in ("s3", "h3"):
            recs = [r for (m, _, s), r in results.items() if m == mdl and s == sz]
            ok = [r for r in recs if r.get("status") == "ok"]
            err = [r for r in recs if r.get("status") != "ok"]
            if ok:
                stage_keys = (
                    ["text_encode_s", "audio_encode_s", "anchor_encode_s", "backbone_s", "refiner_s", "vae_decode_s", "feedback_s", "nanovsr_s"]
                    if mdl == "s3"
                    else ["condition_encode_s", "text_encode_s", "prefill_s", "denoise_s", "kv_commit_s", "vae_decode_s", "audio_decode_s", "nanovsr_s"]
                )
                avg_stages = {
                    k: round(sum(float(r.get("stages", {}).get(k, 0.0)) for r in ok) / len(ok), 2)
                    for k in stage_keys
                }
                dxgi_vals = [float(r.get("dxgi_peak_gpu_gib", 0.0)) for r in ok if r.get("dxgi_peak_gpu_gib")]
                row[mdl] = {
                    "n_ok": len(ok),
                    "n_err": len(err),
                    "avg_fps": round(sum(r.get("fps", 0.0) for r in ok) / len(ok), 2),
                    "avg_steady_fps": round(sum(r.get("steady_chunk_fps", r.get("fps", 0.0)) for r in ok) / len(ok), 2),
                    "avg_warm_s": round(sum(r.get("warm_s", 0.0) for r in ok) / len(ok), 2),
                    "avg_peak_gpu": round(sum(r.get("peak_gpu_gib", 0.0) for r in ok) / len(ok), 2),
                    "max_peak_gpu": round(max(r.get("peak_gpu_gib", 0.0) for r in ok), 2),
                    "avg_dxgi_gpu": round(sum(dxgi_vals) / len(dxgi_vals), 2) if dxgi_vals else 0.0,
                    "max_dxgi_gpu": round(max(dxgi_vals), 2) if dxgi_vals else 0.0,
                    "avg_stages": avg_stages,
                }
            elif err:
                row[mdl] = {"n_ok": 0, "n_err": len(err), "error": err[0].get("error", "failed")}
            else:
                row[mdl] = None
        summary_rows.append(row)

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "AMD Radeon 8060S (gfx1151, RDNA 3.5, 40 CU, 59.4 TFLOPS FP16/BF16/INT8 WMMA, 29 GiB WDDM cap)",
        "sizes": SIZE_ORDER,
        "summary": summary_rows,
        "cases": [
            {
                "id": c["id"],
                "title": c["title"],
                "group": c["group"],
                "h3_mode": c["h3_mode"],
                "orig_width": c["orig_width"],
                "orig_height": c["orig_height"],
                "ref_img": rel_url(c["reference_image"]),
                "official_mp4": rel_url(c.get("official_mp4", "")),
                "prompt": c["prompt"],
            }
            for c in cases
        ],
        "records": [
            {
                **r,
                "video_rel": rel_url(r.get("video_rel", "")),
                "poster_rel": rel_url(r.get("poster_rel", "")),
            }
            for r in results.values()
        ],
    }

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LocAvatar AMD gfx1151 基准汇总：Vidu-S3 vs SenseNova-Realita H3 (5s × 12尺寸)</title>
<style>
  :root {{
    --bg: #0b0f17; --panel: #131a26; --panel2: #192233; --border: #263248;
    --text: #e6edf7; --muted: #93a4bd; --accent: #38bdf8; --s3: #22c55e; --h3: #a855f7;
    --warn: #f59e0b; --err: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ padding: 20px 28px; background: linear-gradient(135deg, #101829, #19132b); border-bottom: 1px solid var(--border); }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  header .meta {{ color: var(--muted); font-size: 13px; }}
  .container {{ max-width: 1680px; margin: 0 auto; padding: 20px 24px 60px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; margin-bottom: 20px; }}
  h2 {{ margin: 0 0 12px; font-size: 17px; color: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
  th {{ background: var(--panel2); color: var(--muted); font-weight: 600; position: sticky; top: 0; }}
  th:first-child, td:first-child {{ text-align: left; }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.05); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .b-s3 {{ background: rgba(34,197,94,0.16); color: #86efac; }}
  .b-h3 {{ background: rgba(168,85,247,0.18); color: #d8b4fe; }}
  .b-err {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .b-pending {{ background: rgba(148,163,184,0.15); color: #cbd5e1; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 14px; }}
  select, input {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                   border-radius: 8px; padding: 7px 12px; font-size: 13px; }}
  .compare-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 16px; }}
  .vid-card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .vid-card h3 {{ margin: 0 0 6px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; }}
  .vid-row {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 8px; }}
  .vid-box {{ background: #070a10; border-radius: 8px; padding: 6px; border: 1px solid #1f293d; }}
  .vid-box video {{ width: 100%; max-height: 300px; border-radius: 6px; background: #000; }}
  .vid-box .lbl {{ font-size: 12px; font-weight: 600; margin-bottom: 4px; display: flex; justify-content: space-between; }}
  .stages {{ font-size: 11px; color: var(--muted); margin-top: 6px; font-family: Consolas, monospace; white-space: pre-wrap; }}
  .err-box {{ color: #fca5a5; font-size: 11px; padding: 8px; background: rgba(239,68,68,0.1); border-radius: 6px; word-break: break-all; }}
  .pill-bar {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .pill {{ cursor: pointer; padding: 5px 11px; border-radius: 8px; border: 1px solid var(--border);
           background: var(--panel2); color: var(--muted); font-size: 12px; font-weight: 600; }}
  .pill.active {{ background: var(--accent); color: #05121d; border-color: var(--accent); }}
</style>
</head>
<body>
<header>
  <h1>LocAvatar Windows AMD 原生引擎对比评测：Vidu-S3 vs SenseNova-Realita (H3)</h1>
  <div class="meta" id="meta-line"></div>
</header>
<div class="container">
  <div class="card">
    <h2>1. 12 档短边分辨率汇总对比（5秒视频，均值）</h2>
    <div style="overflow-x:auto">
      <table id="summary-table">
        <thead>
          <tr>
            <th>短边规格</th>
            <th>S3 完成</th>
            <th>S3 平均 FPS</th>
            <th>S3 平均生成耗时 (s)</th>
            <th>S3 峰值显存 Avg/Max (GiB)</th>
            <th>H3 完成</th>
            <th>H3 平均 FPS (含首块)</th>
            <th>H3 稳态 Chunk FPS</th>
            <th>H3 平均生成耗时 (s)</th>
            <th>H3 峰值显存 Alloc/DXGI (GiB)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>1b. 12 档尺寸各阶段平均耗时分解（单位：秒）</h2>
    <div style="overflow-x:auto">
      <table id="stage-avg-table">
        <thead>
          <tr>
            <th>短边规格</th>
            <th>S3 Backbone</th>
            <th>S3 Refiner</th>
            <th>S3 VAE</th>
            <th>S3 NanoVSR</th>
            <th>H3 Cond</th>
            <th>H3 Prefill</th>
            <th>H3 Denoise</th>
            <th>H3 KV</th>
            <th>H3 VAE</th>
            <th>H3 Audio</th>
            <th>H3 NanoVSR</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>2. 全用例各阶段耗时与显存明细</h2>
    <div class="controls">
      <label>模型:
        <select id="filter-model">
          <option value="all">全部 (S3 + H3)</option>
          <option value="s3">仅 Vidu-S3</option>
          <option value="h3">仅 SenseNova-Realita H3</option>
        </select>
      </label>
      <label>用例:
        <select id="filter-case"><option value="all">全部用例</option></select>
      </label>
      <label>短边尺寸:
        <select id="filter-size"><option value="all">全部 12 档尺寸</option></select>
      </label>
    </div>
    <div style="overflow-x:auto; max-height: 460px;">
      <table id="detail-table">
        <thead>
          <tr>
            <th>用例</th>
            <th>模型</th>
            <th>规格</th>
            <th>输出分辨率</th>
            <th>状态</th>
            <th>FPS</th>
            <th>总耗时 (s)</th>
            <th>峰值显存 (GiB)</th>
            <th>阶段耗时明细</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>3. 同屏画质与口型视频对照（S3 vs H3 vs 官方参考）</h2>
    <div class="controls">
      <span>选择短边尺寸：</span>
      <div class="pill-bar" id="size-pills"></div>
    </div>
    <div class="compare-grid" id="compare-grid"></div>
  </div>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};

document.getElementById("meta-line").textContent =
  `硬件: ${{DATA.hardware}} | 更新时间: ${{DATA.generated_at}} | 用例数: ${{DATA.cases.length}} | 已记录条目: ${{DATA.records.length}}`;

// 1. Summary table
const sumBody = document.querySelector("#summary-table tbody");
for (const r of DATA.summary) {{
  const tr = document.createElement("tr");
  const fmtS3 = r.s3 ? [
    `<span class="badge b-s3">${{r.s3.n_ok}} OK${{r.s3.n_err ? ' / ' + r.s3.n_err + ' ERR' : ''}}</span>`,
    r.s3.n_ok ? r.s3.avg_fps.toFixed(2) : "-",
    r.s3.n_ok ? r.s3.avg_warm_s.toFixed(2) : "-",
    r.s3.n_ok ? `${{r.s3.avg_peak_gpu.toFixed(2)}} / ${{r.s3.max_peak_gpu.toFixed(2)}}` : "-",
  ] : [`<span class="badge b-pending">待测</span>`, "-", "-", "-"];
  const fmtH3 = r.h3 ? [
    `<span class="badge b-h3">${{r.h3.n_ok}} OK${{r.h3.n_err ? ' / ' + r.h3.n_err + ' ERR' : ''}}</span>`,
    r.h3.n_ok ? r.h3.avg_fps.toFixed(2) : "-",
    r.h3.n_ok ? r.h3.avg_steady_fps.toFixed(2) : "-",
    r.h3.n_ok ? r.h3.avg_warm_s.toFixed(2) : "-",
    r.h3.n_ok ? `${{r.h3.avg_peak_gpu.toFixed(2)}} / ${{r.h3.avg_dxgi_gpu ? r.h3.avg_dxgi_gpu.toFixed(2) : "-"}}` : "-",
  ] : [`<span class="badge b-pending">待测</span>`, "-", "-", "-", "-"];
  tr.innerHTML = `<td><strong>${{r.size}}</strong></td>` + fmtS3.map(x => `<td>${{x}}</td>`).join("") + fmtH3.map(x => `<td>${{x}}</td>`).join("");
  sumBody.appendChild(tr);

  const stTr = document.createElement("tr");
  const s3s = r.s3 && r.s3.avg_stages ? r.s3.avg_stages : null;
  const h3s = r.h3 && r.h3.avg_stages ? r.h3.avg_stages : null;
  const f = (obj, k) => obj ? (obj[k] || 0).toFixed(2) : "-";
  stTr.innerHTML = `
    <td><strong>${{r.size}}</strong></td>
    <td>${{f(s3s, "backbone_s")}}</td><td>${{f(s3s, "refiner_s")}}</td><td>${{f(s3s, "vae_decode_s")}}</td><td>${{f(s3s, "nanovsr_s")}}</td>
    <td>${{f(h3s, "condition_encode_s")}}</td><td>${{f(h3s, "prefill_s")}}</td><td>${{f(h3s, "denoise_s")}}</td><td>${{f(h3s, "kv_commit_s")}}</td><td>${{f(h3s, "vae_decode_s")}}</td><td>${{f(h3s, "audio_decode_s")}}</td><td>${{f(h3s, "nanovsr_s")}}</td>
  `;
  document.querySelector("#stage-avg-table tbody").appendChild(stTr);
}}

// Filters
const caseSel = document.getElementById("filter-case");
for (const c of DATA.cases) {{
  const opt = document.createElement("option");
  opt.value = c.id; opt.textContent = `${{c.id}} — ${{c.title}}`;
  caseSel.appendChild(opt);
}}
const sizeSel = document.getElementById("filter-size");
for (const s of DATA.sizes) {{
  const opt = document.createElement("option");
  opt.value = s; opt.textContent = s;
  sizeSel.appendChild(opt);
}}

function fmtStages(r) {{
  if (r.status !== "ok") return r.error || "failed";
  const st = r.stages || {{}};
  if (r.model === "s3") {{
    return `text=${{st.text_encode_s||0}}s aud=${{st.audio_encode_s||0}}s anc=${{st.anchor_encode_s||0}}s bb=${{st.backbone_s||0}}s ref=${{st.refiner_s||0}}s vae=${{st.vae_decode_s||0}}s vsr=${{st.nanovsr_s||0}}s`;
  }} else {{
    return `cond=${{st.condition_encode_s||0}}s qwen=${{st.text_encode_s||0}}s pref=${{st.prefill_s||0}}s den=${{st.denoise_s||0}}s kv=${{st.kv_commit_s||0}}s vae=${{st.vae_decode_s||0}}s aud=${{st.audio_decode_s||0}}s vsr=${{st.nanovsr_s||0}}s`;
  }}
}}

function renderDetailTable() {{
  const fm = document.getElementById("filter-model").value;
  const fc = caseSel.value;
  const fs = sizeSel.value;
  const body = document.querySelector("#detail-table tbody");
  body.innerHTML = "";
  const idxMap = new Map(DATA.sizes.map((s, i) => [s, i]));
  const rows = DATA.records.filter(r =>
    (fm === "all" || r.model === fm) &&
    (fc === "all" || r.case_id === fc) &&
    (fs === "all" || r.size_label === fs)
  ).sort((a, b) => a.case_id.localeCompare(b.case_id) || (idxMap.get(a.size_label) - idxMap.get(b.size_label)) || a.model.localeCompare(b.model));

  for (const r of rows) {{
    const tr = document.createElement("tr");
    const mBadge = r.model === "s3" ? `<span class="badge b-s3">S3</span>` : `<span class="badge b-h3">H3</span>`;
    const stBadge = r.status === "ok" ? `<span class="badge b-s3">OK</span>` : `<span class="badge b-err">ERR</span>`;
    const gpuStr = r.status === "ok" ? (r.dxgi_peak_gpu_gib ? `${{r.peak_gpu_gib}} (DXGI ${{r.dxgi_peak_gpu_gib}})` : `${{r.peak_gpu_gib}}`) : "-";
    tr.innerHTML = `
      <td>${{r.case_id}}</td>
      <td>${{mBadge}}</td>
      <td>${{r.size_label}}</td>
      <td>${{r.out_width || "-"}}×${{r.out_height || "-"}}</td>
      <td>${{stBadge}}</td>
      <td>${{r.status === "ok" ? (r.fps || 0).toFixed(2) : "-"}}</td>
      <td>${{r.status === "ok" ? (r.warm_s || r.wall_s || 0).toFixed(2) : "-"}}</td>
      <td>${{gpuStr}}</td>
      <td style="text-align:left; font-family:Consolas,monospace; font-size:11px; white-space:normal; max-width:520px">${{fmtStages(r)}}</td>
    `;
    body.appendChild(tr);
  }}
}}

document.getElementById("filter-model").onchange = renderDetailTable;
caseSel.onchange = renderDetailTable;
sizeSel.onchange = renderDetailTable;
renderDetailTable();

// 3. Video compare grid
let activeSize = "288+2x";
const recByKey = new Map(DATA.records.map(r => [`${{r.model}}|${{r.case_id}}|${{r.size_label}}`, r]));
const pills = document.getElementById("size-pills");
for (const sz of DATA.sizes) {{
  const el = document.createElement("div");
  el.className = "pill" + (sz === activeSize ? " active" : "");
  el.textContent = sz;
  el.onclick = () => {{
    activeSize = sz;
    document.querySelectorAll(".pill").forEach(p => p.classList.toggle("active", p.textContent === sz));
    renderCompare();
  }};
  pills.appendChild(el);
}}

function vidBoxHtml(title, badgeCls, rec) {{
  if (!rec) return `<div class="vid-box"><div class="lbl"><span>${{title}}</span><span class="badge b-pending">未运行</span></div></div>`;
  if (rec.status !== "ok") return `<div class="vid-box"><div class="lbl"><span>${{title}}</span><span class="badge b-err">失败</span></div><div class="err-box">${{rec.error || "error"}}</div></div>`;
  return `<div class="vid-box">
    <div class="lbl"><span>${{title}} (${{rec.out_width}}×${{rec.out_height}})</span><span class="badge ${{badgeCls}}">${{rec.fps}} FPS · ${{rec.peak_gpu_gib}} GiB</span></div>
    <video controls preload="none" poster="${{rec.poster_rel}}" src="${{rec.video_rel}}"></video>
    <div class="stages">${{fmtStages(rec)}}</div>
  </div>`;
}}

function refBoxHtml(c) {{
  if (c.official_mp4) {{
    return `<div class="vid-box">
      <div class="lbl"><span>官方参考视频</span><span class="badge b-pending">${{c.h3_mode}}</span></div>
      <video controls preload="none" poster="${{c.ref_img}}" src="${{c.official_mp4}}"></video>
      <div class="stages">原图 ${{c.orig_width}}×${{c.orig_height}}</div>
    </div>`;
  }}
  return `<div class="vid-box">
    <div class="lbl"><span>参考首帧</span><span class="badge b-pending">${{c.h3_mode}}</span></div>
    <img src="${{c.ref_img}}" style="width:100%;max-height:300px;object-fit:contain;border-radius:6px;background:#000" />
    <div class="stages">原图 ${{c.orig_width}}×${{c.orig_height}}</div>
  </div>`;
}}

function renderCompare() {{
  const grid = document.getElementById("compare-grid");
  grid.innerHTML = "";
  for (const c of DATA.cases) {{
    const rS3 = recByKey.get(`s3|${{c.id}}|${{activeSize}}`);
    const rH3 = recByKey.get(`h3|${{c.id}}|${{activeSize}}`);
    const card = document.createElement("div");
    card.className = "vid-card";
    card.innerHTML = `
      <h3><span>${{c.id}} · ${{c.title}}</span><span style="color:var(--muted);font-size:12px">${{c.orig_width}}×${{c.orig_height}} · ${{c.group}}</span></h3>
      <div class="vid-row">
        ${{refBoxHtml(c)}}
        ${{vidBoxHtml("Vidu-S3", "b-s3", rS3)}}
        ${{vidBoxHtml("Realita H3", "b-h3", rH3)}}
      </div>
    `;
    grid.appendChild(card);
  }}
}}
renderCompare();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote HTML report -> {OUT_HTML} ({len(results)} records)", flush=True)


if __name__ == "__main__":
    main()
