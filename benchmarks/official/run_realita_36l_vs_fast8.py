#!/usr/bin/env python3
"""Compare SenseNova-Realita H3 across Video VAEs: FAST8 (8L) vs Sol-H3-VAE (24L non-causal FP8+Sage)
vs Full 36L (FP8+Sage) (alongside Official & Vidu S3) on 6 flagship official cases x 384 / 480 / 512.

Portable across RTX 4090 (SM89, 24 GiB) and RTX 5090 (SM120, 32 GiB).
Reuses disk Qwen3-VL condition cache (`official_v4_{cid}_px{ref_max_px}`) for identical A/B inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from _bench_common import (
    H3_SCRIPTS_DIR,
    NvmlSampler,
    build_cuda_env,
    default_benchmark_dir,
    default_h3_models,
    detect_gpu_info,
    find_repo_binary,
    h3_stream_vram_budget,
    sha256_file,
)

if str(H3_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS_DIR))

from h3_bundle import resolve_bundle
from h3_references import prepare as prepare_refs
from h3_tokenizer import configure as configure_tokenizer

CASES_6 = [
    "30_refa2v",
    "25_refa2va",
    "05_refa2va",
    "10_refa2va",
    "vidu_s3_zh_group",
    "vidu_s3_en_01",
]
SIZES_3 = ["384", "480", "512"]
GEN_FRAMES = 124
DELIVER_FRAMES = 120


def prepare_driving_audio_pcm(driving_audio: Path, out: Path, frames: int) -> Path:
    samples = (math.ceil(frames / 24.0 * 32000.0) + 799) // 800 * 800
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(driving_audio), "-t", str(frames / 24.0),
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


def eval_sharpness(mp4_path: Path) -> tuple[float, float]:
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(mp4_path),
    ], text=True))["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", "2.0", "-i", str(mp4_path),
        "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).astype(np.float32)
    g = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    return float(np.var(lap)), float(np.mean(gx * gx + gy * gy))


class H3DaemonClient:
    def __init__(self, binary: Path):
        env = build_cuda_env({"H3_INT8_WEIGHT_CACHE": "0"})
        self.proc = subprocess.Popen(
            [str(binary), "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )

    def run_request(self, req_path: Path) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"cmd": "run_request", "request_path": str(req_path)}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"daemon exited rc={self.proc.wait()}")
            s = line.strip()
            if not s.startswith("{"):
                continue
            compact = s.replace(" ", "")
            if '"event":"error"' in compact or '"status":"failed"' in compact:
                raise RuntimeError(s)
            if '"event":"done"' in compact or '"status":"streaming_complete"' in compact:
                return json.loads(s)

    def stop(self):
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
                self.proc.wait()


def generate_html(bench_dir: Path, cases_map: dict, size_table: dict, gpu_info: dict, html_only_label: str = "") -> None:
    out_36l = bench_dir / "outputs" / "h3_36l"
    out_24l = bench_dir / "outputs" / "h3_sol24"
    out_html = bench_dir / "realita_36l_vs_fast8.html"
    cols = [
        {"id": "fast8", "label": "Realita H3 + FAST8 (8L, CAS 0.42)", "badge": "fast8"},
        {"id": "sol24", "label": "Realita H3 + Sol-H3 (24L 非因果 FP8+Sage, CAS 0.25)", "badge": "sol24"},
        {"id": "full36", "label": "Realita H3 + Full 36L (FP8+Sage, CAS 0.28)", "badge": "full36"},
        {"id": "s3", "label": "Vidu S3 对照 (LightVAE)", "badge": "s3"},
    ]

    def load_rec(col_id: str, cid: str, sz: str) -> dict | None:
        if col_id == "fast8":
            jp = bench_dir / "outputs" / "h3" / cid / f"{sz}.json"
        elif col_id == "sol24":
            jp = out_24l / cid / f"{sz}.json"
        elif col_id == "full36":
            jp = out_36l / cid / f"{sz}.json"
        else:
            jp = bench_dir / "outputs" / "s3" / cid / f"{sz}.json"
        mp4 = jp.with_suffix(".mp4")
        if not (jp.is_file() and mp4.is_file()):
            return None
        d = json.loads(jp.read_text(encoding="utf-8"))
        if d.get("status") != "passed":
            return None
        d["_rel_mp4"] = f"{mp4.relative_to(bench_dir)}?v={int(mp4.stat().st_mtime)}"
        if "laplacian_var" not in d:
            lap, ten = eval_sharpness(mp4)
            d["laplacian_var"] = lap
            d["tenengrad"] = ten
        return d

    data = {(col["id"], cid, sz): load_rec(col["id"], cid, sz) for col in cols for cid in CASES_6 for sz in SIZES_3}

    summary_rows = []
    for sz in SIZES_3:
        for col in cols:
            recs = [data[(col["id"], cid, sz)] for cid in CASES_6 if data[(col["id"], cid, sz)] is not None]
            if not recs:
                summary_rows.append(
                    f"<tr><td><b>{sz}</b></td><td><span class='badge {col['badge']}'>{html.escape(col['label'])}</span></td>"
                    f"<td colspan='7' class='muted'>待测 (0/{len(CASES_6)})</td></tr>"
                )
                continue
            avg_s = statistics.mean(r["generation_seconds"] for r in recs)
            avg_fps = statistics.mean(r["generation_fps"] for r in recs)
            steady = statistics.mean(r.get("steady_chunk_fps", r["generation_fps"]) for r in recs)
            if col["id"] == "s3":
                dit_s = statistics.mean(r["stage_timings_s"]["backbone"] + r["stage_timings_s"]["refiner_dit"] for r in recs)
                vae_s = statistics.mean(r["stage_timings_s"]["lightvae_decode"] for r in recs)
                drain_s = 0.0
            else:
                dit_s = statistics.mean(r["stage_timings_s"]["dit_denoise"] for r in recs)
                vae_s = statistics.mean(r["stage_timings_s"]["video_vae"] for r in recs)
                drain_s = statistics.mean(r["stage_timings_s"].get("vae_drain", 0.0) for r in recs)
            vram_g = statistics.mean(r["vram_mib"]["run_peak"] for r in recs) / 1024
            max_vram_g = max(r["vram_mib"]["run_peak"] for r in recs) / 1024
            lap = statistics.mean(r["laplacian_var"] for r in recs)
            ten = statistics.mean(r["tenengrad"] for r in recs)
            cls = "ok-rt" if steady >= 24.0 else "warn-rt"
            summary_rows.append(
                f"<tr><td><b>{sz}</b></td><td><span class='badge {col['badge']}'>{html.escape(col['label'])}</span></td>"
                f"<td class='num'>{avg_s:.2f}s</td><td class='num {cls}'><b>{avg_fps:.2f} fps</b> (稳态 {steady:.2f})</td>"
                f"<td class='num'>{dit_s:.2f}s</td><td class='num'>{vae_s:.2f}s</td><td class='num'>{drain_s:.2f}s</td>"
                f"<td class='num'>{vram_g:.2f} / {max_vram_g:.2f} GiB</td><td class='num'>{lap:.1f} / {ten:.0f}</td></tr>"
            )

    sections = []
    for idx, cid in enumerate(CASES_6, 1):
        c = cases_map[cid]
        rel_img = str(Path(c["image"]).relative_to(bench_dir))
        rel_off = str(Path(c["official_5s"]).relative_to(bench_dir)) if c.get("official_5s") else ""
        sz_blocks = []
        for sz in SIZES_3:
            w, h = size_table[cid][sz]
            cards = []
            for col in cols:
                r = data[(col["id"], cid, sz)]
                if r is None:
                    cards.append(
                        f"<div class='eng' data-eng='{col['id']}'><div class='hdr'>"
                        f"<span class='badge {col['badge']}'>{html.escape(col['label'])}</span>"
                        f"<span class='muted'>待运行</span></div></div>"
                    )
                    continue
                fps = r["generation_fps"]
                st_fps = r.get("steady_chunk_fps", fps)
                cls = "ok-rt" if st_fps >= 24.0 else "warn-rt"
                vram = r["vram_mib"]["run_peak"] / 1024
                if col["id"] == "s3":
                    detail = f"bb={r['stage_timings_s']['backbone']:.2f}s ref={r['stage_timings_s']['refiner_dit']:.2f}s vae={r['stage_timings_s']['lightvae_decode']:.2f}s"
                else:
                    detail = f"dit={r['stage_timings_s']['dit_denoise']:.2f}s vae={r['stage_timings_s']['video_vae']:.2f}s drain={r['stage_timings_s'].get('vae_drain', 0):.2f}s"
                cards.append(f"""
                <div class="eng" data-eng="{col['id']}">
                  <div class="hdr"><span class="badge {col['badge']}">{html.escape(col['label'])}</span><span class="{cls} fps">{fps:.2f} fps</span></div>
                  <video controls preload="none" playsinline src="{html.escape(r['_rel_mp4'])}"></video>
                  <div class="meta">耗时: <b>{r['generation_seconds']:.2f}s</b> (稳态 {st_fps:.2f} fps) · 显存: <b>{vram:.2f} GiB</b><br>清晰度 Lap: <b>{r['laplacian_var']:.1f}</b> · Ten: <b>{r['tenengrad']:.0f}</b><br><span class="muted">{detail}</span></div>
                </div>""")
            sz_blocks.append(f"""
            <div class="sz-block">
              <div class="sz-hdr">
                <span><b>#{idx} {cid}</b> · 短边 <b>{sz}</b> ({w}×{h})</span>
                <div class="ctrls">
                  <button type="button" class="sbtn" data-act="toggle">▶ 同步播放本档全部</button>
                  <button type="button" class="sbtn" data-act="restart">↺ 重头</button>
                  <button type="button" class="sbtn" data-act="audio" data-audio="full36">🔊 音频:36L</button>
                </div>
              </div>
              <div class="grid">{''.join(cards)}</div>
            </div>""")
        off_box = (
            f"<div><div class='muted'>官方参考成片 (前 5s)</div><video controls preload='none' playsinline src='{html.escape(rel_off)}'></video></div>"
            if rel_off else ""
        )
        sections.append(f"""
        <section class="case" id="case-{cid}">
          <h2>#{idx} · {html.escape(cid)} — {html.escape(c['title'])}</h2>
          <div class="ref-row">
            <div><div class="muted">输入参考图</div><img src="{html.escape(rel_img)}" /></div>
            {off_box}
          </div>
          {''.join(sz_blocks)}
        </section>""")

    gpu_label = html_only_label or f"{gpu_info['name']} ({gpu_info['vram_gib']:.0f} GB, {gpu_info['sm']})"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nav = "".join(f"<a href='#case-{cid}'>{cid}</a>" for cid in CASES_6)
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SenseNova-Realita H3：Full 36L VAE vs FAST8 VAE 性能与画质对比 ({html.escape(gpu_label)})</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#e6edf3;--mu:#8b949e;--ok:#3fb950;--wn:#d29922;}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;line-height:1.5}}
header{{padding:22px 26px;border-bottom:1px solid var(--bd);background:linear-gradient(135deg,#101726,#161b22)}} header h1{{margin:0 0 6px;font-size:22px}}
main{{max-width:1860px;margin:0 auto;padding:20px}} .card,.case{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px;margin-bottom:20px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:7px 9px;border-bottom:1px solid var(--bd);text-align:left;white-space:nowrap}}
th{{background:#121720;color:var(--mu)}} .num{{text-align:right;font-variant-numeric:tabular-nums}} .ok-rt{{color:var(--ok)}} .warn-rt{{color:var(--wn)}} .muted{{color:var(--mu);font-size:12px}}
.nav{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}} .nav a{{color:#79c0ff;text-decoration:none;font-size:12px;background:var(--card);border:1px solid var(--bd);padding:4px 10px;border-radius:999px}}
.ref-row{{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:14px}} .ref-row img,.ref-row video{{max-height:220px;border-radius:6px;background:#000}}
.sz-block{{background:#0d1117;border:1px solid var(--bd);border-radius:8px;padding:12px;margin-bottom:14px}}
.sz-hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px}}
.sbtn{{background:#21262d;color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer}}
.sbtn:hover{{border-color:#79c0ff}} .sbtn.playing{{background:#1f6feb;border-color:#388bfd}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} @media(max-width:1100px){{.grid{{grid-template-columns:repeat(2,1fr)}}}} @media(max-width:700px){{.grid{{grid-template-columns:1fr}}}}
.eng{{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px}} .hdr{{display:flex;justify-content:space-between;gap:6px;margin-bottom:6px;align-items:center}}
.badge{{font-size:11px;font-weight:700;padding:2px 7px;border-radius:4px;color:#fff}}
.badge.fast8{{background:#a371f7}} .badge.sol24{{background:#e3b341;color:#0d1117}} .badge.full36{{background:#2ea043}} .badge.s3{{background:#388bfd}}
.fps{{font-family:monospace;font-weight:700;font-size:12px}} .eng video{{width:100%;max-height:320px;background:#000;border-radius:6px}} .meta{{font-size:12px;margin-top:6px}}
</style></head><body>
<header>
  <h1>SenseNova-Realita H3：FAST8 (8L) vs Sol-H3 (24L) vs Full 36L Video VAE 性能与画质对比</h1>
  <div class="muted">测试机器：{html.escape(gpu_label)} · 严格单变量 A/B（同一 NVFP4 DiT、同一 4-bit Qwen3-VL 条件缓存、同一 seed、同一 5s 驱动音频，仅切换 Video VAE）· 附 Vidu S3 参照 · 更新时间：{now_str} · <a href="report.html" style="color:#79c0ff">18组全量报告</a></div>
</header>
<main>
  <div class="card"><h2>6 组官方用例 × 384 / 480 / 512 汇总均值</h2>
    <div style="overflow-x:auto"><table>
      <thead><tr><th>短边</th><th>方案</th><th class="num">5s 总生成耗时</th><th class="num">FPS (含稳态)</th><th class="num">DiT 耗时</th><th class="num">VAE 耗时</th><th class="num">VAE 尾阻塞</th><th class="num">峰值显存 (均/最大)</th><th class="num">清晰度 Lap / Ten</th></tr></thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table></div>
  </div>
  <div class="nav">{nav}</div>
  {''.join(sections)}
</main>
<script>
document.querySelectorAll('.sz-block').forEach(b=>{{
  const vids=()=>Array.from(b.querySelectorAll('.grid video'));
  const applyAud=(m)=>{{
    b.querySelectorAll('.eng').forEach(e=>{{
      const v=e.querySelector('video'); if(v) v.muted=(m==='mute' || e.dataset.eng!==m);
    }});
  }};
  let syncing=false;
  vids().forEach(v=>{{
    v.addEventListener('seeked',()=>{{
      if(syncing) return; syncing=true;
      const t=v.currentTime;
      vids().forEach(o=>{{ if(o!==v && Math.abs(o.currentTime-t)>0.08) try{{o.currentTime=t;}}catch(_){{}} }});
      setTimeout(()=>{{syncing=false;}},80);
    }});
    v.addEventListener('ended',()=>{{
      if(vids().every(x=>x.paused||x.ended)){{
        const tgl=b.querySelector('[data-act="toggle"]');
        if(tgl){{tgl.textContent='▶ 同步播放本档全部'; tgl.classList.remove('playing');}}
      }}
    }});
  }});
  b.addEventListener('click',async ev=>{{
    const btn=ev.target.closest('.sbtn'); if(!btn) return;
    const vs=vids(); if(!vs.length) return;
    const ab=b.querySelector('[data-act="audio"]');
    const mode=ab?ab.dataset.audio:'full36';
    if(btn.dataset.act==='toggle'){{
      const playing=vs.some(v=>!v.paused&&!v.ended);
      if(playing){{ vs.forEach(v=>v.pause()); btn.textContent='▶ 同步播放本档全部'; btn.classList.remove('playing'); }}
      else{{ applyAud(mode); const t=Math.min(...vs.map(v=>v.ended?0:v.currentTime)); vs.forEach(v=>{{try{{v.currentTime=t;}}catch(_){{}}}}); await Promise.all(vs.map(v=>v.play().catch(()=>{{}}))); btn.textContent='⏸ 暂停同步'; btn.classList.add('playing'); }}
    }} else if(btn.dataset.act==='restart'){{
      applyAud(mode); vs.forEach(v=>{{v.currentTime=0;}}); await Promise.all(vs.map(v=>v.play().catch(()=>{{}})));
      const tgl=b.querySelector('[data-act="toggle"]'); if(tgl){{tgl.textContent='⏸ 暂停同步'; tgl.classList.add('playing');}}
    }} else if(btn.dataset.act==='audio'){{
      const order=['sol24','full36','fast8','s3','mute'];
      const lbls={{sol24:'🔊 音频:24L',full36:'🔊 音频:36L',fast8:'🔊 音频:FAST8',s3:'🔊 音频:S3',mute:'🔇 静音'}};
      const nxt=order[(order.indexOf(mode)+1)%order.length];
      btn.dataset.audio=nxt; btn.textContent=lbls[nxt]; applyAud(nxt);
    }}
  }});
}});
</script></body></html>"""
    out_html.write_text(page, encoding="utf-8")
    print(f"Generated 36L vs FAST8 HTML -> {out_html}", flush=True)


def run_vae_pass(
    bench_dir: Path,
    h3_models: Path,
    daemon_bin: Path,
    variant: str,
    vae_kind: str,
    cases_map: dict,
    size_table: dict,
    gpu_info: dict,
    force: bool,
) -> None:
    from tokenizers import Tokenizer

    bundle = resolve_bundle(h3_models, variant=variant, vae=vae_kind)
    math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))
    tag = "24L" if vae_kind == "sol24" else "36L"
    out_dir = bench_dir / "outputs" / ("h3_sol24" if vae_kind == "sol24" else "h3_36l")
    raw_root = bench_dir / ("scratch_h3_sol24" if vae_kind == "sol24" else "scratch_h3_36l")
    cond_cache = bench_dir / "h3_cond_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    cond_cache.mkdir(parents=True, exist_ok=True)

    print(
        f"[{tag}] A/B on {gpu_info['name']} ({gpu_info['sm']}) | "
        f"DiT={bundle.dit.name} ({math_mode}) | VAE={bundle.video_vae.name} | TE={bundle.text_encoder.name}",
        flush=True,
    )
    nvml = NvmlSampler(0)
    daemon = H3DaemonClient(daemon_bin)
    warmup_done = False

    total = len(CASES_6) * len(SIZES_3)
    done_idx = 0
    for cid in CASES_6:
        c = cases_map[cid]
        prep_dir = raw_root / "_prep" / cid
        prep_dir.mkdir(parents=True, exist_ok=True)
        drv_pcm = prepare_driving_audio_pcm(Path(c["driving_audio"]), prep_dir, GEN_FRAMES)
        ref_by_px: dict[int, dict] = {}

        for sz in SIZES_3:
            done_idx += 1
            short_side = int(sz)
            w, h = size_table[cid][sz]
            out_mp4 = out_dir / cid / f"{sz}.mp4"
            out_json = out_mp4.with_suffix(".json")
            if not force and out_mp4.is_file() and out_json.is_file() and out_mp4.stat().st_size > 10000:
                print(f"[SKIP {tag} {done_idx}/{total}] {cid} {sz}", flush=True)
                continue

            ref_max_px = 262144 if short_side <= 384 else 458752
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
                ra.schedule = "euler"
                ra.prompt = c["h3_prompt"].strip()
                ra.ic = False
                tier_dir = prep_dir / f"px_{ref_max_px}"
                tier_dir.mkdir(parents=True, exist_ok=True)
                tpl: dict = {}
                prepare_refs(ra, tier_dir, tok, tpl, {}, sha256_file)
                if "tokens" not in tpl:
                    ids = tok.encode(c["h3_prompt"].strip(), add_special_tokens=False).ids
                    tpl["tokens"] = ids
                    tpl["text_tags"] = [1] * len(ids)
                ref_by_px[ref_max_px] = tpl

            raw_dir = raw_root / cid / sz
            raw_dir.mkdir(parents=True, exist_ok=True)
            budget = h3_stream_vram_budget(short_side, w, h, nvml.total_mib)
            if nvml.total_mib < 28000:
                if short_side >= 512:
                    dit_cache = min(budget["dit_weight_cache_mib"], 6144)
                    dit_reserve = max(budget["dit_weight_cache_reserve_mib"], 8192)
                else:
                    dit_cache = min(budget["dit_weight_cache_mib"], 8192)
                    dit_reserve = max(budget["dit_weight_cache_reserve_mib"], 7168)
            else:
                dit_cache = min(budget["dit_weight_cache_mib"], 12288)
                dit_reserve = max(budget["dit_weight_cache_reserve_mib"], 5632)
            prompt_sig = hashlib.sha1(c["h3_prompt"].strip().encode("utf-8")).hexdigest()[:6]
            case_seed = int(c.get("h3_seed", 42))
            req = {
                "prompt": c["h3_prompt"].strip(),
                "width": w,
                "height": h,
                "frames": GEN_FRAMES,
                "fps": 24,
                "steps": 4,
                "seed": case_seed,
                "schedule": "euler",
                "sampler": "renoise",
                "video_shift": 5.0,
                "audio_shift": 3.0,
                "pi_max_raw_t": 1.0,
                "pi_final_step_size_scale": 0.5,
                "math_mode": math_mode,
                "attention_backend": "sage-int8",
                "qwen_weight_loading": "mmap",
                "video_vae_tile_size": 16,
                "reuse_last_step_kv": (short_side >= 480),
                "sink_chunk_num": (0 if short_side >= 480 else 1),
                "async_vae": True,
                "dit_weight_cache_mib": dit_cache,
                "dit_weight_cache_reserve_mib": dit_reserve,
                "force_vae": True,
                "driving_audio": True,
                "source_audio_pcm": str(drv_pcm),
                "session_cache_key": f"official_v4_{cid}_px{ref_max_px}_{prompt_sig}",
                "condition_cache_dir": str(cond_cache.resolve()),
                "output_dir": str(raw_dir.resolve()),
                "models": bundle.to_engine_models_dict(include_audio_vae=True),
            }
            req.update(ref_by_px[ref_max_px])
            raw_segs = c.get("h3_motion_segments") or []
            if raw_segs:
                tok_segs = []
                for seg in raw_segs:
                    mt = re.sub(r"<Image (\d+)>", r"<Picture \1>", (seg.get("motion_text") or "").strip())
                    if mt:
                        tok_segs.append({
                            "end_frame": int(seg.get("end_frame", 999999)),
                            "motion_prompt": mt,
                            "tokens": tok.encode(mt, add_special_tokens=False).ids,
                        })
                if tok_segs:
                    req["motion_segments"] = tok_segs
                    req["motion_prompt"] = tok_segs[0]["motion_prompt"]
                    req["motion_tokens"] = tok_segs[0]["tokens"]
            else:
                mp = re.sub(r"<Image (\d+)>", r"<Picture \1>", (c.get("h3_motion_prompt") or "").strip())
                if mp:
                    req["motion_prompt"] = mp
                    req["motion_tokens"] = tok.encode(mp, add_special_tokens=False).ids

            req_path = raw_dir / "request.json"
            req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            if not warmup_done:
                warmup_done = True
                w_req = dict(req, width=288, height=512, frames=39, skip_disk_rgb=True)
                w_dir = raw_root / "_warmup"
                w_dir.mkdir(parents=True, exist_ok=True)
                w_req["output_dir"] = str(w_dir.resolve())
                w_path = w_dir / "request.json"
                w_path.write_text(json.dumps(w_req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                _ = daemon.run_request(w_path)

            try:
                with nvml.sample_peak() as pk:
                    res = daemon.run_request(req_path)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    req["dit_weight_cache_mib"] = max(1024, int(req["dit_weight_cache_mib"]) // 2)
                    req["dit_weight_cache_reserve_mib"] = int(req["dit_weight_cache_reserve_mib"]) + 2048
                    req["async_vae"] = False
                    req_path.write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"  [OOM-retry] {cid} {sz}: cache={req['dit_weight_cache_mib']} reserve={req['dit_weight_cache_reserve_mib']} async_vae=False",
                        flush=True,
                    )
                    with nvml.sample_peak() as pk:
                        res = daemon.run_request(req_path)
                else:
                    raise
            peak_mib = pk.peak_mib

            chunks = res.get("chunk_reports") or []
            dit_s = sum(ch.get("denoise_s", 0.0) + ch.get("kv_commit_s", 0.0) for ch in chunks)
            vae_s = res.get("vae_decode_s", sum(ch.get("decode_s", 0.0) for ch in chunks))
            vae_drain_s = res.get("vae_drain_s", 0.0)
            stream_loop_s = res.get("stream_loop_s", 0.0)
            prefill_s = res.get("prefill_s", 0.0)
            gen_s = (prefill_s + stream_loop_s) if stream_loop_s > 0 else (prefill_s + dit_s + vae_s)
            fps = GEN_FRAMES / max(gen_s, 1e-6)

            raw_rgb = raw_dir / "video.rgb"
            mux_s = mux_mp4(raw_rgb, Path(c["driving_audio"]), w, h, out_mp4)
            raw_rgb.unlink(missing_ok=True)
            lap, ten = eval_sharpness(out_mp4)

            rep = {
                "status": "passed",
                "gpu_name": gpu_info["name"],
                "gpu_sm": gpu_info["sm"],
                "engine": f"realita-h3-{vae_kind}",
                "vae": "sol-24L-fp8-sage" if vae_kind == "sol24" else "full-36L-fp8-sage",
                "cas_strength": 0.25 if vae_kind == "sol24" else 0.28,
                "case_id": cid,
                "size_label": sz,
                "output_size": [w, h],
                "frames": DELIVER_FRAMES,
                "generated_frames": GEN_FRAMES,
                "session_cache_hit": bool(res.get("session_cache_hit", False)),
                "steady_chunk_fps": float(res.get("steady_chunk_fps", 0.0)),
                "generation_seconds": gen_s,
                "generation_fps": fps,
                "ttff_s": float(res.get("ttff_s", 0.0)),
                "stage_timings_s": {
                    "prefill": prefill_s,
                    "dit_denoise": dit_s,
                    "video_vae": vae_s,
                    "vae_drain": vae_drain_s,
                    "mux": mux_s,
                },
                "vram_mib": {
                    "run_peak": peak_mib,
                    "gpu_total": nvml.total_mib,
                },
                "laplacian_var": lap,
                "tenengrad": ten,
            }
            out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                f"[{tag} {done_idx:2d}/{total}] {cid:<18s} {sz} ({w}x{h}) | "
                f"gen={gen_s:5.2f}s ({fps:5.2f} fps, steady={rep['steady_chunk_fps']:5.2f}) | "
                f"dit={dit_s:4.2f}s vae={vae_s:4.2f}s drain={vae_drain_s:4.2f}s | "
                f"vram={peak_mib/1024:5.2f}G lap={lap:6.1f} ten={ten:5.0f} hit={rep['session_cache_hit']}",
                flush=True,
            )

    daemon.stop()
    nvml.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, default=default_benchmark_dir())
    ap.add_argument("--h3-models", type=Path, default=default_h3_models())
    ap.add_argument("--daemon-bin", type=Path, default=None)
    ap.add_argument("--variant", default="nvfp4-auto")
    ap.add_argument("--vaes", default="sol24,full", help="Comma-separated VAE passes to run: sol24,full")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--html-only", action="store_true", help="Only regenerate realita_36l_vs_fast8.html")
    args = ap.parse_args()

    bench_dir = args.benchmark_dir.expanduser().resolve()
    h3_models = args.h3_models.expanduser().resolve()
    cases_map = {c["id"]: c for c in json.loads((bench_dir / "cases_manifest.json").read_text(encoding="utf-8"))}
    size_table = json.loads((bench_dir / "size_table.json").read_text(encoding="utf-8"))
    gpu_info = detect_gpu_info()

    if not args.html_only:
        daemon_bin = find_repo_binary("h3_stream_daemon", args.daemon_bin, gpu_info)
        for vae_kind in [v.strip() for v in args.vaes.split(",") if v.strip()]:
            if vae_kind == "sol24":
                b = resolve_bundle(h3_models, variant=args.variant, vae="sol24")
                if "24l" not in b.video_vae.name.lower() and "sol_h3" not in b.video_vae.name.lower():
                    print("[WARN] Sol-24L VAE weight not found under vae/; skipping sol24 pass.", flush=True)
                    continue
            run_vae_pass(bench_dir, h3_models, daemon_bin, args.variant, vae_kind, cases_map, size_table, gpu_info, args.force)

    generate_html(bench_dir, cases_map, size_table, gpu_info)


if __name__ == "__main__":
    main()
