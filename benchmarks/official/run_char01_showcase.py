#!/usr/bin/env python3
"""One-click portable 3-engine 480x2 (960x1280) bilingual live dialogue showcase for locavatar-char-01.jpg.

Works seamlessly on both RTX 4090 (SM89, 24 GiB) and RTX 5090 (SM120, 32 GiB):
  1. Synthesizes identical 3-turn ZH (~30s) & EN (~36s) dialogue audio with local MOSS-TTS-Nano-100M.
  2. Generates 480x640 -> 960x1280 (2x NanoVSR) idle + 6 speaking clips across:
       - Vidu S3 (MXFP8 on 5090 / BF16 backbone cache on 4090 + SageAttention + 2x NanoVSR)
       - SenseNova-Realita H3 (nvfp4-auto + Sol-H3 24L or FAST8 VAE + 2x NanoVSR)
       - Original MiniMax-H3 + Pi-H3 1.5 2-step DWD (Sol-24L/FAST8 + 2x NanoVSR, OOM-safe 24 GB budget)
  3. Composites 6 full LocAvatar Web-UI videos (1200x780, ZH/EN x 3 engines) +
     2 1080p 3-engine side-by-side comparison videos (1920x1080, showing real GPU/Model/FPS/VRAM + GitHub badge) +
     interactive synchronized comparison HTML page (index.html).

Example (RTX 4090 or RTX 5090):
    .venv/bin/python benchmarks/official/run_char01_showcase.py
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _bench_common import (
    H3_SCRIPTS_DIR,
    REPO_ROOT,
    NvmlSampler,
    build_cuda_env,
    default_benchmark_dir,
    default_h3_models,
    default_orig_h3_dit,
    default_s3_models,
    detect_gpu_info,
    find_repo_binary,
    h3_stream_vram_budget,
    sha256_file,
)

if str(H3_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(H3_SCRIPTS_DIR))
WEB_SERVER_DIR = REPO_ROOT / "apps" / "web" / "server"
if str(WEB_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_SERVER_DIR))

FPS = 24
SR = 48000
CROSSFADE_F = 6
GITHUB_TEXT = "github.com/locraftapp/locavatar"

# Fonts with graceful Linux fallbacks
FONT_CJK_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]
FONT_LATIN_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_LATIN_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _pick_font(cands: list[str]) -> str:
    for p in cands:
        if Path(p).is_file():
            return p
    return cands[0]


FONT_CJK = _pick_font(FONT_CJK_CANDIDATES)
FONT_LATIN = _pick_font(FONT_LATIN_CANDIDATES)
FONT_LATIN_BOLD = _pick_font(FONT_LATIN_BOLD_CANDIDATES)
FONT_MONO = _pick_font(FONT_MONO_CANDIDATES)


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size=size)
    return _FONT_CACHE[key]


def font_for(lang: str, size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        return get_font(FONT_MONO, size)
    if lang == "zh":
        return get_font(FONT_CJK, size)
    return get_font(FONT_LATIN_BOLD if bold else FONT_LATIN, size)


def compute_base_size(portrait: Path, short_side: int) -> tuple[int, int]:
    im = Image.open(portrait)
    iw, ih = im.size
    if iw <= ih:
        w = (short_side + 15) // 32 * 32
        h = int(round(w * ih / iw / 32.0)) * 32
    else:
        h = (short_side + 15) // 32 * 32
        w = int(round(h * iw / ih / 32.0)) * 32
    return max(256, w), max(256, h)


# --------------------------------------------------------------------------- #
# Stage 1: Synthesize identical ZH & EN 3-turn dialogue audio (MOSS-TTS-Nano) #
# --------------------------------------------------------------------------- #

DIALOGUE_SCRIPTS = {
    "zh": {
        "lang_label": "普通话",
        "voice_label": "CN 青年男声（Junhao）",
        "avatar_name": "阿辰",
        "user_name": "你",
        "user_voice": "Lingyu",
        "avatar_voice": "Junhao",
        "turns": [
            {
                "id": "t1",
                "user": "外面下大雨了，还在窗边喝咖啡呢？",
                "avatar": "刚泡好一杯手冲，听着雨声翻两页书很放松，快坐下暖和一下吧。",
                "u_seed": 2101,
                "a_seed": 1201,
            },
            {
                "id": "t2",
                "user": "你最近在看什么书呀？",
                "avatar": "一本写城市夜色的散文集，配着窗外这片灯火刚好，咖啡还热着呢。",
                "u_seed": 2102,
                "a_seed": 1202,
            },
            {
                "id": "t3",
                "user": "怪不得你总喜欢这个靠窗的位置。",
                "avatar": "这里最安静，一抬头就是整条街的夜景，今晚不急的话多聊一会儿吧。",
                "u_seed": 2103,
                "a_seed": 1203,
            },
        ],
    },
    "en": {
        "lang_label": "English",
        "voice_label": "EN Warm Male (Nathan)",
        "avatar_name": "Ethan",
        "user_name": "You",
        "user_voice": "Bella",
        "avatar_voice": "Nathan",
        "turns": [
            {
                "id": "t1",
                "user": "It's pouring out. Still up with your coffee?",
                "avatar": "Just brewed a fresh cup. Rain on the window makes this corner feel peaceful, come sit down.",
                "u_seed": 3101,
                "a_seed": 2201,
            },
            {
                "id": "t2",
                "user": "Smells great. What are you reading tonight?",
                "avatar": "Short essays about quiet city nights, and somehow they fit this rain and warm glow perfectly.",
                "u_seed": 3102,
                "a_seed": 2202,
            },
            {
                "id": "t3",
                "user": "No wonder this is your favorite window seat.",
                "avatar": "It's the calmest spot in the room, and the city lights never get old. Stay a while if you like.",
                "u_seed": 3103,
                "a_seed": 2203,
            },
        ],
    },
}


def synthesize_dialogue_audio(out_dir: Path, s3_models: Path, langs: list[str], force: bool = False) -> dict:
    manifest_p = out_dir / "dialogue_manifest.json"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    if not force and manifest_p.is_file():
        existing = json.loads(manifest_p.read_text(encoding="utf-8"))
        if all(l in existing for l in langs) and Path(existing.get("idle_wav", "")).is_file():
            all_ok = all(
                Path(t["user_wav"]).is_file() and Path(t["avatar_wav"]).is_file()
                for l in langs for t in existing[l]["turns"]
            )
            if all_ok:
                print(f"[TTS] Reusing existing dialogue audio in {audio_dir}", flush=True)
                return existing

    # Ensure NVIDIA wheel libs are visible for onnxruntime-gpu before importing MossTts
    env = build_cuda_env()
    os.environ["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
    from vidu_live_tts import MossTts, SAMPLE_RATE, write_wav_file

    moss = MossTts(s3_models / "tts" / "moss-tts-nano-onnx")
    print(f"[TTS] MOSS-TTS providers: {moss.active_providers}", flush=True)

    def trim_and_norm(wav: np.ndarray, pad_head_s=0.08, pad_tail_s=0.14, target_rms=0.12) -> np.ndarray:
        mono = np.mean(np.abs(wav), axis=0)
        win = int(0.02 * SAMPLE_RATE)
        env_arr = np.convolve(mono, np.ones(win) / win, mode="same") if len(mono) > win else mono
        thr = max(float(env_arr.max()) * 0.025, 0.004)
        idx = np.where(env_arr > thr)[0]
        if len(idx):
            s = max(0, int(idx[0]) - int(pad_head_s * SAMPLE_RATE))
            e = min(wav.shape[1], int(idx[-1]) + int(pad_tail_s * SAMPLE_RATE))
            wav = wav[:, s:e]
        rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-8)
        gain = min(target_rms / rms, 0.92 / max(float(np.max(np.abs(wav))), 1e-6))
        wav = np.clip(wav * gain, -0.95, 0.95)
        fade = min(int(0.01 * SAMPLE_RATE), wav.shape[1] // 4)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[:, :fade] *= ramp
            wav[:, -fade:] *= ramp[::-1]
        return wav

    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    for lang in langs:
        cfg = DIALOGUE_SCRIPTS[lang]
        turns_out = []
        total_s = 0.55
        for i, t in enumerate(cfg["turns"]):
            u_wav = trim_and_norm(moss.synthesize(t["user"], voice=cfg["user_voice"], seed=t["u_seed"]))
            a_wav = trim_and_norm(moss.synthesize(t["avatar"], voice=cfg["avatar_voice"], seed=t["a_seed"]))
            u_path = audio_dir / f"{lang}_{t['id']}_user.wav"
            a_path = audio_dir / f"{lang}_{t['id']}_avatar.wav"
            write_wav_file(u_path, u_wav)
            write_wav_file(a_path, a_wav)
            u_dur = u_wav.shape[1] / SAMPLE_RATE
            a_dur = a_wav.shape[1] / SAMPLE_RATE
            turns_out.append({
                **t,
                "user_wav": str(u_path),
                "avatar_wav": str(a_path),
                "user_s": round(u_dur, 3),
                "avatar_s": round(a_dur, 3),
            })
            total_s += u_dur + 0.55 + a_dur + (0.40 if i < len(cfg["turns"]) - 1 else 0.70)
            print(f"[TTS {lang} {t['id']}] user={u_dur:.2f}s | avatar={a_dur:.2f}s", flush=True)
        manifest[lang] = {**cfg, "turns": turns_out, "est_total_s": round(total_s, 2)}

    idle_wav = audio_dir / "idle_5s.wav"
    write_wav_file(idle_wav, np.zeros((2, int(5.0 * SAMPLE_RATE)), dtype=np.float32))
    manifest["idle_wav"] = str(idle_wav)
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
# Stage 2: Vidu S3 (auto MXFP8 on SM120 / BF16 backbone cache on SM89 4090)   #
# --------------------------------------------------------------------------- #

def pad_wav(src: Path, min_dur_s: float, dst: Path) -> Path:
    with wave.open(str(src), "rb") as w:
        ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    need = int(math.ceil((min_dur_s + 0.10) * sr))
    cur = len(raw) // (ch * sw)
    if cur < need:
        raw += b"\x00" * ((need - cur) * ch * sw)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(raw)
    return dst


def run_s3_clips(
    out_dir: Path,
    portrait: Path,
    w0: int,
    h0: int,
    scale: int,
    manifest: dict,
    langs: list[str],
    s3_models: Path,
    s3_bin: Path,
    weight_cache: Path,
    gpu_info: dict,
    force: bool = False,
) -> dict:
    s3_dir = out_dir / "clips" / "s3"
    metrics_p = s3_dir / "metrics.json"
    if not force and metrics_p.is_file():
        m = json.loads(metrics_p.read_text(encoding="utf-8"))
        if all(Path(c["rgb"]).is_file() for c in m.get("clips", {}).values()):
            print(f"[S3] Reusing existing clips in {s3_dir}", flush=True)
            return m

    s3_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch_s3"
    scratch.mkdir(parents=True, exist_ok=True)
    weight_cache.mkdir(parents=True, exist_ok=True)

    is_5090_like = gpu_info["is_blackwell"] and gpu_info["vram_gib"] >= 28.0
    # On 24 GiB Ada/Ampere GPUs (e.g. RTX 4090 22-24 GiB), omit --cache-backbone-bf16 (~14 GiB):
    # packed INT4 Backbone (~5.5 GiB) + packed INT8 Refiner (~9.5 GiB) ~= 15 GiB fits together in HBM
    # without Unified Memory PCIe thrashing (~2x faster: 288x2 13.6->24.5 fps, 384x2 8.9->15.6+ fps).
    cache_flags = (
        ["--cache-backbone-mxfp8", "--cache-refiner-mxfp8", "--sage-attention", "all"]
        if is_5090_like
        else ["--sage-attention", "all"]
    )
    prompt = (
        "Locked tripod anime portrait of a handsome young man with tousled dark hair and warm amber eyes "
        "sitting at a wooden desk in a cozy rainy-night study with warm string lights and steaming coffee. "
        "Keep the face centered at a constant size and preserve the anime illustration art style and background still. "
        "Relaxed posture, very small natural head movements, natural blinks, subtle breathing, clean lip sync, no text, no subtitles."
    )
    nanovsr = s3_models / "upscale_models" / "nanovsr_644k_x4.safetensors"
    cmd = [
        str(s3_bin), "--live-worker",
        "--model-root", str(s3_models),
        "--image", str(portrait),
        "--avatar-size", str(w0), str(h0),
        *(["--nanovsr", str(nanovsr), "--upscale", str(scale)] if scale > 1 else []),
        "--output", str(scratch),
        "--weight-cache", str(weight_cache),
        *cache_flags,
        "--prompt", prompt,
    ]
    print(f"[S3] Launching on {gpu_info['name']} ({gpu_info['sm']}): {' '.join(cache_flags)}", flush=True)
    env = build_cuda_env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    nvml = NvmlSampler(0)
    t_boot = time.monotonic()
    log_f = open(scratch / "native.log", "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_f, env=env)
    ready_line = proc.stdout.readline()
    if not ready_line:
        raise RuntimeError(f"vidu_generate exited rc={proc.wait()}; see {scratch / 'native.log'}")
    ready = json.loads(ready_line.decode("utf-8"))
    W, H = int(ready["width"]), int(ready["height"])
    fbytes = W * H * 3
    print(f"[S3] ready in {time.monotonic()-t_boot:.2f}s | output={W}x{H} | resident={ready.get('keep_both_resident')}", flush=True)

    def read_exact(stream, n):
        buf = bytearray()
        while len(buf) < n:
            ch = stream.read(n - len(buf))
            if not ch:
                raise EOFError("EOF from S3 worker")
            buf.extend(ch)
        return bytes(buf)

    def run_one(req_id: int, dur_s: float, wav: str | None, seed: int, out_p: Path | None, keep: int | None):
        dur_half = max(1.0, min(12.0, math.ceil(dur_s * 2.0) / 2.0))
        req = {"id": req_id, "duration": dur_half, "quiet": wav is None, "seed": seed}
        if wav is not None:
            req["audio"] = str(pad_wav(Path(wav), dur_half, scratch / f"pad_{req_id}.wav"))
        t0 = time.monotonic()
        ttff = None
        n_gen = 0
        written = 0
        done_msg = {}
        fout = out_p.open("wb") if out_p else None
        try:
            with nvml.sample_peak() as pk:
                proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError("S3 worker terminated unexpectedly")
                    msg = json.loads(line.decode("utf-8"))
                    ev = msg.get("event")
                    if ev == "error":
                        raise RuntimeError(f"S3 error: {msg}")
                    if ev in ("done", "cancelled"):
                        done_msg = msg
                        break
                    if ttff is None:
                        ttff = time.monotonic() - t0
                    cnt = int(msg["count"])
                    rgb = read_exact(proc.stdout, int(msg["rgb_bytes"]))
                    _pcm = read_exact(proc.stdout, int(msg["pcm_bytes"]))
                    if fout is not None:
                        take = cnt if keep is None else max(0, min(cnt, keep - written))
                        if take > 0:
                            fout.write(rgb[: take * fbytes])
                            written += take
                    n_gen += cnt
        finally:
            if fout is not None:
                fout.close()
        wall = time.monotonic() - t0
        return n_gen, written, wall, float(done_msg.get("first_window_seconds", ttff or wall)), pk.peak_mib

    _ = run_one(1, 1.0, None, 41, None, None)
    print("[S3] warmup 1.0s done", flush=True)

    jobs = [("idle", 5.0, None, 42)]
    for lang in langs:
        for idx, t in enumerate(manifest[lang]["turns"], 1):
            jobs.append((f"{lang}_{t['id']}", float(t["avatar_s"]), t["avatar_wav"], 42 + idx))

    results = {
        "engine": "vidu-s3",
        "gpu": gpu_info["name"],
        "sm": gpu_info["sm"],
        "cache_mode": "MXFP8 双常驻" if ready.get("keep_both_resident") else ("MXFP8" if is_5090_like else "INT4/INT8 紧凑常驻"),
        "cache_mode_en": "MXFP8 Dual-Resident" if ready.get("keep_both_resident") else ("MXFP8" if is_5090_like else "INT4/INT8 Compact"),
        "width": W,
        "height": H,
        "base_size": [w0, h0],
        "scale": scale,
        "clips": {},
    }
    for req_id, (name, dur, wav, seed) in enumerate(jobs, 2):
        keep = int(round(dur * FPS))
        raw_p = s3_dir / f"{name}.rgb"
        n_gen, n_wr, wall, ttff, peak_mib = run_one(req_id, dur, wav, seed, raw_p, keep)
        fps = n_gen / max(wall, 1e-6)
        results["clips"][name] = {
            "rgb": str(raw_p), "frames": n_wr, "gen_frames": n_gen,
            "duration_s": round(n_wr / FPS, 3),
            "wall_s": round(wall, 3), "ttff_s": round(ttff, 3), "fps": round(fps, 2),
            "peak_vram_mib": round(peak_mib, 1),
        }
        print(f"[S3] {name:<8s} | {n_wr:3d}/{n_gen:3d}f | wall={wall:.2f}s | fps={fps:.2f} | ttff={ttff:.2f}s | vram={peak_mib/1024:.2f}G", flush=True)

    proc.terminate()
    proc.wait(timeout=10)
    log_f.close()
    nvml.close()
    metrics_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


# --------------------------------------------------------------------------- #
# Stage 3 & 4: Realita H3 & Orig H3 (Pi-H3 1.5 2-step DWD) + NanoVSR 2x       #
# --------------------------------------------------------------------------- #

def wav_to_pcm_f32(wav_path: Path, out_pcm: Path, frames: int) -> Path:
    samples = (math.ceil(frames / float(FPS) * 32000.0) + 799) // 800 * 800
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(wav_path), "-t", str(frames / float(FPS)),
        "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-",
    ])
    pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    planar = np.zeros((2, samples), dtype="<f4")
    n = min(len(pcm), samples)
    if n > 0:
        planar[:, :n] = pcm[:n].T
    out_pcm.write_bytes(planar.tobytes())
    return out_pcm


def h3_valid_frames(dur_s: float) -> int:
    need = max(22, int(math.ceil(dur_s * FPS)))
    return max(1, (need - 5 + 16) // 17) * 17 + 5


def upscale_h3_clips(base_clips: list[dict], out_dir_eng: Path, w0: int, h0: int, scale: int, nanovsr_w: Path, nvml: NvmlSampler, tag: str) -> dict:
    from h3_live_worker import NanoVSRGpuUpscaler

    upscaler = NanoVSRGpuUpscaler(nanovsr_w, device="cuda:0") if scale > 1 else None
    out_clips = {}
    for item in base_clips:
        name = item["name"]
        raw_1x = Path(item["raw_1x"])
        keep_f = item["keep_frames"]
        out_p = out_dir_eng / f"{name}.rgb"
        fbytes = w0 * h0 * 3
        t0 = time.monotonic()
        if upscaler is not None:
            with nvml.sample_peak() as pk_sr, raw_1x.open("rb") as fin, out_p.open("wb") as fout:
                rem = keep_f
                while rem > 0:
                    batch = min(rem, 16)
                    chunk = fin.read(batch * fbytes)
                    fout.write(upscaler.upscale(chunk, batch, w0, h0, scale))
                    rem -= batch
            sr_peak = pk_sr.peak_mib
        else:
            with raw_1x.open("rb") as fin, out_p.open("wb") as fout:
                fout.write(fin.read(keep_f * fbytes))
            sr_peak = 0.0
        sr_s = time.monotonic() - t0
        raw_1x.unlink(missing_ok=True)
        tot_s = item["gen_s"] + sr_s
        fps_out = item["gen_frames"] / max(tot_s, 1e-6)
        out_clips[name] = {
            "rgb": str(out_p), "frames": keep_f, "gen_frames": item["gen_frames"],
            "duration_s": round(keep_f / float(FPS), 3),
            "wall_s": round(tot_s, 3), "base_s": round(item["gen_s"], 3), "nanovsr_s": round(sr_s, 3),
            "ttff_s": round(item["ttff_s"], 3), "fps": round(fps_out, 2),
            "steady_fps_1x": round(item.get("steady_fps", item["gen_frames"] / max(item["gen_s"], 1e-6)), 2),
            "peak_vram_mib": round(max(item["peak_vram_mib"], sr_peak), 1),
        }
        print(f"[{tag} {scale}x] {name:<8s} | {keep_f}f | base={item['gen_s']:.2f}s + sr={sr_s:.2f}s = {tot_s:.2f}s ({fps_out:.2f} fps)", flush=True)
    return out_clips


def run_realita_h3_clips(
    out_dir: Path,
    portrait: Path,
    w0: int,
    h0: int,
    scale: int,
    manifest: dict,
    langs: list[str],
    h3_models: Path,
    daemon_bin: Path,
    h3_vae: str,
    gpu_info: dict,
    force: bool = False,
) -> dict:
    h3_dir = out_dir / "clips" / "realita_h3"
    metrics_p = h3_dir / "metrics.json"
    if not force and metrics_p.is_file():
        m = json.loads(metrics_p.read_text(encoding="utf-8"))
        if all(Path(c["rgb"]).is_file() for c in m.get("clips", {}).values()):
            print(f"[Realita H3] Reusing existing clips in {h3_dir}", flush=True)
            return m

    from h3_bundle import resolve_bundle
    from h3_references import prepare as prepare_refs
    from h3_tokenizer import configure as configure_tokenizer
    from tokenizers import Tokenizer

    h3_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch_realita_h3"
    scratch.mkdir(parents=True, exist_ok=True)
    cond_cache = out_dir / "h3_cond_cache"
    cond_cache.mkdir(parents=True, exist_ok=True)

    bundle = resolve_bundle(h3_models, variant="nvfp4-auto", vae=h3_vae)
    vae_label = "Sol-24L" if ("24l" in bundle.video_vae.name.lower() or "sol_h3" in bundle.video_vae.name.lower()) else ("FAST8" if "fast-8l" in str(bundle.video_vae).lower() else "Full-36L")
    math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))

    h3_prompt = (
        "<Picture 1> Fixed tripod medium close-up anime illustration portrait of the handsome young man with tousled dark hair "
        "and warm amber eyes sitting at a wooden desk in a cozy rainy-night study with warm string lights, bookshelves, green plants, "
        "and a steaming white coffee cup. Preserve the exact anime art style, character identity, clothing, and background completely still. "
        "He speaks naturally with warm eye contact, subtle head nods, gentle blinks, and accurate lip movement matching the voice. "
        "No subtitles, no captions, no text overlays, no watermarks, no extra objects or hands covering the face."
    )
    idle_motion = (
        "<Picture 1> Calm attentive listening portrait. Keep mouth closed in a soft relaxed smile, "
        "gentle natural blinks, subtle breathing, minimal head movement, background completely still."
    )
    speak_motion = (
        "<Picture 1> Warm friendly conversation. Natural expressive lip sync matching speech, "
        "gentle blinks, subtle head movements, relaxed posture, background completely still."
    )

    class RA:
        pass
    ra = RA()
    ra.first_frame = None; ra.last_frame = None
    ra.reference = [portrait]; ra.reference_video = []; ra.reference_audio = []
    ra.reference_max_pixels = 458752; ra.reference_video_max_pixels = 65536
    ra.reference_audio_duration = 30.0
    ra.width = w0; ra.height = h0; ra.frames = 124; ra.schedule = "euler"
    ra.prompt = h3_prompt; ra.ic = False
    ref_dir = scratch / "_ref"; ref_dir.mkdir(parents=True, exist_ok=True)
    tpl: dict = {}
    prepare_refs(ra, ref_dir, tok, tpl, {}, sha256_file)

    print(f"[Realita H3] Starting on {gpu_info['name']} ({gpu_info['sm']}) | DiT={bundle.dit.name} | VAE={vae_label} | TE={bundle.text_encoder.name}", flush=True)
    env = build_cuda_env({"H3_INT8_WEIGHT_CACHE": "0"})
    proc = subprocess.Popen(
        [str(daemon_bin), "--daemon"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
        text=True, bufsize=1, env=env,
    )

    def run_req(rpath: Path) -> dict:
        proc.stdin.write(json.dumps({"cmd": "run_request", "request_path": str(rpath)}) + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"h3_stream_daemon exited rc={proc.wait()}")
            s = line.strip()
            if not s.startswith("{"):
                continue
            c = s.replace(" ", "")
            if '"event":"error"' in c or '"status":"failed"' in c:
                raise RuntimeError(s)
            if '"event":"done"' in c or '"status":"streaming_complete"' in c:
                return json.loads(s)

    nvml = NvmlSampler(0)
    budget = h3_stream_vram_budget(min(w0, h0), w0, h0, nvml.total_mib)
    dit_cache = budget["dit_weight_cache_mib"]
    dit_reserve = budget["dit_weight_cache_reserve_mib"]
    if nvml.total_mib < 28000 and vae_label == "Sol-24L":
        dit_cache = min(dit_cache, 8192)
        dit_reserve = max(dit_reserve, 7168)

    jobs = [("idle", 5.0, manifest["idle_wav"], 42, True)]
    for lang in langs:
        for idx, t in enumerate(manifest[lang]["turns"], 1):
            jobs.append((f"{lang}_{t['id']}", float(t["avatar_s"]), t["avatar_wav"], 42 + idx, False))

    base_clips = []
    warmup_done = False
    for name, dur, wav, seed, is_idle in jobs:
        gen_f = h3_valid_frames(dur)
        keep_f = int(round(dur * FPS))
        jdir = scratch / name; jdir.mkdir(parents=True, exist_ok=True)
        pcm = wav_to_pcm_f32(Path(wav), jdir / "drv.pcm.f32", gen_f)
        mp = idle_motion if is_idle else speak_motion
        req = {
            "prompt": h3_prompt, "motion_prompt": mp,
            "motion_tokens": tok.encode(mp, add_special_tokens=False).ids,
            "width": w0, "height": h0, "frames": gen_f, "fps": FPS,
            "steps": 4, "seed": seed, "schedule": "euler", "sampler": "renoise",
            "video_shift": 5.0, "audio_shift": 3.0,
            "pi_max_raw_t": 1.0, "pi_final_step_size_scale": 0.5,
            "math_mode": math_mode, "attention_backend": "sage-int8",
            "qwen_weight_loading": "mmap", "video_vae_tile_size": 16,
            "reuse_last_step_kv": True, "sink_chunk_num": 0, "async_vae": True,
            "dit_weight_cache_mib": dit_cache, "dit_weight_cache_reserve_mib": dit_reserve,
            "force_vae": True, "driving_audio": True, "source_audio_pcm": str(pcm),
            "session_cache_key": f"char01_showcase_v1_{w0}x{h0}",
            "condition_cache_dir": str(cond_cache.resolve()),
            "output_dir": str(jdir.resolve()),
            "models": bundle.to_engine_models_dict(include_audio_vae=True),
        }
        req.update(tpl)
        if not warmup_done:
            warmup_done = True
            wdir = scratch / "_warmup"; wdir.mkdir(parents=True, exist_ok=True)
            wpath = wdir / "request.json"
            wpath.write_text(json.dumps(dict(req, frames=39, skip_disk_rgb=True, output_dir=str(wdir.resolve())), indent=2) + "\n")
            _ = run_req(wpath)
            print("[Realita H3] warmup done (Qwen3-VL cached)", flush=True)

        rpath = jdir / "request.json"
        rpath.write_text(json.dumps(req, indent=2) + "\n")
        with nvml.sample_peak() as pk:
            res = run_req(rpath)
        gen_s = float(res.get("prefill_s", 0.0)) + float(res.get("stream_loop_s", 0.0))
        fps_1x = gen_f / max(gen_s, 1e-6)
        base_clips.append({
            "name": name, "raw_1x": str(jdir / "video.rgb"),
            "gen_frames": gen_f, "keep_frames": keep_f,
            "gen_s": gen_s, "ttff_s": float(res.get("ttff_s", 0.0)),
            "steady_fps": float(res.get("steady_chunk_fps", fps_1x)),
            "peak_vram_mib": pk.peak_mib,
        })
        print(f"[Realita H3 1x] {name:<8s} | {keep_f:3d}/{gen_f:3d}f | gen={gen_s:.2f}s ({fps_1x:.2f} fps, steady={res.get('steady_chunk_fps',0):.2f}) | ttff={res.get('ttff_s',0):.2f}s | vram={pk.peak_mib/1024:.2f}G", flush=True)

    proc.stdin.write('{"cmd":"quit"}\n'); proc.stdin.flush()
    proc.wait(timeout=15)

    nanovsr_w = bundle.nanovsr or (h3_models / "upscale_models" / "nanovsr_644k_x4.safetensors")
    clips_out = upscale_h3_clips(base_clips, h3_dir, w0, h0, scale, nanovsr_w, nvml, "Realita H3")
    nvml.close()
    dit_tag = "SVDQuant NVFP4" if "svdquant" in bundle.dit.name.lower() else "ConvRot NVFP4"
    results = {
        "engine": "realita-h3", "gpu": gpu_info["name"], "sm": gpu_info["sm"],
        "dit_tag": dit_tag, "vae": vae_label,
        "width": w0 * scale, "height": h0 * scale, "base_size": [w0, h0], "scale": scale,
        "clips": clips_out,
    }
    metrics_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_orig_h3_clips(
    out_dir: Path,
    portrait: Path,
    w0: int,
    h0: int,
    scale: int,
    manifest: dict,
    langs: list[str],
    h3_models: Path,
    orig_dit: Path,
    h3_gen_bin: Path,
    h3_vae: str,
    gpu_info: dict,
    force: bool = False,
) -> dict:
    orig_dir = out_dir / "clips" / "orig_h3"
    metrics_p = orig_dir / "metrics.json"
    if not force and metrics_p.is_file():
        m = json.loads(metrics_p.read_text(encoding="utf-8"))
        if all(Path(c["rgb"]).is_file() for c in m.get("clips", {}).values()):
            print(f"[Orig H3] Reusing existing clips in {orig_dir}", flush=True)
            return m

    from h3_bundle import resolve_bundle
    from h3_references import prepare as prepare_refs
    from h3_tokenizer import configure as configure_tokenizer
    from tokenizers import Tokenizer

    orig_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch_orig_h3"
    scratch.mkdir(parents=True, exist_ok=True)

    bundle = resolve_bundle(h3_models, explicit_dit=orig_dit, vae=h3_vae)
    vae_label = "Sol-24L" if ("24l" in bundle.video_vae.name.lower() or "sol_h3" in bundle.video_vae.name.lower()) else ("FAST8" if "fast-8l" in str(bundle.video_vae).lower() else "Full-36L")
    math_mode = "nvfp4" if "nvfp4" in bundle.dit.name.lower() else "int8"
    tok = configure_tokenizer(Tokenizer.from_file(str(bundle.tokenizer)))

    idle_prompt = (
        "<Picture 1> Fixed tripod medium close-up anime illustration portrait of the handsome young man with tousled dark hair "
        "and warm amber eyes sitting at a wooden desk in a cozy rainy-night study with warm string lights, bookshelves, green plants, "
        "and a steaming white coffee cup. Preserve the exact anime art style, character identity, clothing, and background completely still. "
        "Calm attentive listening with mouth closed in a soft relaxed smile, gentle natural blinks, subtle breathing. "
        "No subtitles, no captions, no text overlays, no watermarks."
    )
    speak_prompt = (
        "<Picture 1> Fixed tripod medium close-up anime illustration portrait of the handsome young man with tousled dark hair "
        "and warm amber eyes sitting at a wooden desk in a cozy rainy-night study with warm string lights, bookshelves, green plants, "
        "and a steaming white coffee cup. Preserve the exact anime art style, character identity, clothing, and background completely still. "
        "He speaks warmly with friendly eye contact, gentle blinks, subtle natural head nods, and clean accurate lip movement matching the voice. "
        "No subtitles, no captions, no text overlays, no watermarks, no hands covering the face."
    )

    def make_ref(ptxt: str, tag: str) -> dict:
        class RA:
            pass
        ra = RA()
        ra.first_frame = None; ra.last_frame = None
        ra.reference = [portrait]; ra.reference_video = []; ra.reference_audio = []
        ra.reference_max_pixels = 458752; ra.reference_video_max_pixels = 65536
        ra.reference_audio_duration = 30.0
        ra.width = w0; ra.height = h0; ra.frames = 124; ra.schedule = "piflow"
        ra.prompt = ptxt; ra.ic = False
        rdir = scratch / f"_ref_{tag}"; rdir.mkdir(parents=True, exist_ok=True)
        tpl: dict = {}
        prepare_refs(ra, rdir, tok, tpl, {}, sha256_file)
        return tpl

    tpl_idle = make_ref(idle_prompt, "idle")
    tpl_speak = make_ref(speak_prompt, "speak")

    print(f"[Orig H3] Starting on {gpu_info['name']} ({gpu_info['sm']}) | DiT={bundle.dit.name} | VAE={vae_label}", flush=True)
    env = build_cuda_env({"H3_INT8_WEIGHT_CACHE": "0"})
    nvml = NvmlSampler(0)
    dit_cache = 8192 if nvml.total_mib < 28000 else 12288
    dit_reserve = 7168 if nvml.total_mib < 28000 else 5632

    jobs = [("idle", 5.0, manifest["idle_wav"], 42, True)]
    for lang in langs:
        for idx, t in enumerate(manifest[lang]["turns"], 1):
            jobs.append((f"{lang}_{t['id']}", float(t["avatar_s"]), t["avatar_wav"], 42 + idx, False))

    base_clips = []
    for name, dur, wav, seed, is_idle in jobs:
        gen_f = h3_valid_frames(dur)
        keep_f = int(round(dur * FPS))
        jdir = scratch / name; jdir.mkdir(parents=True, exist_ok=True)
        pcm = wav_to_pcm_f32(Path(wav), jdir / "drv.pcm.f32", gen_f)
        req = {
            "mode": "ref2va", "prompt": idle_prompt if is_idle else speak_prompt,
            "width": w0, "height": h0, "frames": gen_f, "fps": FPS,
            "steps": 2, "seed": seed, "schedule": "piflow",
            "video_shift": 12.0, "audio_shift": 3.0,
            "pi_max_raw_t": 1.0, "pi_final_step_size_scale": 0.5,
            "math_mode": math_mode, "attention_backend": "sage-int8",
            "qwen_weight_loading": "mmap", "video_vae_tile_size": 16,
            "dit_weight_cache_mib": dit_cache, "dit_weight_cache_reserve_mib": dit_reserve,
            "mlp_chunk_rows": 8192 if nvml.total_mib >= 28000 else 4096,
            "attention_group_heads": 0,
            "driving_audio": True, "source_audio_pcm": str(pcm),
            "output_dir": str(jdir.resolve()),
            "models": bundle.to_engine_models_dict(include_audio_vae=True),
        }
        req.update(tpl_idle if is_idle else tpl_speak)
        rpath = jdir / "request.json"
        rpath.write_text(json.dumps(req, indent=2) + "\n")

        with nvml.sample_peak() as pk:
            res = subprocess.run([str(h3_gen_bin), str(rpath)], env=env, capture_output=True, text=True)
        if res.returncode != 0 and "out of memory" in (res.stderr or "").lower():
            print(f"[Orig H3] OOM retry on {name} with 4096/9216 cache...", flush=True)
            req["dit_weight_cache_mib"] = 4096
            req["dit_weight_cache_reserve_mib"] = 9216
            req["mlp_chunk_rows"] = 4096
            rpath.write_text(json.dumps(req, indent=2) + "\n")
            with nvml.sample_peak() as pk:
                res = subprocess.run([str(h3_gen_bin), str(rpath)], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"h3_generate failed on {name} rc={res.returncode}: {res.stderr[-600:]}")

        gm = json.loads((jdir / "generation.json").read_text(encoding="utf-8"))
        dit_s = float(gm.get("denoise_seconds", 0.0))
        vae_s = float(gm.get("video_decode_seconds", 0.0))
        infer_s = dit_s + vae_s
        base_clips.append({
            "name": name, "raw_1x": str(jdir / "video.rgb"),
            "gen_frames": gen_f, "keep_frames": keep_f,
            "gen_s": infer_s, "ttff_s": infer_s,
            "steady_fps": gen_f / max(infer_s, 1e-6),
            "peak_vram_mib": pk.peak_mib,
        })
        print(f"[Orig H3 1x] {name:<8s} | {keep_f:3d}/{gen_f:3d}f | dit={dit_s:.2f}s + vae={vae_s:.2f}s = {infer_s:.2f}s ({gen_f/max(infer_s,1e-6):.2f} fps) | vram={pk.peak_mib/1024:.2f}G", flush=True)

    nanovsr_w = bundle.nanovsr or (h3_models / "upscale_models" / "nanovsr_644k_x4.safetensors")
    clips_out = upscale_h3_clips(base_clips, orig_dir, w0, h0, scale, nanovsr_w, nvml, "Orig H3")
    nvml.close()
    results = {
        "engine": "orig-h3-pi2-dwd", "gpu": gpu_info["name"], "sm": gpu_info["sm"],
        "vae": vae_label, "width": w0 * scale, "height": h0 * scale, "base_size": [w0, h0], "scale": scale,
        "clips": clips_out,
    }
    metrics_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


# --------------------------------------------------------------------------- #
# Stage 5: Composite 6 UI videos + 2 1080p 3-in-1 videos + Interactive HTML   #
# --------------------------------------------------------------------------- #

def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    if not text:
        return []
    has_spaces = " " in text and not any("\u4e00" <= ch <= "\u9fff" for ch in text)
    tokens = text.split(" ") if has_spaces else list(text)
    lines, cur = [], ""
    for tok in tokens:
        cand = (cur + (" " if (has_spaces and cur) else "") + tok) if cur else tok
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return lines


def load_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
    return np.stack([raw, raw], axis=1) if ch == 1 else raw.reshape(-1, ch)[:, :2]


def write_wav_f32(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def load_rgb_clip(path: Path, n_frames: int, w: int, h: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint8)
    avail = min(n_frames, arr.size // (h * w * 3))
    return arr[: avail * h * w * 3].reshape(avail, h, w, 3)


def make_pingpong(frames: np.ndarray) -> np.ndarray:
    return frames if len(frames) <= 2 else np.concatenate([frames, frames[-2:0:-1]], axis=0)


def resize_clip(frames: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    out = np.empty((len(frames), dst_h, dst_w, 3), dtype=np.uint8)
    for i in range(len(frames)):
        out[i] = np.asarray(Image.fromarray(frames[i], mode="RGB").resize((dst_w, dst_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    return out


def make_rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    return (np.asarray(m, dtype=np.float32) / 255.0)[..., None]


def build_timeline(lang_cfg: dict) -> tuple[list[dict], int, np.ndarray]:
    segs: list[dict] = []
    cur_f = 0

    def add(kind: str, nf: int, **extra):
        nonlocal cur_f
        segs.append({"kind": kind, "start": cur_f, "end": cur_f + nf, "frames": nf, **extra})
        cur_f += nf

    add("intro", int(round(0.55 * FPS)), turn_idx=0, status="ready", user_text="", avatar_text="")
    for idx, t in enumerate(lang_cfg["turns"], 1):
        u_wav = load_wav_f32(Path(t["user_wav"]))
        a_wav = load_wav_f32(Path(t["avatar_wav"]))
        add("user", int(round(len(u_wav) / SR * FPS)), turn_idx=idx, status="listening", user_text=t["user"], avatar_text="", wav=u_wav)
        add("think", int(round(0.55 * FPS)), turn_idx=idx, status="thinking", user_text=t["user"], avatar_text="")
        add("avatar", int(round(len(a_wav) / SR * FPS)), turn_idx=idx, turn_id=t["id"], status="speaking", user_text=t["user"], avatar_text=t["avatar"], wav=a_wav)
        add("gap", int(round((0.40 if idx < len(lang_cfg["turns"]) else 0.70) * FPS)), turn_idx=idx, status="ready", user_text=t["user"], avatar_text=t["avatar"])

    total_samples = int(round(cur_f / FPS * SR))
    mix = np.zeros((total_samples, 2), dtype=np.float32)
    for seg in segs:
        wav = seg.get("wav")
        if wav is not None:
            s0 = int(round(seg["start"] / FPS * SR))
            n = min(len(wav), total_samples - s0)
            if n > 0:
                mix[s0 : s0 + n] += wav[:n]
    return segs, cur_f, np.clip(mix, -0.96, 0.96)


def build_engine_stream(segs: list[dict], total_frames: int, idle_loop: np.ndarray, turn_clips: dict[str, np.ndarray]) -> np.ndarray:
    h, w = idle_loop.shape[1], idle_loop.shape[2]
    out = np.empty((total_frames, h, w, 3), dtype=np.uint8)
    for i in range(total_frames):
        out[i] = idle_loop[i % len(idle_loop)]
    for seg in segs:
        if seg["kind"] != "avatar":
            continue
        clip = turn_clips[seg["turn_id"]]
        s0, s1 = seg["start"], seg["end"]
        for k in range(s1 - s0):
            src = clip[min(k, len(clip) - 1)]
            if k < CROSSFADE_F:
                a = (k + 1) / (CROSSFADE_F + 1)
                out[s0 + k] = np.clip(out[s0 + k].astype(np.float32) * (1.0 - a) + src.astype(np.float32) * a, 0, 255).astype(np.uint8)
            else:
                out[s0 + k] = src
        last_src = clip[min(s1 - s0 - 1, len(clip) - 1)].astype(np.float32)
        for k in range(CROSSFADE_F):
            fi = s1 + k
            if fi >= total_frames:
                break
            a = (k + 1) / (CROSSFADE_F + 1)
            out[fi] = np.clip(last_src * (1.0 - a) + out[fi].astype(np.float32) * a, 0, 255).astype(np.uint8)
    return out


def render_single_ui(lang: str, lang_cfg: dict, em: dict, portrait_img: Image.Image, status: str, user_text: str, avatar_text: str, has_replied: bool, w0: int, h0: int, scale: int):
    W, H = 1200, 780
    img = Image.new("RGB", (W, H), (246, 247, 251))
    d = ImageDraw.Draw(img)
    zh = (lang == "zh")
    ow, oh = w0 * scale, h0 * scale
    f_brand, f_sub = get_font(FONT_LATIN_BOLD, 17), font_for(lang, 14)
    f_card_h, f_lbl, f_val = font_for(lang, 15, bold=True), font_for(lang, 12), font_for(lang, 13)
    f_btn, f_small, f_mono = font_for(lang, 13, bold=True), font_for(lang, 11), get_font(FONT_MONO, 12)

    d.rectangle([0, 0, W, 54], fill=(255, 255, 255))
    d.line([0, 54, W, 54], fill=(229, 231, 235), width=1)
    d.rounded_rectangle([20, 17, 38, 37], radius=4, fill=(99, 102, 241))
    d.rectangle([25, 21, 28, 33], fill=(255, 255, 255)); d.rectangle([25, 30, 34, 33], fill=(255, 255, 255))
    d.text((46, 17), "LocAvatar", fill=(17, 24, 39), font=f_brand)
    d.line([144, 18, 144, 36], fill=(209, 213, 219), width=1)
    d.text((156, 19), "实时语音数字人" if zh else "Live Voice Avatar", fill=(107, 114, 128), font=f_sub)

    etx = em["badge_zh"] if zh else em["badge_en"]
    eb = d.textbbox((0, 0), etx, font=f_small)
    d.rounded_rectangle([305, 16, 325 + (eb[2] - eb[0]), 38], radius=11, fill=em["color_bg"])
    d.text((315, 20), etx, fill=em["color_fg"], font=f_small)

    # GitHub pill right next to 中文|EN
    tb = d.textbbox((0, 0), GITHUB_TEXT, font=f_mono)
    gpw = (tb[2] - tb[0]) + 36
    gx1 = 980; gx0 = gx1 - gpw
    d.rounded_rectangle([gx0, 14, gx1, 40], radius=13, fill=(243, 244, 246), outline=(199, 210, 254))
    d.ellipse([gx0 + 10, 21, gx0 + 22, 33], fill=(79, 70, 229))
    d.text((gx0 + 13, 21), "<", fill=(255, 255, 255), font=get_font(FONT_LATIN_BOLD, 9))
    d.text((gx0 + 27, 20), GITHUB_TEXT, fill=(67, 56, 202), font=f_mono)

    d.rounded_rectangle([995, 14, 1071, 40], radius=13, fill=(243, 244, 246), outline=(229, 231, 235))
    if zh:
        d.rounded_rectangle([997, 16, 1034, 38], radius=11, fill=(255, 255, 255))
        d.text((1003, 20), "中文", fill=(17, 24, 39), font=f_small)
        d.text((1044, 20), "EN", fill=(107, 114, 128), font=get_font(FONT_LATIN, 11))
    else:
        d.rounded_rectangle([1034, 16, 1069, 38], radius=11, fill=(255, 255, 255))
        d.text((1003, 20), "中文", fill=(107, 114, 128), font=get_font(FONT_CJK, 11))
        d.text((1044, 20), "EN", fill=(17, 24, 39), font=get_font(FONT_LATIN_BOLD, 11))

    st_map = {
        "listening": ("正在听" if zh else "Hearing you", (236, 253, 245), (167, 243, 208), (16, 185, 129), (6, 95, 70)),
        "thinking": ("思考中..." if zh else "Thinking...", (255, 251, 235), (253, 230, 138), (245, 158, 11), (146, 64, 14)),
        "speaking": (f"{lang_cfg['avatar_name']}正在说" if zh else "Speaking", (236, 253, 245), (167, 243, 208), (16, 185, 129), (6, 95, 70)),
        "ready": ("等待开始对话" if zh else "Ready", (249, 250, 251), (209, 213, 219), (107, 114, 128), (55, 65, 81)),
    }
    st_lbl, st_bg, st_bd, st_dot, st_fg = st_map[status]
    sb = d.textbbox((0, 0), st_lbl, font=f_small)
    sw = (sb[2] - sb[0]) + 32
    sx0 = W - 20 - sw
    d.rounded_rectangle([sx0, 14, W - 20, 40], radius=13, fill=st_bg, outline=st_bd)
    d.ellipse([sx0 + 10, 24, sx0 + 16, 30], fill=st_dot)
    d.text((sx0 + 22, 20), st_lbl, fill=st_fg, font=f_small)

    lx, lw = 72, 370
    d.rounded_rectangle([lx, 72, lx + lw, 300], radius=14, fill=(255, 255, 255), outline=(229, 231, 235))
    d.text((lx + 18, 86), "数字人形象" if zh else "Avatar Portrait", fill=(17, 24, 39), font=f_card_h)
    d.text((lx + lw - 84, 88), f"{w0} × {h0}", fill=(156, 163, 175), font=get_font(FONT_LATIN, 12))
    tx, ty = lx + 18, 116
    img.paste(portrait_img.resize((60, 80), Image.Resampling.LANCZOS), (tx, ty))
    d.rounded_rectangle([tx, ty, tx + 60, ty + 80], radius=8, outline=(229, 231, 235), width=2)
    bx = tx + 74
    d.rounded_rectangle([bx, ty + 6, bx + 98, ty + 36], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    d.text((bx + 20, ty + 14), "上传图片" if zh else "Upload", fill=(55, 65, 81), font=f_lbl)
    d.rounded_rectangle([bx + 106, ty + 6, bx + 260, ty + 36], radius=8, fill=(165, 168, 245))
    d.text((bx + 124, ty + 14), "应用并重新生成" if zh else "Apply & Regenerate", fill=(255, 255, 255), font=f_lbl)
    d.text((bx, ty + 46), "角色人像 locavatar-char-01 (3:4)" if zh else "Portrait: locavatar-char-01 (3:4)", fill=(107, 114, 128), font=f_small)
    d.text((lx + 18, 212), "分辨率（短边）" if zh else "Size (short side)", fill=(107, 114, 128), font=f_small)
    d.text((lx + 188, 212), "长边处理" if zh else "Long side fit", fill=(107, 114, 128), font=f_small)
    d.rounded_rectangle([lx + 18, 232, lx + 176, 264], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    sz_lbl = f"短边 {min(w0,h0)} ×{scale} 超分" if (zh and scale > 1) else (f"Short {min(w0,h0)} ×{scale} SR" if scale > 1 else f"{w0}×{h0}")
    d.text((lx + 28, 240), sz_lbl, fill=(17, 24, 39), font=f_lbl)
    d.rounded_rectangle([lx + 188, 232, lx + lw - 18, 264], radius=8, fill=(243, 244, 246), outline=(229, 231, 235))
    d.rounded_rectangle([lx + 190, 234, lx + 270, 262], radius=6, fill=(255, 255, 255))
    d.text((lx + 204, 241), "镜像模糊" if zh else "Mirror blur", fill=(17, 24, 39), font=f_small)
    d.text((lx + 282, 241), "居中裁剪" if zh else "Center crop", fill=(107, 114, 128), font=f_small)
    d.text((lx + 18, 274), f"等比缩放并 32 对齐，输出 {ow} × {oh}。" if zh else f"Scaled & 32-aligned, output {ow} × {oh}.", fill=(107, 114, 128), font=f_small)

    d.rounded_rectangle([lx, 316, lx + lw, 668], radius=14, fill=(255, 255, 255), outline=(229, 231, 235))
    d.text((lx + 18, 330), "对话" if zh else "Dialogue", fill=(17, 24, 39), font=f_card_h)
    d.text((lx + 18, 358), "对话语言" if zh else "Language", fill=(107, 114, 128), font=f_small)
    d.text((lx + 168, 358), "对话音色" if zh else "Voice", fill=(107, 114, 128), font=f_small)
    d.rounded_rectangle([lx + 18, 376, lx + 156, 406], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    d.text((lx + 28, 384), lang_cfg["lang_label"], fill=(17, 24, 39), font=f_lbl)
    d.rounded_rectangle([lx + 168, 376, lx + lw - 18, 406], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    d.text((lx + 178, 384), lang_cfg["voice_label"], fill=(17, 24, 39), font=f_lbl)
    d.text((lx + 18, 418), "对话模型" if zh else "LLM Model", fill=(107, 114, 128), font=f_small)
    d.rounded_rectangle([lx + 18, 436, lx + 266, 466], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    d.text((lx + 28, 444), "场景对话脚本（本地语音）" if zh else "Scene Dialogue (Local TTS)", fill=(17, 24, 39), font=f_lbl)
    d.rounded_rectangle([lx + 276, 436, lx + lw - 18, 466], radius=8, fill=(255, 255, 255), outline=(209, 213, 219))
    d.text((lx + 288, 444), "+ 配置模型" if zh else "+ Models", fill=(55, 65, 81), font=f_lbl)

    d.rounded_rectangle([lx + 18, 480, lx + lw - 18, 516], radius=10, fill=(99, 102, 241))
    bt = "对话中 · 点击静音" if zh else "Live · Mute"
    bb = d.textbbox((0, 0), bt, font=f_btn)
    d.text((lx + (lw - (bb[2] - bb[0])) // 2, 490), bt, fill=(255, 255, 255), font=f_btn)

    d.text((lx + 20, 532), lang_cfg["user_name"], fill=(99, 102, 241), font=f_lbl)
    u_show = user_text or ("说一句开始对话" if zh else "Say something to start")
    for i, line in enumerate(wrap_text(d, u_show, f_val, lw - 86)[:2]):
        d.text((lx + 64, 531 + i * 19), line, fill=(17, 24, 39) if user_text else (156, 163, 175), font=f_val)

    d.line([lx + 18, 578, lx + lw - 18, 578], fill=(243, 244, 246), width=1)
    d.text((lx + 20, 590), lang_cfg["avatar_name"], fill=(79, 70, 229), font=f_lbl)
    a_show = ("等你说完" if zh else "Listening...") if status == "listening" else (
        ("正在生成回复..." if zh else "Generating reply...") if status == "thinking" else (
            avatar_text or ("说一句开始对话" if zh else "Say something to start")))
    a_col = (17, 24, 39) if (status not in ("listening", "thinking") and avatar_text) else (156, 163, 175)
    for i, line in enumerate(wrap_text(d, a_show, f_val, lw - 86)[:3]):
        d.text((lx + 64, 589 + i * 19), line, fill=a_col, font=f_val)

    d.rounded_rectangle([lx, 682, lx + lw, 754], radius=12, fill=(255, 255, 255), outline=(229, 231, 235))
    d.text((lx + 16, 694), em["title_zh"] if zh else em["title_en"], fill=(17, 24, 39), font=f_lbl)
    d.text((lx + 16, 718), f"480×{scale}: {em['fps_str']}  ·  VRAM: {em['vram_str']}", fill=(79, 70, 229), font=f_mono)

    vw, vh, vx, vy = 474, 632, 590, 72
    d.rounded_rectangle([vx - 2, vy - 2, vx + vw + 2, vy + vh + 2], radius=18, fill=(229, 231, 235))
    d.rounded_rectangle([vx - 30, 718, vx + vw + 30, 754], radius=12, fill=(255, 255, 255), outline=(229, 231, 235))
    d.text((vx - 12, 728), ">  时延明细" if zh else ">  Latency", fill=(55, 65, 81), font=f_lbl)
    lat_val = em["ttff_str"] if has_replied else "—"
    lat_txt = f"首帧延迟 {lat_val}  ·  {em['fps_str']}" if zh else f"TTFF {lat_val}  ·  {em['fps_str']}"
    lb = d.textbbox((0, 0), lat_txt, font=f_small)
    d.text((vx + vw + 14 - (lb[2] - lb[0]), 729), lat_txt, fill=(107, 114, 128), font=f_small)
    return np.asarray(img, dtype=np.uint8), (vx, vy, vw, vh)


def apply_video_overlays(frame_rgb: np.ndarray, lang: str, status: str, avatar_name: str, res_label: str) -> np.ndarray:
    im = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    zh = (lang == "zh")
    f_sm, f_mn = font_for(lang, 12), get_font(FONT_LATIN, 12)
    st_lbl, dot = {
        "listening": ("正在听" if zh else "Hearing you", (52, 211, 153, 255)),
        "thinking": ("思考中..." if zh else "Thinking...", (251, 191, 36, 255)),
        "speaking": (f"{avatar_name}正在说" if zh else "Speaking", (52, 211, 153, 255)),
        "ready": ("就绪" if zh else "Ready", (251, 191, 36, 255)),
    }[status]
    sb = d.textbbox((0, 0), st_lbl, font=f_sm)
    d.rounded_rectangle([14, 14, 44 + (sb[2] - sb[0]), 40], radius=13, fill=(17, 24, 39, 145))
    d.ellipse([24, 24, 30, 30], fill=dot)
    d.text((36, 20), st_lbl, fill=(255, 255, 255, 240), font=f_sm)
    rb = d.textbbox((0, 0), res_label, font=f_mn)
    h = im.size[1]
    d.rounded_rectangle([14, h - 38, 36 + (rb[2] - rb[0]), h - 14], radius=8, fill=(17, 24, 39, 145))
    d.text((25, h - 33), res_label, fill=(243, 244, 246, 235), font=f_mn)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"), dtype=np.uint8)


def render_3in1(lang: str, lang_cfg: dict, engines_meta: list[dict], gpu_info: dict, status: str, turn_idx: int, user_text: str, avatar_text: str, w0: int, h0: int, scale: int):
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    zh = (lang == "zh")
    ow, oh = w0 * scale, h0 * scale
    gpu_tag = f"{gpu_info['name'].replace('NVIDIA GeForce ', '')} ({gpu_info['sm'].upper()}, {gpu_info['vram_gib']:.0f} GB)"

    f_title, f_sub = font_for(lang, 24, bold=True), font_for(lang, 14)
    f_eng, f_eng_sub = font_for(lang, 20, bold=True), font_for(lang, 13)
    f_metric, f_mlbl = get_font(FONT_MONO, 15), font_for(lang, 12)
    f_dial, f_dlbl = font_for(lang, 20), font_for(lang, 15, bold=True)

    d.rectangle([0, 0, W, 78], fill=(20, 25, 34))
    d.line([0, 78, W, 78], fill=(48, 54, 61), width=1)
    d.rounded_rectangle([32, 22, 62, 52], radius=7, fill=(99, 102, 241))
    d.rectangle([40, 28, 45, 46], fill=(255, 255, 255)); d.rectangle([40, 41, 54, 46], fill=(255, 255, 255))
    d.text((76, 16), f"LocAvatar · {min(w0,h0)}×{scale} ({ow}×{oh}) 实时数字人三引擎同屏对比" if zh else f"LocAvatar · {min(w0,h0)}×{scale} ({ow}×{oh}) 3-Engine Live Avatar Comparison", fill=(230, 237, 243), font=f_title)
    d.text((76, 48), f"角色：locavatar-char-01 (3:4)  ·  同一输入人像与 48 kHz 本地语音  ·  测试平台：{gpu_tag}" if zh else f"Portrait: locavatar-char-01 (3:4)  ·  Identical portrait & 48 kHz local TTS  ·  GPU: {gpu_tag}", fill=(139, 148, 158), font=f_sub)

    st_lbl, dot = {
        "listening": (f"第 {turn_idx}/3 轮 · 用户发言中" if zh else f"Turn {turn_idx}/3 · Hearing User", (63, 185, 80)),
        "thinking": (f"第 {turn_idx}/3 轮 · 思考回复中" if zh else f"Turn {turn_idx}/3 · Thinking", (210, 153, 34)),
        "speaking": (f"第 {turn_idx}/3 轮 · {lang_cfg['avatar_name']}实时回复中" if zh else f"Turn {turn_idx}/3 · {lang_cfg['avatar_name']} Speaking", (88, 166, 255)),
        "ready": ("待机就绪" if zh else "Idle / Ready", (139, 148, 158)),
    }[status]
    sb = d.textbbox((0, 0), st_lbl, font=f_sub)
    sw = (sb[2] - sb[0]) + 42
    sx0 = W - 32 - sw
    d.rounded_rectangle([sx0, 22, W - 32, 56], radius=17, fill=(28, 35, 48), outline=(48, 54, 61))
    d.ellipse([sx0 + 14, 34, sx0 + 24, 44], fill=dot)
    d.text((sx0 + 32, 30), st_lbl, fill=(230, 237, 243), font=f_sub)

    # GitHub pill neatly left of status pill
    tb = d.textbbox((0, 0), GITHUB_TEXT, font=f_metric)
    gpw = (tb[2] - tb[0]) + 46
    gx1 = sx0 - 16; gx0 = gx1 - gpw
    d.rounded_rectangle([gx0, 21, gx1, 57], radius=18, fill=(28, 35, 52), outline=(99, 102, 241), width=2)
    d.ellipse([gx0 + 13, 31, gx0 + 29, 47], fill=(99, 102, 241))
    d.text((gx0 + 17, 32), "G", fill=(255, 255, 255), font=get_font(FONT_LATIN_BOLD, 11))
    d.text((gx0 + 36, 31), GITHUB_TEXT, fill=(199, 210, 254), font=f_metric)

    col_xs = [32, 662, 1292]
    card_w, card_y0, card_y1, vw, vh, vy = 596, 94, 964, 576, 768, 186
    boxes = []
    for cx, em in zip(col_xs, engines_meta):
        d.rounded_rectangle([cx, card_y0, cx + card_w, card_y1], radius=16, fill=(22, 27, 34), outline=(48, 54, 61), width=2)
        d.rounded_rectangle([cx + 12, card_y0 + 10, cx + 18, card_y0 + 78], radius=3, fill=em["accent"])
        d.text((cx + 30, card_y0 + 12), em["title_zh"] if zh else em["title_en"], fill=(240, 246, 252), font=f_eng)
        d.text((cx + 30, card_y0 + 40), em["sub_zh"] if zh else em["sub_en"], fill=(139, 148, 158), font=f_eng_sub)
        my = card_y0 + 14
        d.rounded_rectangle([cx + 356, my, cx + 474, my + 56], radius=10, fill=(13, 17, 23), outline=(48, 54, 61))
        d.text((cx + 366, my + 6), f"{min(w0,h0)}×{scale} FPS", fill=(139, 148, 158), font=f_mlbl)
        d.text((cx + 366, my + 26), em["fps_str"], fill=em["accent"], font=f_metric)
        d.rounded_rectangle([cx + 482, my, cx + card_w - 12, my + 56], radius=10, fill=(13, 17, 23), outline=(48, 54, 61))
        d.text((cx + 492, my + 6), "峰值显存" if zh else "Peak VRAM", fill=(139, 148, 158), font=f_mlbl)
        d.text((cx + 492, my + 26), em["vram_str"], fill=(230, 237, 243), font=f_metric)
        boxes.append((cx + 10, vy, vw, vh))

    d.rounded_rectangle([32, 980, W - 32, 1064], radius=14, fill=(22, 27, 34), outline=(48, 54, 61))
    if status == "listening" and user_text:
        sp, sp_col, line_txt = lang_cfg["user_name"], (121, 192, 255), user_text
    elif status == "speaking" and avatar_text:
        sp, sp_col, line_txt = lang_cfg["avatar_name"], (163, 113, 247), avatar_text
    elif status == "thinking" and user_text:
        sp, sp_col, line_txt = lang_cfg["user_name"], (210, 153, 34), user_text
    else:
        sp, sp_col = "LocAvatar", (139, 148, 158)
        line_txt = f"实时语音数字人 · 三引擎同步展示（{w0}×{h0} → {ow}×{oh} NanoVSR {scale}×）" if zh else f"Real-time Interactive Avatar · 3-Engine Synced Showcase ({w0}×{h0} → {ow}×{oh} NanoVSR {scale}×)"
    pb = d.textbbox((0, 0), sp, font=f_dlbl)
    pw = (pb[2] - pb[0]) + 28
    d.rounded_rectangle([54, 1004, 54 + pw, 1040], radius=10, fill=(33, 38, 45), outline=sp_col)
    d.text((68, 1012), sp, fill=sp_col, font=f_dlbl)
    d.text((74 + pw, 1009), line_txt, fill=(240, 246, 252), font=f_dial)
    return np.asarray(img, dtype=np.uint8), boxes


def encode_mp4(out_mp4: Path, width: int, height: int, audio_wav: Path, frames_iter) -> None:
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
        "-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ], stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames_iter:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_mp4}")


def compose_all(out_dir: Path, portrait: Path, manifest: dict, raw_metrics: dict, langs: list[str], w0: int, h0: int, scale: int, gpu_info: dict) -> None:
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    portrait_img = Image.open(portrait).convert("RGB")
    ow, oh = w0 * scale, h0 * scale
    res_label = f"{ow} × {oh}  {FPS} fps"
    eids = [e for e in ("s3", "realita_h3", "orig_h3") if e in raw_metrics]

    def make_meta(eid: str) -> dict:
        m = raw_metrics[eid]
        speak = [v for k, v in m["clips"].items() if k != "idle"]
        avg_fps = statistics.mean(c["fps"] for c in speak)
        avg_ttff = statistics.mean(c["ttff_s"] for c in speak)
        max_vram = max(c["peak_vram_mib"] for c in speak) / 1024.0
        if eid == "s3":
            cm_zh, cm_en = m.get("cache_mode", "MXFP8"), m.get("cache_mode_en", "MXFP8")
            return {
                "id": "s3", "title_zh": "Vidu S3 (Avatar Mini INT4)", "title_en": "Vidu S3 (Avatar Mini INT4)",
                "sub_zh": f"{cm_zh} + Sage + {scale}× NanoVSR", "sub_en": f"{cm_en} + Sage + {scale}× SR",
                "badge_zh": f"Vidu S3 · {min(w0,h0)}×{scale}", "badge_en": f"Vidu S3 · {min(w0,h0)}×{scale}",
                "color_bg": (219, 234, 254), "color_fg": (29, 78, 216), "accent": (56, 139, 253),
                "avg_fps": avg_fps, "avg_ttff": avg_ttff, "max_vram": max_vram,
                "fps_str": f"{avg_fps:.1f} fps", "ttff_str": f"{avg_ttff:.2f}s", "vram_str": f"{max_vram:.1f} GiB",
                "mode_zh": "流式实时", "mode_en": "Streaming",
            }
        if eid == "realita_h3":
            avg_1x = statistics.mean(c.get("steady_fps_1x", c["fps"]) for c in speak)
            vae_l = m.get("vae", "Sol-24L")
            dtag = m.get("dit_tag", "NVFP4")
            return {
                "id": "realita_h3", "title_zh": f"Realita H3 ({vae_l} VAE)", "title_en": f"Realita H3 ({vae_l} VAE)",
                "sub_zh": f"{dtag} + {vae_l} + {scale}× SR (1x {avg_1x:.1f}fps)",
                "sub_en": f"{dtag} + {vae_l} + {scale}× SR (1x {avg_1x:.1f}fps)",
                "badge_zh": f"Realita H3 · {vae_l}", "badge_en": f"Realita H3 · {vae_l}",
                "color_bg": (243, 232, 255), "color_fg": (126, 34, 206), "accent": (163, 113, 247),
                "avg_fps": avg_fps, "avg_ttff": avg_ttff, "max_vram": max_vram, "avg_1x": avg_1x,
                "fps_str": f"{avg_fps:.1f} fps", "ttff_str": f"{avg_ttff:.2f}s", "vram_str": f"{max_vram:.1f} GiB",
                "mode_zh": "流式实时", "mode_en": "Streaming",
            }
        vae_l = m.get("vae", "Sol-24L")
        return {
            "id": "orig_h3", "title_zh": "原版 H3 (Pi-H3 2-step DWD)", "title_en": "Orig H3 (Pi-H3 2-step DWD)",
            "sub_zh": f"Ref2VA NVFP4 + {vae_l} + {scale}× NanoVSR",
            "sub_en": f"Ref2VA NVFP4 + {vae_l} + {scale}× NanoVSR",
            "badge_zh": "原版 H3 · Pi2 DWD", "badge_en": "Orig H3 · Pi2 DWD",
            "color_bg": (254, 243, 199), "color_fg": (180, 83, 9), "accent": (210, 153, 34),
            "avg_fps": avg_fps, "avg_ttff": avg_ttff, "max_vram": max_vram,
            "fps_str": f"{avg_fps:.1f} fps", "ttff_str": f"{avg_ttff:.2f}s", "vram_str": f"{max_vram:.1f} GiB",
            "mode_zh": "整段生成", "mode_en": "Full-clip",
        }

    engines_meta = [make_meta(e) for e in eids]
    meta_by_id = {em["id"]: em for em in engines_meta}
    mask_single = make_rounded_mask(474, 632, 16)
    mask_3in1 = make_rounded_mask(576, 768, 12)

    idle_s, idle_3 = {}, {}
    for eid in eids:
        ci = raw_metrics[eid]["clips"]["idle"]
        pp = make_pingpong(load_rgb_clip(Path(ci["rgb"]), int(ci["frames"]), ow, oh))
        idle_s[eid] = resize_clip(pp, 474, 632)
        if len(eids) == 3:
            idle_3[eid] = resize_clip(pp, 576, 768)

    summary = {"gpu": gpu_info, "base_size": [w0, h0], "output_size": [ow, oh], "scale": scale, "engines": engines_meta, "languages": {}}
    for lang in langs:
        lcfg = manifest[lang]
        segs, total_f, mix = build_timeline(lcfg)
        mix_wav = out_dir / "audio" / f"dialogue_mix_{lang}.wav"
        write_wav_f32(mix_wav, mix)

        streams_s, streams_3 = {}, {}
        for eid in eids:
            tc_s, tc_3 = {}, {}
            for t in lcfg["turns"]:
                ci = raw_metrics[eid]["clips"][f"{lang}_{t['id']}"]
                raw = load_rgb_clip(Path(ci["rgb"]), int(ci["frames"]), ow, oh)
                tc_s[t["id"]] = resize_clip(raw, 474, 632)
                if len(eids) == 3:
                    tc_3[t["id"]] = resize_clip(raw, 576, 768)
            streams_s[eid] = build_engine_stream(segs, total_f, idle_s[eid], tc_s)
            if len(eids) == 3:
                streams_3[eid] = build_engine_stream(segs, total_f, idle_3[eid], tc_3)

        single_files = {}
        for eid in eids:
            em = meta_by_id[eid]
            out_mp4 = videos_dir / f"char01_{eid}_{lang}_{min(w0,h0)}x{scale}_ui.mp4"
            seg_tpls = []
            has_rep = False
            for seg in segs:
                if seg["kind"] == "avatar":
                    has_rep = True
                bg, box = render_single_ui(lang, lcfg, em, portrait_img, seg["status"], seg["user_text"], seg["avatar_text"], has_rep, w0, h0, scale)
                seg_tpls.append((seg, bg, box))
            st = streams_s[eid]

            def gen_s():
                for seg, bg, (vx, vy, vw, vh) in seg_tpls:
                    bg_roi = bg[vy : vy + vh, vx : vx + vw].astype(np.float32) * (1.0 - mask_single)
                    for fi in range(seg["start"], seg["end"]):
                        canvas = bg.copy()
                        vf = apply_video_overlays(st[fi], lang, seg["status"], lcfg["avatar_name"], res_label)
                        canvas[vy : vy + vh, vx : vx + vw] = (vf.astype(np.float32) * mask_single + bg_roi).astype(np.uint8)
                        yield canvas

            encode_mp4(out_mp4, 1200, 780, mix_wav, gen_s())
            single_files[eid] = str(out_mp4.relative_to(out_dir))
            print(f"[UI MP4] {out_mp4.name} ({out_mp4.stat().st_size/1024**2:.1f} MB)", flush=True)

        cmp_rel = ""
        if len(eids) == 3:
            cmp_mp4 = videos_dir / f"char01_compare_3in1_{lang}_{min(w0,h0)}x{scale}.mp4"
            cmp_tpls = [(seg, *render_3in1(lang, lcfg, engines_meta, gpu_info, seg["status"], seg["turn_idx"], seg["user_text"], seg["avatar_text"], w0, h0, scale)) for seg in segs]

            def gen_3():
                for seg, bg, boxes in cmp_tpls:
                    rois = [bg[by : by + bh, bx : bx + bw].astype(np.float32) * (1.0 - mask_3in1) for (bx, by, bw, bh) in boxes]
                    for fi in range(seg["start"], seg["end"]):
                        canvas = bg.copy()
                        for idx_e, eid in enumerate(eids):
                            bx, by, bw, bh = boxes[idx_e]
                            canvas[by : by + bh, bx : bx + bw] = (streams_3[eid][fi].astype(np.float32) * mask_3in1 + rois[idx_e]).astype(np.uint8)
                        yield canvas

            encode_mp4(cmp_mp4, 1920, 1080, mix_wav, gen_3())
            cmp_rel = str(cmp_mp4.relative_to(out_dir))
            print(f"[3-in-1] {cmp_mp4.name} ({cmp_mp4.stat().st_size/1024**2:.1f} MB)", flush=True)

        summary["languages"][lang] = {
            "duration_s": round(total_f / FPS, 2),
            "compare_mp4": cmp_rel,
            "single_mp4s": single_files,
            "turns": [{"user": t["user"], "avatar": t["avatar"], "user_s": t["user_s"], "avatar_s": t["avatar_s"]} for t in lcfg["turns"]],
        }

    (out_dir / "portrait.jpg").write_bytes(portrait.read_bytes())
    (out_dir / "showcase_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_html(out_dir, summary, gpu_info)


def write_html(out_dir: Path, summary: dict, gpu_info: dict) -> None:
    ver = int(time.time())
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    w0, h0 = summary["base_size"]
    ow, oh = summary["output_size"]
    scale = summary["scale"]
    gpu_label = f"{gpu_info['name']} ({gpu_info['sm']}, {gpu_info['vram_gib']:.0f} GB)"
    engines = summary["engines"]

    rows = []
    for em in engines:
        cls = "ok-rt" if em["avg_fps"] >= 24.0 else ""
        rows.append(
            f"<tr><td><span class='badge {em['id']}'>{html.escape(em['title_zh'])}</span></td>"
            f"<td class='muted'>{html.escape(em['sub_zh'])}</td>"
            f"<td class='num {cls}'><b>{em['avg_fps']:.2f} fps</b></td>"
            f"<td class='num'>{em['ttff_str']}</td>"
            f"<td class='num'><b>{em['vram_str']}</b></td>"
            f"<td>{em['mode_zh']}</td></tr>"
        )

    secs = []
    for lang, linfo in summary["languages"].items():
        ltitle = "中文实时对话案例（中文界面 + 中文语音）" if lang == "zh" else "English Live Dialogue Showcase (EN UI + EN Voice)"
        lsub = "角色：阿辰（Junhao 男声）× 用户（Lingyu 女声）· 雨夜书房咖啡场景" if lang == "zh" else "Character: Ethan (Nathan Male) × User (Bella Female) · Rainy-Night Study & Coffee"
        cmp_html = (
            f"<div class='cmp-box'><div class='box-title'>🎬 三引擎同屏对比视频（1920×1080 · 标注模型 / {min(w0,h0)}×{scale} FPS / 峰值显存 / GitHub）</div>"
            f"<video class='cmp-video' controls preload='metadata' playsinline src='{html.escape(linfo['compare_mp4'])}?v={ver}'></video></div>"
            if linfo.get("compare_mp4") else ""
        )
        cards = []
        for em in engines:
            eid = em["id"]
            src = f"{linfo['single_mp4s'][eid]}?v={ver}"
            cards.append(
                f"<div class='eng-card' data-eng='{eid}'><div class='eng-hdr'>"
                f"<span class='badge {eid}'>{html.escape(em['title_zh'] if lang == 'zh' else em['title_en'])}</span>"
                f"<span class='pill-metric'>{em['fps_str']} · {em['vram_str']}</span></div>"
                f"<video controls preload='metadata' playsinline src='{html.escape(src)}'></video>"
                f"<div class='eng-foot'>{html.escape(em['sub_zh'] if lang == 'zh' else em['sub_en'])} · TTFF {em['ttff_str']}</div></div>"
            )
        secs.append(
            f"<section class='sec' id='sec-{lang}'><h2>{html.escape(ltitle)} <span class='dur-tag'>{linfo['duration_s']:.1f}s</span></h2>"
            f"<div class='muted'>{html.escape(lsub)}</div>{cmp_html}"
            f"<div class='sync-block'><div class='sync-hdr'><span class='box-title'>🖥️ 独立完整 LocAvatar 界面视频（1200×780 · 三引擎帧级同步）</span>"
            f"<div class='ctrls'><button type='button' class='sbtn' data-act='toggle'>▶ 同步播放三引擎</button>"
            f"<button type='button' class='sbtn' data-act='restart'>↺ 重头同步</button>"
            f"<button type='button' class='sbtn' data-act='audio' data-audio='{engines[0]['id']}'>🔊 音轨:{engines[0]['id']}</button></div></div>"
            f"<div class='grid-3'>{''.join(cards)}</div></div></section>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LocAvatar 实时数字人案例对比 — locavatar-char-01 ({min(w0,h0)}×{scale} · {html.escape(gpu_label)})</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#e6edf3;--mu:#8b949e;--s3:#388bfd;--rh3:#a371f7;--oh3:#d29922;--ok:#3fb950;}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;line-height:1.55}}
header{{padding:24px 28px;border-bottom:1px solid var(--bd);background:linear-gradient(135deg,#101726,#161b22)}}
header h1{{margin:0 0 6px;font-size:23px;display:flex;align-items:center;gap:12px;flex-wrap:wrap}}
.gh-link{{font-size:13px;font-family:monospace;color:#c7d2fe;text-decoration:none;background:#1c2334;border:1px solid #6366f1;padding:4px 12px;border-radius:999px}}
main{{max-width:1760px;margin:0 auto;padding:22px}}
.hero{{display:flex;gap:22px;align-items:stretch;flex-wrap:wrap;background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:18px;margin-bottom:22px}}
.hero img{{height:220px;border-radius:10px;border:1px solid var(--bd)}} .hero-info{{flex:1;min-width:340px}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}} th,td{{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:left}}
th{{color:var(--mu);background:#121720}} .num{{text-align:right;font-variant-numeric:tabular-nums}} .ok-rt{{color:var(--ok)}} .muted{{color:var(--mu);font-size:12px}}
.badge{{display:inline-block;padding:2px 9px;border-radius:5px;font-size:12px;font-weight:700;color:#fff}}
.badge.s3{{background:var(--s3)}} .badge.realita_h3{{background:var(--rh3)}} .badge.orig_h3{{background:var(--oh3);color:#0d1117}}
.sec{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:18px;margin-bottom:24px}}
.sec h2{{margin:0 0 4px;font-size:20px}} .dur-tag{{font-size:13px;color:#79c0ff;background:#1f2937;padding:2px 8px;border-radius:6px;margin-left:6px}}
.box-title{{font-size:14px;font-weight:600;color:#c9d1d9;margin-bottom:10px}}
.cmp-box,.sync-block{{background:#0d1117;border:1px solid var(--bd);border-radius:10px;padding:14px;margin-top:14px}}
.cmp-video{{width:100%;max-height:640px;background:#000;border-radius:8px;display:block}}
.sync-hdr{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px}}
.sbtn{{background:#21262d;color:var(--tx);border:1px solid var(--bd);border-radius:7px;padding:6px 12px;font-size:12px;cursor:pointer}}
.sbtn.playing{{background:#1f6feb;border-color:#388bfd}}
.grid-3{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}} @media(max-width:1100px){{.grid-3{{grid-template-columns:1fr}}}}
.eng-card{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px}}
.eng-hdr{{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;flex-wrap:wrap}}
.pill-metric{{font-family:monospace;font-size:12px;color:#79c0ff;font-weight:700}} .eng-card video{{width:100%;background:#000;border-radius:6px;display:block}}
.eng-foot{{font-size:11px;color:var(--mu);margin-top:6px}}
</style></head><body>
<header>
  <h1><span>LocAvatar 实时数字人中英对话案例对比 · <code>locavatar-char-01</code> ({min(w0,h0)}×{scale})</span>
  <a class="gh-link" href="https://github.com/locraftapp/locavatar" target="_blank" rel="noopener">{GITHUB_TEXT}</a></h1>
  <div class="muted">输出分辨率：{w0}×{h0} → <b>{ow}×{oh}</b> ({scale}× NanoVSR) · 测试卡：{html.escape(gpu_label)} · 生成时间：{now_str}</div>
</header>
<main>
  <div class="hero"><img src="portrait.jpg?v={ver}" alt="portrait" /><div class="hero-info">
    <div class="box-title">测试基准汇总（{w0}×{h0} → {ow}×{oh}，回复均值）</div>
    <table><thead><tr><th>引擎</th><th>配置明细</th><th class="num">{min(w0,h0)}×{scale} 吞吐 (FPS)</th><th class="num">首帧 TTFF</th><th class="num">峰值显存</th><th>运行模式</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table>
  </div></div>
  {''.join(secs)}
</main>
<script>
document.querySelectorAll('.sync-block').forEach(b=>{{
  const vids=()=>Array.from(b.querySelectorAll('.grid-3 video'));
  const applyAud=(m)=>b.querySelectorAll('.eng-card').forEach(c=>{{const v=c.querySelector('video');if(v)v.muted=(m==='mute'||c.dataset.eng!==m);}});
  let syncing=false;
  vids().forEach(v=>v.addEventListener('seeked',()=>{{if(syncing)return;syncing=true;const t=v.currentTime;vids().forEach(o=>{{if(o!==v&&Math.abs(o.currentTime-t)>0.08)try{{o.currentTime=t;}}catch(_){{}}}});setTimeout(()=>syncing=false,80);}}));
  b.addEventListener('click',async ev=>{{
    const btn=ev.target.closest('.sbtn'); if(!btn) return;
    const vs=vids(), ab=b.querySelector('[data-act="audio"]'), mode=ab?ab.dataset.audio:'s3';
    if(btn.dataset.act==='toggle'){{
      if(vs.some(v=>!v.paused&&!v.ended)){{vs.forEach(v=>v.pause());btn.textContent='▶ 同步播放三引擎';btn.classList.remove('playing');}}
      else{{applyAud(mode);const t=Math.min(...vs.map(v=>v.ended?0:v.currentTime));vs.forEach(v=>{{try{{v.currentTime=t;}}catch(_){{}}}});await Promise.all(vs.map(v=>v.play().catch(()=>{{}})));btn.textContent='⏸ 暂停同步';btn.classList.add('playing');}}
    }} else if(btn.dataset.act==='restart'){{
      applyAud(mode);vs.forEach(v=>v.currentTime=0);await Promise.all(vs.map(v=>v.play().catch(()=>{{}})));
      const tgl=b.querySelector('[data-act="toggle"]');if(tgl){{tgl.textContent='⏸ 暂停同步';tgl.classList.add('playing');}}
    }} else if(btn.dataset.act==='audio'){{
      const ord=['realita_h3','s3','orig_h3','mute'];const nxt=ord[(ord.indexOf(mode)+1)%ord.length];
      btn.dataset.audio=nxt;btn.textContent=nxt==='mute'?'🔇 静音':'🔊 音轨:'+nxt;applyAud(nxt);
    }}
  }});
}});
</script></body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"[HTML] Wrote {out_dir / 'index.html'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, default=REPO_ROOT / "assets" / "demo" / "locavatar-char-01.jpg")
    ap.add_argument("--out-dir", type=Path, default=default_benchmark_dir() / "char01_showcase")
    ap.add_argument("--s3-models", type=Path, default=default_s3_models())
    ap.add_argument("--h3-models", type=Path, default=default_h3_models())
    ap.add_argument("--orig-h3-dit", type=Path, default=default_orig_h3_dit())
    ap.add_argument("--s3-bin", type=Path, default=None)
    ap.add_argument("--h3-daemon-bin", type=Path, default=None)
    ap.add_argument("--h3-gen-bin", type=Path, default=None)
    ap.add_argument("--weight-cache", type=Path, default=REPO_ROOT / "runs" / "weight-cache")
    ap.add_argument("--short-side", type=int, default=480)
    ap.add_argument("--scale", type=int, choices=(1, 2), default=2)
    ap.add_argument("--h3-vae", choices=("sol24", "fast8", "full", "auto"), default="auto")
    ap.add_argument("--engines", default="s3,realita_h3,orig_h3", help="Comma-separated: s3,realita_h3,orig_h3")
    ap.add_argument("--langs", default="zh,en", help="Comma-separated: zh,en")
    ap.add_argument("--force", action="store_true", help="Re-generate all audio and engine clips")
    ap.add_argument("--compose-only", action="store_true", help="Skip generation; only compose videos and HTML")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw RGB clips/scratch after encoding MP4s")
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    portrait = args.image.expanduser().resolve()
    assert portrait.is_file(), f"Portrait not found: {portrait}"

    gpu_info = detect_gpu_info()
    w0, h0 = compute_base_size(portrait, args.short_side)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    engines = [x.strip() for x in args.engines.split(",") if x.strip()]
    print(f"=== LocAvatar Char-01 Showcase | GPU={gpu_info['name']} ({gpu_info['sm']}, {gpu_info['vram_gib']:.0f} GB) | {w0}x{h0} -> {w0*args.scale}x{h0*args.scale} ===", flush=True)

    manifest = synthesize_dialogue_audio(out_dir, args.s3_models.expanduser().resolve(), langs, force=args.force)

    raw_metrics = {}
    if args.compose_only:
        for eid in engines:
            raw_metrics[eid] = json.loads((out_dir / "clips" / eid / "metrics.json").read_text(encoding="utf-8"))
    else:
        if "s3" in engines:
            s3_bin = find_repo_binary("vidu_generate", args.s3_bin, gpu_info)
            raw_metrics["s3"] = run_s3_clips(
                out_dir, portrait, w0, h0, args.scale, manifest, langs,
                args.s3_models.expanduser().resolve(), s3_bin, args.weight_cache.expanduser().resolve(),
                gpu_info, force=args.force,
            )
        if "realita_h3" in engines:
            daemon_bin = find_repo_binary("h3_stream_daemon", args.h3_daemon_bin, gpu_info)
            raw_metrics["realita_h3"] = run_realita_h3_clips(
                out_dir, portrait, w0, h0, args.scale, manifest, langs,
                args.h3_models.expanduser().resolve(), daemon_bin, args.h3_vae,
                gpu_info, force=args.force,
            )
        if "orig_h3" in engines:
            gen_bin = find_repo_binary("h3_generate", args.h3_gen_bin, gpu_info)
            raw_metrics["orig_h3"] = run_orig_h3_clips(
                out_dir, portrait, w0, h0, args.scale, manifest, langs,
                args.h3_models.expanduser().resolve(), args.orig_h3_dit.expanduser().resolve(),
                gen_bin, args.h3_vae, gpu_info, force=args.force,
            )

    compose_all(out_dir, portrait, manifest, raw_metrics, langs, w0, h0, args.scale, gpu_info)

    if not args.keep_raw:
        for p in [out_dir / "clips", out_dir / "scratch_s3", out_dir / "scratch_realita_h3", out_dir / "scratch_orig_h3"]:
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
    print(f"=== ALL DONE! Open {out_dir / 'index.html'} ===", flush=True)


if __name__ == "__main__":
    main()
