#!/usr/bin/env python3
"""Render crisp 1600x960 LocAvatar Web Demo UI showcase videos (EN & ZH)
for Joi C1-Avatar Turbo 540p Real-Time on a single RTX 4090, plus README poster thumbnails.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
JOI_BASE = Path("/mnt/WujieAITeam/private/zgp/locraft/locavatar/Joi-C1-Avatar")
OUT_DIR = JOI_BASE / "showcase_demos"
DOCS_IMG_DIR = REPO_ROOT / "docs" / "images"

W, H = 1600, 960
FPS = 24
SR = 32000

FONT_EN_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_EN_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_ZH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(lang: str, size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        path = FONT_MONO
    elif lang == "zh":
        path = FONT_ZH
    else:
        path = FONT_EN_BOLD if bold else FONT_EN_REG
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int, max_lines: int = 4) -> list[str]:
    lines: list[str] = []
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        cur = ""
        for ch in text:
            if draw.textlength(cur + ch, font=font) <= max_w:
                cur += ch
            else:
                lines.append(cur)
                cur = ch
                if len(lines) >= max_lines:
                    break
        if cur and len(lines) < max_lines:
            lines.append(cur)
    else:
        words = text.split()
        cur = ""
        for w in words:
            cand = (cur + " " + w).strip()
            if draw.textlength(cand, font=font) <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
                if len(lines) >= max_lines:
                    break
        if cur and len(lines) < max_lines:
            lines.append(cur)
    if len(lines) == max_lines and len(text) > sum(len(x) for x in lines) + 2:
        lines[-1] = lines[-1][:-3].rstrip() + "..."
    return lines


def load_video_frames(path: Path, n_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while len(frames) < n_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to read frames from {path}")
    while len(frames) < n_frames:
        frames.append(frames[-1])
    return frames


def load_audio_32k_stereo(path: Path, n_samples: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vn", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
    if len(arr) < n_samples:
        pad = np.zeros((n_samples - len(arr), 2), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    else:
        arr = arr[:n_samples]
    # Gentle 40ms fade-in/out to prevent clicks between clips
    fade = min(int(0.04 * SR), n_samples // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    return arr


def fit_cover_pil(img: Image.Image, tw: int, th: int) -> Image.Image:
    sw, sh = img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    im = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def rounded_paste(canvas: Image.Image, img: Image.Image, x: int, y: int, radius: int, border_color: tuple[int, int, int] | None = None, border_w: int = 2) -> None:
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    canvas.paste(img, (x, y), mask)
    if border_color is not None:
        cd = ImageDraw.Draw(canvas)
        cd.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=radius, outline=border_color, width=border_w)


def draw_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: ImageFont.FreeTypeFont,
              bg: tuple[int, int, int], fg: tuple[int, int, int],
              outline: tuple[int, int, int] | None = None, pad_x: int = 12, pad_y: int = 5,
              dot_color: tuple[int, int, int] | None = None) -> int:
    tw = int(draw.textlength(text, font=font))
    bbox = font.getbbox("Ag中")
    th = bbox[3] - bbox[1]
    dot_extra = 14 if dot_color else 0
    pw = tw + pad_x * 2 + dot_extra
    ph = th + pad_y * 2 + 2
    draw.rounded_rectangle((x, y, x + pw, y + ph), radius=ph // 2, fill=bg, outline=outline, width=1 if outline else 0)
    tx = x + pad_x
    if dot_color:
        cy = y + ph // 2
        draw.ellipse((tx, cy - 4, tx + 8, cy + 4), fill=dot_color)
        tx += 14
    draw.text((tx, y + pad_y - bbox[1] + 1), text, font=font, fill=fg)
    return pw


def draw_waveform_bars(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, audio_chunk: np.ndarray, active: bool) -> None:
    n_bars = 46
    bar_w = max(4, (w - (n_bars - 1) * 5) // n_bars)
    step = max(1, len(audio_chunk) // n_bars)
    mono = audio_chunk.mean(axis=1) if audio_chunk.ndim == 2 else audio_chunk
    for i in range(n_bars):
        seg = mono[i * step : (i + 1) * step]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        amp = min(1.0, (rms ** 0.72) * 3.8) if active else 0.08
        bh = max(6, int(amp * h))
        bx = x + i * (bar_w + 5)
        by = y + (h - bh) // 2
        col = (79, 70, 229) if active else (148, 163, 184)
        draw.rounded_rectangle((bx, by, bx + bar_w, by + bh), radius=bar_w // 2, fill=col)


def load_cases() -> list[dict[str, Any]]:
    c1_m = json.loads((JOI_BASE / "official_compare" / "outputs" / "joi_shenlubai_room0_sr528.json").read_text())
    c2_m = json.loads((JOI_BASE / "official_compare" / "tiers" / "outputs" / "G_emotion_01_sr528.json").read_text())
    c3_m = json.loads((JOI_BASE / "official_compare" / "tiers" / "outputs" / "G_singing_06_sr528.json").read_text())
    c4_m = json.loads((JOI_BASE / "official_compare" / "tiers" / "outputs" / "hanfu_02_star_eyes_sr528.json").read_text())
    return [
        {
            "id": "joi_shenlubai_room0",
            "aspect": "9:16",
            "dur_s": 7.0,
            "has_speech": True,
            "title_en": "Shenlubai · Vertical Long Shot",
            "title_zh": "沈露白 · 竖屏客厅实时对话",
            "sub_en": "9:16 Speech · 528×960",
            "sub_zh": "9:16 中文口播 · 528×960",
            "prompt_en": "She rests her cheek gently on one hand, speaks warmly to the camera with natural expressions, subtle head tilts, and blinks.",
            "prompt_zh": "她单手托腮温柔面向镜头说话，表情自然，微微歪头并偶尔自然眨眼。",
            "portrait": JOI_BASE / "official_demos" / "inputs" / "joi_shenlubai_room0_720p_frame0.png",
            "local_mp4": JOI_BASE / "official_compare" / "outputs" / "joi_shenlubai_room0_sr528.mp4",
            "official_mp4": JOI_BASE / "official_demos" / "joi_shenlubai_room0_720p.mp4",
            "official_tag_en": "Official Reference (720p)",
            "official_tag_zh": "官网参考原片 (720p)",
            "fps": float(c1_m["steady_fps"]),
            "ttff": float(c1_m["ttff_s"]),
            "vram": float(c1_m["peak_vram_gib"]),
            "res": "528×960",
        },
        {
            "id": "G_emotion_01",
            "aspect": "16:9",
            "dur_s": 7.5,
            "has_speech": True,
            "title_en": "Expressive Close-Up · Podcast",
            "title_zh": "情绪表达 · 细腻微表情",
            "sub_en": "16:9 Speech · 960×528",
            "sub_zh": "16:9 英文对白 · 960×528",
            "prompt_en": "Wearing studio headphones in front of a microphone, she speaks expressively with subtle micro-expressions and gentle hand gestures.",
            "prompt_zh": "戴着监听耳机在麦克风前生动讲述，带有细腻微表情、自然眼神交流与轻柔手势。",
            "portrait": JOI_BASE / "official_compare" / "tiers" / "inputs" / "G_emotion_01_frame0.png",
            "local_mp4": JOI_BASE / "official_compare" / "tiers" / "outputs" / "G_emotion_01_sr528.mp4",
            "official_mp4": JOI_BASE / "official_compare" / "tiers" / "official" / "G_emotion_01_r4090.mp4",
            "official_tag_en": "Official 4090 · 540p",
            "official_tag_zh": "官方 4090 · 540p 原片",
            "fps": float(c2_m["steady_fps"]),
            "ttff": float(c2_m["ttff_s"]),
            "vram": float(c2_m["peak_vram_gib"]),
            "res": "960×528",
        },
        {
            "id": "G_singing_06",
            "aspect": "16:9",
            "dur_s": 7.5,
            "has_speech": True,
            "title_en": "Live Stage Singing · Rhythm",
            "title_zh": "歌唱舞台 · 节拍口型同步",
            "sub_en": "16:9 Singing · 960×528",
            "sub_zh": "16:9 歌唱驱动 · 960×528",
            "prompt_en": "He sings expressively on stage with rhythmic head nods, a warm bright smile, and natural lip movements matching the beat.",
            "prompt_zh": "他在舞台上随节拍自然点头演唱，笑容温暖，口型与音乐节奏精准贴合。",
            "portrait": JOI_BASE / "official_compare" / "tiers" / "inputs" / "G_singing_06_frame0.png",
            "local_mp4": JOI_BASE / "official_compare" / "tiers" / "outputs" / "G_singing_06_sr528.mp4",
            "official_mp4": JOI_BASE / "official_compare" / "tiers" / "official" / "G_singing_06_r4090.mp4",
            "official_tag_en": "Official 4090 · 540p",
            "official_tag_zh": "官方 4090 · 540p 原片",
            "fps": float(c3_m["steady_fps"]),
            "ttff": float(c3_m["ttff_s"]),
            "vram": float(c3_m["peak_vram_gib"]),
            "res": "960×528",
        },
        {
            "id": "hanfu_02_star_eyes",
            "aspect": "1:1",
            "dur_s": 5.0,
            "has_speech": False,
            "title_en": "Star Eyes · Surprised Hanfu",
            "title_zh": "汉服星星眼 · 捧脸惊叹",
            "sub_en": "1:1 3D VFX · 528×528",
            "sub_zh": "1:1 3D 特效 · 528×528",
            "prompt_en": "Seeing something she loves, her eyes turn into bright sparkling stars as she cups both cheeks and exclaims in excitement.",
            "prompt_zh": "看到喜欢的事物时，她的眼睛变成闪亮星星，双手捧脸兴奋惊叹。",
            "portrait": JOI_BASE / "official_compare" / "tiers" / "inputs" / "hanfu_02_star_eyes_frame0.png",
            "local_mp4": JOI_BASE / "official_compare" / "tiers" / "outputs" / "hanfu_02_star_eyes_sr528.mp4",
            "official_mp4": JOI_BASE / "official_compare" / "tiers" / "official" / "hanfu_02_star_eyes_r4090.mp4",
            "official_tag_en": "Official 4090 · 540p",
            "official_tag_zh": "官方 4090 · 540p 原片",
            "fps": float(c4_m["steady_fps"]),
            "ttff": float(c4_m["ttff_s"]),
            "vram": float(c4_m["peak_vram_gib"]),
            "res": "528×528",
        },
    ]


def build_static_chrome(lang: str, cases: list[dict[str, Any]], active_idx: int) -> Image.Image:
    bg = Image.new("RGB", (W, H), (243, 245, 250))
    draw = ImageDraw.Draw(bg)
    c = cases[active_idx]

    # Top Header Bar
    draw.rectangle((0, 0, W, 64), fill=(255, 255, 255))
    draw.line((0, 64, W, 64), fill=(226, 232, 240), width=1)
    # Logo L + LocAvatar
    draw.rounded_rectangle((26, 15, 60, 49), radius=9, fill=(79, 70, 229))
    draw.text((37, 20), "L", font=get_font("en", 21, bold=True), fill=(255, 255, 255))
    draw.text((70, 21), "LocAvatar", font=get_font("en", 21, bold=True), fill=(15, 23, 42))
    draw.line((200, 18, 200, 46), fill=(226, 232, 240), width=1)

    # Top Mode Tabs
    tab1 = "语音数字人" if lang == "zh" else "Voice Avatar"
    tab2 = "实时换衣" if lang == "zh" else "Live Try-On"
    tab3 = "Joi C1-Avatar · 540p 实时" if lang == "zh" else "Joi C1-Avatar · 540p RT"
    tx = 216
    tx += draw_pill(draw, tx, 17, tab1, get_font(lang, 14), (248, 250, 252), (100, 116, 139)) + 8
    tx += draw_pill(draw, tx, 17, tab2, get_font(lang, 14), (248, 250, 252), (100, 116, 139)) + 8
    draw_pill(draw, tx, 17, tab3, get_font(lang, 14, bold=True), (238, 242, 255), (67, 56, 202), outline=(129, 140, 248))

    # Top Right Pills
    rx = 955
    rx += draw_pill(draw, rx, 17, "github.com/locraftapp/locavatar", get_font("en", 13, bold=True), (238, 242, 255), (67, 56, 202), outline=(199, 210, 254), dot_color=(79, 70, 229)) + 10
    lang_badge = "中文 · EN" if lang == "zh" else "EN · ZH"
    rx += draw_pill(draw, rx, 17, lang_badge, get_font(lang, 13, bold=True), (241, 245, 249), (51, 65, 85), outline=(203, 213, 225)) + 10
    rt_badge = "RTX 4090 · 实时 540p" if lang == "zh" else "RTX 4090 · 540p RT"
    draw_pill(draw, rx, 17, rt_badge, get_font(lang, 13, bold=True), (236, 253, 245), (4, 120, 87), outline=(167, 243, 208), dot_color=(16, 185, 129))

    # Left Sidebar (x = 26..482, w = 456)
    sx, sw = 26, 456

    # Card 1: Official Examples Queue (y = 82..424)
    draw.rounded_rectangle((sx, 82, sx + sw, 424), radius=16, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    q_title = "官方多档案例 · 540p 实时队列" if lang == "zh" else "Official Examples · 540p RT Queue"
    draw.text((sx + 18, 96), q_title, font=get_font(lang, 16, bold=True), fill=(15, 23, 42))
    draw.text((sx + sw - 58, 98), f"{active_idx + 1} / {len(cases)}", font=get_font("en", 14, bold=True), fill=(79, 70, 229))

    iy = 132
    for idx, item in enumerate(cases):
        is_act = idx == active_idx
        fill_c = (238, 242, 255) if is_act else (248, 250, 252)
        out_c = (79, 70, 229) if is_act else (226, 232, 240)
        draw.rounded_rectangle((sx + 14, iy, sx + sw - 14, iy + 64), radius=12, fill=fill_c, outline=out_c, width=2 if is_act else 1)
        thumb = fit_cover_pil(Image.open(item["portrait"]).convert("RGB"), 48, 48)
        rounded_paste(bg, thumb, sx + 22, iy + 8, radius=8)
        t_lbl = item["title_zh"] if lang == "zh" else item["title_en"]
        s_lbl = f"{item['sub_zh'] if lang == 'zh' else item['sub_en']}  |  {item['fps']:.1f} fps · {item['vram']:.1f} GiB"
        draw.text((sx + 82, iy + 11), t_lbl, font=get_font(lang, 14, bold=True), fill=(55, 48, 163) if is_act else (30, 41, 59))
        draw.text((sx + 82, iy + 36), s_lbl, font=get_font(lang, 12), fill=(100, 116, 139))
        iy += 71

    # Card 2: Reference Portrait & Motion Prompt (y = 440..666)
    draw.rounded_rectangle((sx, 440, sx + sw, 666), radius=16, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    p_title = "输入参考图与动作提示词" if lang == "zh" else "Reference Portrait & Prompt"
    draw.text((sx + 18, 454), p_title, font=get_font(lang, 16, bold=True), fill=(15, 23, 42))
    p_img = fit_cover_pil(Image.open(c["portrait"]).convert("RGB"), 118, 142)
    rounded_paste(bg, p_img, sx + 18, 488, radius=10, border_color=(203, 213, 225), border_w=1)
    plbl = "动作提示词：" if lang == "zh" else "Motion Prompt:"
    draw.text((sx + 150, 488), plbl, font=get_font(lang, 13, bold=True), fill=(79, 70, 229))
    prompt_txt = c["prompt_zh"] if lang == "zh" else c["prompt_en"]
    pf = get_font(lang, 13)
    py = 511
    for line in wrap_text(draw, prompt_txt, pf, sw - 168, max_lines=4):
        draw.text((sx + 150, py), line, font=pf, fill=(51, 65, 85))
        py += 20
    run_txt = "单卡 4090 实时流式生成中" if lang == "zh" else "Streaming Real-Time on RTX 4090"
    draw_pill(draw, sx + 150, 600, run_txt, get_font(lang, 12, bold=True), (79, 70, 229), (255, 255, 255), dot_color=(167, 243, 208))
    src_txt = f"来源：joi.qq.com ({c['id']})" if lang == "zh" else f"Source: joi.qq.com ({c['id']})"
    draw.text((sx + 18, 639), src_txt, font=get_font(lang, 12), fill=(100, 116, 139))

    # Card 3: Engine Telemetry & Open Source (y = 682..942)
    draw.rounded_rectangle((sx, 682, sx + sw, 942), radius=16, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    e_title = "引擎遥测与开源地址" if lang == "zh" else "Engine Telemetry & Open Source"
    draw.text((sx + 18, 696), e_title, font=get_font(lang, 16, bold=True), fill=(15, 23, 42))
    draw.rounded_rectangle((sx + 16, 728, sx + sw - 16, 756), radius=8, fill=(238, 242, 255), outline=(199, 210, 254), width=1)
    draw.text((sx + 26, 735), "Joi C1-Avatar Turbo · 44L W4A8 + TAEH3 + QuickSR 1.5×", font=get_font("en", 12, bold=True), fill=(67, 56, 202))

    kpis = [
        (("稳态帧率 (4090)" if lang == "zh" else "Steady FPS (4090)"), f"{c['fps']:.2f} fps", (5, 150, 105)),
        (("峰值显存" if lang == "zh" else "Peak VRAM"), f"{c['vram']:.2f} GiB", (79, 70, 229)),
        (("首块延迟 (TTFF)" if lang == "zh" else "First Chunk (TTFF)"), f"{c['ttff']:.2f} s", (15, 23, 42)),
        (("实时输出分辨率" if lang == "zh" else "Output Resolution"), c["res"], (37, 99, 235)),
    ]
    kw = (sw - 44) // 2
    for ki, (kl, kv, kc) in enumerate(kpis):
        col_i, row_i = ki % 2, ki // 2
        kx = sx + 16 + col_i * (kw + 12)
        ky = 768 + row_i * 60
        draw.rounded_rectangle((kx, ky, kx + kw, ky + 52), radius=10, fill=(248, 250, 252), outline=(226, 232, 240), width=1)
        draw.text((kx + 12, ky + 7), kl, font=get_font(lang, 11), fill=(100, 116, 139))
        draw.text((kx + 12, ky + 24), kv, font=get_font("en", 17, bold=True), fill=kc)

    draw.text((sx + 18, 896), "GitHub:  https://github.com/locraftapp/locavatar", font=get_font("en", 11, bold=True), fill=(67, 56, 202))
    draw.text((sx + 18, 916), "Weights: huggingface.co/locraftapp/joi-c1-avatar-turbo", font=get_font("en", 11), fill=(71, 85, 105))

    # Bottom Stage Footer Bar (x = 506..1574, y = 906..942)
    draw.rounded_rectangle((506, 904, 1574, 942), radius=10, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    foot_l = (
        "RTX 4090 (24 GB)  |  Joi C1-Avatar Turbo · 540p 实时流式 (sr528)"
        if lang == "zh"
        else "RTX 4090 (24 GB)  |  Joi C1-Avatar Turbo · 540p Real-Time (sr528)"
    )
    draw.text((522, 915), foot_l, font=get_font(lang, 13, bold=True), fill=(15, 23, 42))
    foot_r = f"Steady {c['fps']:.2f} fps  ·  TTFF {c['ttff']:.2f} s  ·  VRAM {c['vram']:.2f} GiB"
    rw = int(draw.textlength(foot_r, font=get_font("en", 13, bold=True)))
    draw.text((1558 - rw, 915), foot_r, font=get_font("en", 13, bold=True), fill=(67, 56, 202))
    return bg


def render_showcase(lang: str, cases: list[dict[str, Any]], out_mp4: Path, poster_jpg: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

    # Preload audio track across all cases so audio & video are 100% sample-locked
    audio_chunks: list[np.ndarray] = []
    case_audio: list[np.ndarray] = []
    case_nframes: list[int] = []
    for c in cases:
        nf = int(round(c["dur_s"] * FPS))
        ns = int(round(nf * SR / FPS))
        a = load_audio_32k_stereo(c["local_mp4"], ns)
        case_audio.append(a)
        audio_chunks.append(a)
        case_nframes.append(nf)
    full_audio = np.concatenate(audio_chunks, axis=0)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    # Write 16-bit PCM WAV
    s16 = np.clip(np.round(full_audio * 32767.0), -32768, 32767).astype(np.int16)
    import wave
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(s16.tobytes())

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    saved_poster = False
    for ci, c in enumerate(cases):
        nf = case_nframes[ci]
        loc_frames = load_video_frames(c["local_mp4"], nf)
        off_frames = load_video_frames(c["official_mp4"], nf)
        base_chrome = build_static_chrome(lang, cases, ci)
        portrait_orig = Image.open(c["portrait"]).convert("RGB")
        aud = case_audio[ci]
        spf = SR // FPS

        for fi in range(nf):
            frame = base_chrome.copy()
            draw = ImageDraw.Draw(frame)
            prog = (fi + 1) / float(nf)
            w_s = max(0, fi * spf - spf * 2)
            w_e = min(len(aud), (fi + 1) * spf + spf * 2)
            a_seg = aud[w_s:w_e]

            loc_im = Image.fromarray(loc_frames[fi])
            off_im = Image.fromarray(off_frames[fi])

            if c["aspect"] == "9:16":
                # Two side-by-side tall cards (522 x 804 each, gap 24) matching wearact-demo-en.jpg!
                cw, ch = 522, 804
                lx, rx, sy = 506, 1052, 82
                # Left card: Official Reference (or Input Portrait + Waveform? Show Official Reference side-by-side + Input PiP!)
                left_im = fit_cover_pil(off_im, cw, ch)
                rounded_paste(frame, left_im, lx, sy, radius=16, border_color=(203, 213, 225), border_w=1)
                # Mini input portrait PiP at bottom-right of left card (just like wearact-demo-en.jpg!)
                pip = fit_cover_pil(portrait_orig, 88, 128)
                rounded_paste(frame, pip, lx + cw - 102, sy + ch - 142, radius=10, border_color=(255, 255, 255), border_w=2)
                off_lbl = c["official_tag_zh"] if lang == "zh" else c["official_tag_en"]
                draw_pill(draw, lx + 14, sy + 14, off_lbl, get_font(lang, 13, bold=True), (15, 23, 42), (255, 255, 255))

                # Right card: Local RTX 4090 540p Real-Time!
                right_im = fit_cover_pil(loc_im, cw, ch)
                rounded_paste(frame, right_im, rx, sy, radius=16, border_color=(79, 70, 229), border_w=3)
                live_lbl = f"本机 4090 实时 · {c['fps']:.1f} fps" if lang == "zh" else f"Live 540p · {c['fps']:.1f} fps"
                draw_pill(draw, rx + 14, sy + 14, live_lbl, get_font(lang, 13, bold=True), (15, 23, 42), (255, 255, 255), dot_color=(52, 211, 153))
                # Bottom telemetry pill + progress bar
                bar_txt = f"Joi Turbo 540p ({c['res']}) · {c['fps']:.1f} fps · {c['vram']:.1f} GiB"
                draw.rounded_rectangle((rx + 14, sy + ch - 46, rx + cw - 14, sy + ch - 14), radius=10, fill=(15, 23, 42))
                draw.text((rx + 26, sy + ch - 38), bar_txt, font=get_font("en", 12, bold=True), fill=(241, 245, 249))
                pw = int((cw - 28) * prog)
                draw.rounded_rectangle((rx + 14, sy + ch - 9, rx + 14 + max(6, pw), sy + ch - 4), radius=2, fill=(99, 102, 241))

            elif c["aspect"] == "16:9":
                # Hero 16:9 Local 4090 540p RT on top (1068 x 588) + Bottom strip (Official 4090 540p sync + Live 32 kHz Waveform!)
                sx0, sy0, sw0, sh0 = 506, 82, 1068, 588
                hero_im = fit_cover_pil(loc_im, sw0, sh0)
                rounded_paste(frame, hero_im, sx0, sy0, radius=16, border_color=(79, 70, 229), border_w=3)
                live_lbl = f"本机 RTX 4090 实时 540p · {c['fps']:.1f} fps" if lang == "zh" else f"Local RTX 4090 Real-Time 540p · {c['fps']:.1f} fps"
                draw_pill(draw, sx0 + 16, sy0 + 16, live_lbl, get_font(lang, 14, bold=True), (15, 23, 42), (255, 255, 255), dot_color=(52, 211, 153))
                pw = int((sw0 - 32) * prog)
                draw.rounded_rectangle((sx0 + 16, sy0 + sh0 - 11, sx0 + 16 + max(6, pw), sy0 + sh0 - 5), radius=3, fill=(99, 102, 241))

                # Bottom comparison strip (y = 686..886, h = 200)
                by = 686
                # Left: Official 4090 540p synchronized preview (356 x 200, exact 16:9!)
                off_small = fit_cover_pil(off_im, 356, 200)
                rounded_paste(frame, off_small, sx0, by, radius=14, border_color=(148, 163, 184), border_w=1)
                off_lbl = c["official_tag_zh"] if lang == "zh" else c["official_tag_en"]
                draw_pill(draw, sx0 + 10, by + 10, off_lbl, get_font(lang, 12, bold=True), (15, 23, 42), (255, 255, 255))

                # Right: Driving Audio Live Waveform + Architecture Card (696 x 200)
                wx0 = sx0 + 372
                draw.rounded_rectangle((wx0, by, 1574, by + 200), radius=14, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
                w_title = "32 kHz 原始驱动语音 · 实时口型同步" if lang == "zh" else "32 kHz Driving Audio · Real-Time Lip-Sync"
                draw.text((wx0 + 20, by + 18), w_title, font=get_font(lang, 15, bold=True), fill=(15, 23, 42))
                draw_pill(draw, 1435, by + 14, "24 fps · 32 kHz", get_font("en", 12, bold=True), (236, 253, 245), (4, 120, 87))
                draw_waveform_bars(draw, wx0 + 24, by + 62, 640, 82, a_seg, c["has_speech"])
                note = (
                    f"同输入对比：左为官网 4090 Turbo 540p 原片，上为本机单卡 RTX 4090 实测 {c['fps']:.2f} fps 实时输出"
                    if lang == "zh"
                    else f"Same inputs: Official 4090 Turbo 540p (left) vs Local RTX 4090 {c['fps']:.2f} fps real-time (top)"
                )
                draw.text((wx0 + 20, by + 164), note, font=get_font(lang, 12), fill=(71, 85, 105))

            else:
                # 1:1 Square: Side-by-side 522x522 Official 4090 540p vs Local RTX 4090 540p RT (43.5 fps!) + bottom info bar!
                cw = 522
                lx, rx, sy = 506, 1052, 132
                left_im = fit_cover_pil(off_im, cw, cw)
                right_im = fit_cover_pil(loc_im, cw, cw)
                rounded_paste(frame, left_im, lx, sy, radius=16, border_color=(203, 213, 225), border_w=1)
                rounded_paste(frame, right_im, rx, sy, radius=16, border_color=(79, 70, 229), border_w=3)
                off_lbl = c["official_tag_zh"] if lang == "zh" else c["official_tag_en"]
                live_lbl = f"本机 4090 实时 · {c['fps']:.1f} fps" if lang == "zh" else f"Local RTX 4090 · {c['fps']:.1f} fps"
                draw_pill(draw, lx + 14, sy + 14, off_lbl, get_font(lang, 13, bold=True), (15, 23, 42), (255, 255, 255))
                draw_pill(draw, rx + 14, sy + 14, live_lbl, get_font(lang, 13, bold=True), (15, 23, 42), (255, 255, 255), dot_color=(52, 211, 153))
                pw = int((cw - 28) * prog)
                draw.rounded_rectangle((rx + 14, sy + cw - 11, rx + 14 + max(6, pw), sy + cw - 5), radius=3, fill=(99, 102, 241))

                # Info banner below square pair (y = 682..886)
                draw.rounded_rectangle((506, 682, 1574, 886), radius=14, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
                b_head = "1:1 风格化 3D 特效 · 单卡 RTX 4090 达 43.48 fps（1.8× 超实时）" if lang == "zh" else "1:1 Stylized 3D VFX · 43.48 fps on Single RTX 4090 (1.8× Real-Time)"
                draw.text((528, 706), b_head, font=get_font(lang, 17, bold=True), fill=(15, 23, 42))
                b_sub = (
                    "相同首帧与动作提示词：左为官网 4090 Turbo (528×528)，右为 LocAvatar 本机 RTX 4090 实时生成，峰值显存仅 11.63 GiB。\n"
                    "离线/画质优先模式另支持纯 C++20/CUDA Full-44L + Full-36L VAE + ReCaVSR-5B 720p，细节对齐官方 5090 720p。"
                    if lang == "zh"
                    else "Identical portrait & prompt: Official 4090 Turbo 540p (left) vs LocAvatar local RTX 4090 540p real-time (right), 11.63 GiB VRAM.\n"
                    "Quality-first 720p mode also ships in pure C++20/CUDA (Full-44L + Full-36L VAE + ReCaVSR-5B FP8), matching official 5090 720p."
                )
                by_t = 748
                for ln in b_sub.split("\n"):
                    draw.text((528, by_t), ln, font=get_font(lang, 14), fill=(71, 85, 105))
                    by_t += 30
                draw_pill(draw, 528, 824, "W4A8 ConvRot · 44L H3", get_font("en", 13, bold=True), (238, 242, 255), (67, 56, 202))
                draw_pill(draw, 738, 824, "TAEH3 + QuickSRNet 1.5×", get_font("en", 13, bold=True), (236, 253, 245), (4, 120, 87))
                draw_pill(draw, 976, 824, "Pure C++ ReCaVSR-5B FP8 720p Ready", get_font("en", 13, bold=True), (254, 243, 199), (180, 83, 9))

            if ci == 0 and fi == 18 and not saved_poster:
                frame.save(poster_jpg, format="JPEG", quality=92, optimize=True)
                saved_poster = True

            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())

    proc.stdin.close()
    rc = proc.wait()
    wav_path.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")
    print(f"[showcase] Wrote {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) & poster {poster_jpg}", flush=True)


def main() -> int:
    cases = load_cases()
    render_showcase("en", cases, OUT_DIR / "joi_demo_540p_en.mp4", DOCS_IMG_DIR / "joi-demo-en.jpg")
    render_showcase("zh", cases, OUT_DIR / "joi_demo_540p_zh.mp4", DOCS_IMG_DIR / "joi-demo-zh.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
