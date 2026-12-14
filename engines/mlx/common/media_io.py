"""Media I/O, portrait resizing, prompt parsing, and FFmpeg muxing for MLX engines."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def load_image_rgb_f32(
    path: str | Path,
    width: int,
    height: int,
    *,
    unit_range: bool = True,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> np.ndarray:
    """Load an image as float32 `[H, W, 3]` in `[0, 1]` (or `[-1, 1]` if `unit_range=False`)."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, "white")
            bg.paste(img, mask=img.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        if img.size != (width, height):
            img = img.resize((width, height), resample)
        arr = np.asarray(img, dtype=np.float32)
    if unit_range:
        return arr * (1.0 / 255.0)
    return arr * (1.0 / 127.5) - 1.0


def load_audio_pcm_f32(
    path: str | Path,
    sample_rate: int = 48000,
    channels: int = 2,
    duration: float | None = None,
) -> np.ndarray:
    """Decode any audio/video container to float32 `[channels, samples]` via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [
        "-map", "0:a:0",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-f", "f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    pcm = np.frombuffer(raw, dtype="<f4")
    n = len(pcm) // channels
    return pcm[: n * channels].reshape(n, channels).T.copy()


def write_wav_f32(path: str | Path, pcm: np.ndarray, sample_rate: int = 32000) -> Path:
    """Write stereo or mono float32 `[C, N]` PCM to a WAV file via ffmpeg."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if pcm.ndim == 1:
        pcm = pcm[None, :]
    channels = pcm.shape[0]
    interleaved = np.ascontiguousarray(pcm.T, dtype="<f4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels),
            "-i", "pipe:0", "-c:a", "pcm_f32le", str(out),
        ],
        input=interleaved.tobytes(),
        check=True,
    )
    return out


def mux_mp4_from_rgb24(
    rgb_frames: np.ndarray,
    output_mp4: str | Path,
    *,
    fps: int = 24,
    audio_path: str | Path | None = None,
    audio_delay_samples: int = 0,
    audio_mono_to_stereo: bool = False,
) -> dict[str, Any]:
    """Encode uint8 `[T, H, W, 3]` RGB24 frames + optional audio into H.264/AAC MP4 and verify with ffprobe."""
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mp4")
    t, height, width, c = rgb_frames.shape
    assert c == 3 and rgb_frames.dtype == np.uint8

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-framerate", str(fps),
        "-i", "pipe:0",
    ]
    if audio_path is not None:
        cmd += ["-i", str(audio_path)]
        filters = []
        if audio_mono_to_stereo:
            filters.append("aformat=channel_layouts=stereo")
        if audio_delay_samples > 0:
            filters.append(f"adelay={audio_delay_samples}S:all=1")
        if filters:
            cmd += ["-af", ",".join(filters)]
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(t):
            proc.stdin.write(memoryview(np.ascontiguousarray(rgb_frames[i])))
    except BaseException:
        proc.kill()
        raise
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed while encoding {out}")

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(tmp)]
        )
    )
    tmp.replace(out)
    return probe


def parse_prompt_timeline_simple(
    *,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    duration: float = 5.0,
) -> list[tuple[float, float, str]]:
    """Parse plain prompt, JSON segment array (`avatar_example_prompt.json`), or text file."""
    if prompt_file is not None:
        p = Path(prompt_file)
        text = p.read_text(encoding="utf-8").strip()
        if p.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, list) and data and isinstance(data[0], dict) and "prompt" in data[0]:
                out = []
                for seg in data:
                    tr = seg.get("time_range", [0.0, duration])
                    out.append((float(tr[0]), float(tr[1]), str(seg["prompt"]).strip()))
                return out
            if isinstance(data, dict) and "prompt" in data:
                return [(0.0, duration, str(data["prompt"]).strip())]
        return [(0.0, duration, text)]
    if prompt:
        return [(0.0, duration, prompt.strip())]
    raise ValueError("Either prompt or prompt_file must be provided")


def resolve_portrait_size(image_path: str | Path, short_side: int, grid: int = 32) -> tuple[int, int]:
    """Compute `(width, height)` matching the portrait aspect ratio on a `grid`-pixel lattice."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        iw, ih = img.size
    if iw <= ih:
        w = max(grid, round(short_side / grid) * grid)
        h = max(grid, round((w * ih / iw) / grid) * grid)
    else:
        h = max(grid, round(short_side / grid) * grid)
        w = max(grid, round((h * iw / ih) / grid) * grid)
    return int(w), int(h)
