"""End-to-end pure-MLX Vidu-S3 Avatar Mini pipeline (CLI, benchmark, and --live-worker)."""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.media_io import (
    load_audio_pcm_f32,
    load_image_rgb_f32,
    mux_mp4_from_rgb24,
    parse_prompt_timeline_simple,
    resolve_portrait_size,
    write_wav_f32,
)
from ..common.nanovsr_mlx import NanoVSRMLX
from .audio_mlx import DacAudioEncoderMLX, Wav2Vec2EncoderMLX, build_avatar_audio_features
from .backbone_mlx import BackboneRequestMLX, ViduS3BackboneMLX
from .refiner_mlx import ViduS3RefinerMLX
from .t5gemma_mlx import T5GemmaEncoderMLX
from .video_vae_mlx import LightVAEDecoderMLX, Wan22EncoderMLX


DEFAULT_LOCAL_ROOT = Path("/Users/amadeuzou/Workspace/locraft/models/Vidu-S3")
DEFAULT_EXTERNAL_ROOT = Path("/Volumes/BANQ/Workspace/locraft/models/Vidu-S3")


@dataclass(frozen=True)
class ViduS3Paths:
    backbone: Path
    refiner: Path
    t5gemma: Path
    wan22_encoder: Path
    lightvae: Path
    dac: Path
    wav2vec: Path
    nanovsr: Path | None


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def resolve_vidu_s3_paths(
    model_root: Path | None = None,
    external_root: Path | None = None,
    *,
    backbone_override: Path | None = None,
    refiner_override: Path | None = None,
    nanovsr_override: Path | None = None,
    prefer_q4: bool = False,
) -> ViduS3Paths:
    roots = [r for r in (model_root, external_root, DEFAULT_LOCAL_ROOT, DEFAULT_EXTERNAL_ROOT) if r is not None]

    def find(rels: list[str]) -> Path | None:
        cands = [r / rel for r in roots for rel in rels]
        return _first_existing(cands)

    bb_rels = [
        "avatar-mini/backbone/mlx_int4_g64_folded",
        "avatar-mini/backbone/mlx_int8_g64_folded",
        "avatar-mini/backbone/mlx_int8_g64",
        "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int4",
        "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int8",
    ]
    if not prefer_q4:
        bb_rels = [
            "avatar-mini/backbone/mlx_int8_g64_folded",
            "avatar-mini/backbone/mlx_int8_g64",
            "avatar-mini/backbone/mlx_int4_g64_folded",
            "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int8",
            "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int4",
        ]

    rf_rels = [
        "refiner/avatar/mlx_int4_g64_folded",
        "refiner/avatar/mlx_int8_g64_folded",
        "refiner/avatar/quantized",
        "diffusion_models/vidu_s3_avatar_refiner_mlx_int4",
        "diffusion_models/vidu_s3_avatar_refiner_mlx_int8",
    ]
    if not prefer_q4:
        rf_rels = [
            "refiner/avatar/mlx_int8_g64_folded",
            "refiner/avatar/quantized",
            "refiner/avatar/mlx_int4_g64_folded",
            "diffusion_models/vidu_s3_avatar_refiner_mlx_int8",
            "diffusion_models/vidu_s3_avatar_refiner_mlx_int4",
        ]

    backbone = backbone_override.resolve() if backbone_override else find(bb_rels)
    refiner = refiner_override.resolve() if refiner_override else find(rf_rels)
    t5gemma = find([
        "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
        "text_encoders/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
        "text_encoders/vidu_s3_t5gemma_9b_mlx_int4",
    ])
    wan22 = find([
        "local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors",
        "vae/vidu_s3_wan22_encoder_bf16.safetensors",
        "local/video_vae/Wan2.2_VAE.pth",
    ])
    lightvae = find([
        "lightvae",
        "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
    ])
    dac = find([
        "audio_vae",
        "vae/vidu_s3_avatar_dac_fp32.safetensors",
    ])
    wav2vec = find([
        "local/wav2vec",
        "audio_encoders/vidu_s3_wav2vec2_base_960h",
    ])
    nanovsr = (
        nanovsr_override.resolve()
        if nanovsr_override
        else find(["upscale_models/nanovsr_644k_x4.safetensors"])
    )

    missing = [
        name for name, val in (
            ("backbone", backbone),
            ("refiner", refiner),
            ("t5gemma", t5gemma),
            ("wan22_encoder", wan22),
            ("lightvae", lightvae),
            ("dac", dac),
            ("wav2vec", wav2vec),
        )
        if val is None
    ]
    if missing:
        raise FileNotFoundError(f"Missing Vidu-S3 MLX model components: {missing} (searched {roots})")

    return ViduS3Paths(
        backbone=backbone,  # type: ignore[arg-type]
        refiner=refiner,  # type: ignore[arg-type]
        t5gemma=t5gemma,  # type: ignore[arg-type]
        wan22_encoder=wan22,  # type: ignore[arg-type]
        lightvae=lightvae,  # type: ignore[arg-type]
        dac=dac,  # type: ignore[arg-type]
        wav2vec=wav2vec,  # type: ignore[arg-type]
        nanovsr=nanovsr,
    )


def _peak_mem_gib() -> float:
    return float(mx.get_peak_memory()) / (1024.0 ** 3)


def _active_mem_gib() -> float:
    return float(mx.get_active_memory()) / (1024.0 ** 3)


def run_vidu_s3_offline(
    *,
    paths: ViduS3Paths,
    image_path: Path,
    audio_path: Path,
    output_mp4: Path,
    prompt: str | None = None,
    prompt_file: Path | None = None,
    width: int = 288,
    height: int = 480,
    duration: float = 5.0,
    seed: int = 42,
    upscale: int = 2,
    exact_duration: bool = True,
    keep_models_resident: bool = False,
) -> dict[str, Any]:
    """Run full Vidu-S3 Avatar Mini generation in pure MLX with staged memory management."""
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Avatar size ({width}x{height}) must be multiples of 32")
    if abs(duration * 2.0 - round(duration * 2.0)) > 1e-6 or duration < 0.5:
        raise ValueError("Duration must be a positive multiple of 0.5 s")

    mx.reset_peak_memory()
    t_total_0 = time.perf_counter()
    timings: dict[str, float] = {}
    mem_peaks: dict[str, float] = {}

    bb_w, bb_h = width // 2, height // 2
    num_body_chunks = round(duration * 2)
    total_chunks = 1 + num_body_chunks  # 1 prefill + 2*duration body chunks

    all_segments = parse_prompt_timeline_simple(prompt=prompt, prompt_file=prompt_file, duration=duration)
    segments = [seg for seg in all_segments if seg[0] < duration] or [all_segments[0]]

    # ---- Stage 1: Text Encoding (T5Gemma 9B Q4) ----
    t0 = time.perf_counter()
    t5 = T5GemmaEncoderMLX(paths.t5gemma)
    seg_embeddings = [t5.encode(seg_text) for _, _, seg_text in segments]
    t5.close()
    del t5
    gc.collect()
    mx.clear_cache()
    timings["text_encode_s"] = round(time.perf_counter() - t0, 3)
    mem_peaks["after_text_gib"] = round(_peak_mem_gib(), 2)
    print(json.dumps({"stage": "text_encode", "seconds": timings["text_encode_s"], "segments": len(seg_embeddings), "peak_gib": mem_peaks["after_text_gib"]}), flush=True)

    # ---- Stage 2: Audio Encoding (DAC + Wav2Vec2) ----
    t0 = time.perf_counter()
    audio_pcm = load_audio_pcm_f32(audio_path, sample_rate=48000, channels=2, duration=duration)
    dac = DacAudioEncoderMLX(paths.dac)
    w2v = Wav2Vec2EncoderMLX(paths.wav2vec)
    audio_ref, speech_cond = build_avatar_audio_features(audio_pcm, duration, dac, w2v)
    del dac, w2v
    gc.collect()
    mx.clear_cache()
    timings["audio_encode_s"] = round(time.perf_counter() - t0, 3)
    mem_peaks["after_audio_gib"] = round(_peak_mem_gib(), 2)
    print(json.dumps({"stage": "audio_encode", "seconds": timings["audio_encode_s"], "shape": list(audio_ref.shape)}), flush=True)

    # ---- Stage 3: Portrait Image Encoding (Wan2.2 Encoder) ----
    t0 = time.perf_counter()
    wan_enc = Wan22EncoderMLX(paths.wan22_encoder)
    img_lr = load_image_rgb_f32(image_path, bb_w, bb_h, unit_range=False)
    img_hr = load_image_rgb_f32(image_path, width, height, unit_range=False)
    source_latent = wan_enc.encode_single_image(img_lr)
    hr_reference = wan_enc.encode_single_image(img_hr)
    timings["image_encode_s"] = round(time.perf_counter() - t0, 3)
    if not keep_models_resident:
        del wan_enc
        wan_enc = None
        gc.collect()
        mx.clear_cache()
    print(json.dumps({"stage": "image_encode", "seconds": timings["image_encode_s"], "lr": list(source_latent.shape), "hr": list(hr_reference.shape)}), flush=True)

    # ---- Stage 4: Backbone Generation ----
    t0 = time.perf_counter()
    backbone = ViduS3BackboneMLX(paths.backbone)
    timings["backbone_load_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps({"stage": "backbone_load", "seconds": timings["backbone_load_s"], "active_gib": round(_active_mem_gib(), 2)}), flush=True)

    t0 = time.perf_counter()
    backbone_chunks: list[mx.array] = []
    for idx in range(total_chunks):
        chunk_time = 0.0 if idx == 0 else (idx - 1) * 0.5
        # Select active prompt segment
        seg_idx = 0
        for si, (ts, te, _) in enumerate(segments):
            if ts <= chunk_time < te or (si == len(segments) - 1 and chunk_time >= ts):
                seg_idx = si
                break
        req = BackboneRequestMLX(
            prompt=seg_embeddings[seg_idx] if (idx == 0 or len(segments) > 1) else None,
            audio_ref=audio_ref,
            speech_cond=speech_cond,
            resolution=(bb_h, bb_w),
            duration=duration,
            seed=seed,
            cond_video_latent=source_latent if idx == 0 else None,
            mode="prefill" if idx == 0 else "decode",
        )
        lat = backbone.infer(req)
        backbone_chunks.append(lat)
    timings["backbone_infer_s"] = round(time.perf_counter() - t0, 3)
    mem_peaks["after_backbone_gib"] = round(_peak_mem_gib(), 2)
    print(json.dumps({"stage": "backbone_infer", "seconds": timings["backbone_infer_s"], "chunks": total_chunks, "peak_gib": mem_peaks["after_backbone_gib"]}), flush=True)

    if not keep_models_resident:
        del backbone
        gc.collect()
        mx.clear_cache()

    # ---- Stage 5: Refiner + LightVAE Decode + NanoVSR ----
    t0 = time.perf_counter()
    refiner = ViduS3RefinerMLX(paths.refiner)
    lightvae = LightVAEDecoderMLX(paths.lightvae)
    if wan_enc is None:
        wan_enc = Wan22EncoderMLX(paths.wan22_encoder)
    vsr = NanoVSRMLX(paths.nanovsr) if (upscale > 1 and paths.nanovsr is not None) else None
    timings["refiner_vae_load_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps({"stage": "refiner_vae_load", "seconds": timings["refiner_vae_load_s"], "active_gib": round(_active_mem_gib(), 2)}), flush=True)

    windows = [mx.concatenate(backbone_chunks[:2], axis=2), *backbone_chunks[2:]]
    reference = hr_reference
    start = 0
    refiner_s = 0.0
    decode_s = 0.0
    reencode_s = 0.0
    nanovsr_s = 0.0
    decoded_frames: list[np.ndarray] = []

    for w_idx, window in enumerate(windows):
        audio_start = 8 + w_idx * 25
        t_r = time.perf_counter()
        refined = refiner.infer(
            video_latent=window,
            audio_ref=audio_ref[:, :, audio_start : audio_start + 25],
            reference_latent=reference,
            latent_start=start,
            seed=seed,
        )
        refiner_s += time.perf_counter() - t_r

        t_d = time.perf_counter()
        last_frame_f32 = None
        for pos in range(refined.shape[2]):
            frames_f32 = lightvae.decode_streaming_chunk(refined[:, :, pos : pos + 1, :, :])
            last_frame_f32 = frames_f32[-1]
            rgb_u8 = mx.clip(mx.round((mx.clip(frames_f32, -1.0, 1.0) + 1.0) * 127.5), 0.0, 255.0).astype(mx.uint8)
            mx.eval(rgb_u8)
            decoded_frames.append(np.asarray(rgb_u8))
        decode_s += time.perf_counter() - t_d

        if w_idx + 1 < len(windows) and last_frame_f32 is not None:
            t_e = time.perf_counter()
            reference = wan_enc.encode_single_image(last_frame_f32)
            reencode_s += time.perf_counter() - t_e
        start += window.shape[2]

    timings["refiner_infer_s"] = round(refiner_s, 3)
    timings["vae_decode_s"] = round(decode_s, 3)
    timings["vae_reencode_s"] = round(reencode_s, 3)

    all_rgb = np.concatenate(decoded_frames, axis=0)  # [1 + 24*duration, H, W, 3]
    if exact_duration:
        target_frames = round(duration * 24)
        # Drop 1-frame lead or keep exact 120 frames matching CUDA --exact-duration
        if all_rgb.shape[0] == target_frames + 1:
            all_rgb = all_rgb[1:]

    if vsr is not None and upscale > 1:
        t_sr = time.perf_counter()
        all_rgb = vsr.upscale_rgb24(all_rgb, scale=upscale, window_size=15)
        nanovsr_s = time.perf_counter() - t_sr
    timings["nanovsr_s"] = round(nanovsr_s, 3)
    mem_peaks["peak_total_gib"] = round(_peak_mem_gib(), 2)

    # Release models before mux
    del refiner, lightvae, wan_enc, vsr
    gc.collect()
    mx.clear_cache()

    # Mux MP4 with aligned audio
    t_mux = time.perf_counter()
    tmp_wav = output_mp4.with_suffix(".audio.wav")
    write_wav_f32(tmp_wav, audio_pcm, sample_rate=48000)
    delay_samples = 0 if exact_duration else 2000  # 1 frame @ 48 kHz = 2000 samples
    probe = mux_mp4_from_rgb24(
        all_rgb, output_mp4, fps=24, audio_path=tmp_wav, audio_delay_samples=delay_samples
    )
    tmp_wav.unlink(missing_ok=True)
    timings["mux_s"] = round(time.perf_counter() - t_mux, 3)

    total_wall = time.perf_counter() - t_total_0
    infer_only = (
        timings["text_encode_s"]
        + timings["audio_encode_s"]
        + timings["image_encode_s"]
        + timings["backbone_infer_s"]
        + timings["refiner_infer_s"]
        + timings["vae_decode_s"]
        + timings["vae_reencode_s"]
        + timings["nanovsr_s"]
    )
    video_gen_only = (
        timings["backbone_infer_s"]
        + timings["refiner_infer_s"]
        + timings["vae_decode_s"]
        + timings["vae_reencode_s"]
        + timings["nanovsr_s"]
    )
    n_frames = int(all_rgb.shape[0])
    out_h, out_w = int(all_rgb.shape[1]), int(all_rgb.shape[2])

    report = {
        "engine": "vidu-s3-mlx",
        "base_size": [width, height],
        "output_size": [out_w, out_h],
        "upscale": upscale,
        "frames": n_frames,
        "duration_s": duration,
        "seed": seed,
        "backbone": str(paths.backbone),
        "refiner": str(paths.refiner),
        "timings": timings,
        "video_gen_s": round(video_gen_only, 3),
        "video_gen_fps": round(n_frames / max(video_gen_only, 1e-6), 2),
        "e2e_infer_s": round(infer_only, 3),
        "e2e_infer_fps": round(n_frames / max(infer_only, 1e-6), 2),
        "total_wall_s": round(total_wall, 3),
        "memory_gib": mem_peaks,
        "output_mp4": str(output_mp4),
    }
    report_path = output_mp4.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_vidu_s3_live_worker(
    *,
    paths: ViduS3Paths,
    image_path: Path,
    prompt: str,
    width: int,
    height: int,
    upscale: int = 2,
    work_dir: Path | None = None,
) -> None:
    """Speak LocAvatar's exact `--live-worker` stdin/stdout JSON + RGB24 + 48 kHz PCM protocol."""
    out_w = width * upscale if (upscale > 1 and paths.nanovsr is not None) else width
    out_h = height * upscale if (upscale > 1 and paths.nanovsr is not None) else height
    bb_w, bb_h = width // 2, height // 2

    def _log(msg: str) -> None:
        sys.stderr.write(f"[vidu-s3-mlx-worker] {msg}\n")
        sys.stderr.flush()

    _log(f"Starting Vidu-S3 MLX live worker: base={width}x{height} out={out_w}x{out_h} upscale={upscale}")

    # Pre-encode static portrait + default prompt once, then release T5Gemma
    t5 = T5GemmaEncoderMLX(paths.t5gemma)
    default_prompt_emb = t5.encode(prompt)
    t5.close()
    del t5
    gc.collect()
    mx.clear_cache()

    dac = DacAudioEncoderMLX(paths.dac)
    w2v = Wav2Vec2EncoderMLX(paths.wav2vec)
    wan_enc = Wan22EncoderMLX(paths.wan22_encoder)
    img_lr = load_image_rgb_f32(image_path, bb_w, bb_h, unit_range=False)
    img_hr = load_image_rgb_f32(image_path, width, height, unit_range=False)
    source_latent = wan_enc.encode_single_image(img_lr)
    hr_reference = wan_enc.encode_single_image(img_hr)
    lightvae = LightVAEDecoderMLX(paths.lightvae)
    vsr = NanoVSRMLX(paths.nanovsr) if (upscale > 1 and paths.nanovsr is not None) else None

    # On 24 GB Mac, keep Backbone + Refiner resident simultaneously ONLY if both are Q4 (<=13 GB combined);
    # otherwise swap cleanly between Backbone and Refiner per turn.
    bb_size_gb = sum(f.stat().st_size for f in paths.backbone.glob("*.safetensors")) / 1e9 if paths.backbone.is_dir() else paths.backbone.stat().st_size / 1e9
    rf_size_gb = sum(f.stat().st_size for f in paths.refiner.glob("*.safetensors")) / 1e9 if paths.refiner.is_dir() else paths.refiner.stat().st_size / 1e9
    co_resident = (bb_size_gb + rf_size_gb) <= 14.5
    backbone = ViduS3BackboneMLX(paths.backbone) if co_resident else None
    refiner = ViduS3RefinerMLX(paths.refiner) if co_resident else None
    _log(f"Ready (co_resident={co_resident}, bb={bb_size_gb:.1f}GB, rf={rf_size_gb:.1f}GB)")

    ready_msg = {"event": "ready", "width": out_w, "height": out_h, "fps": 24, "sample_rate": 48000, "channels": 2}
    sys.stdout.write(json.dumps(ready_msg) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd") or req.get("command") or "generate"
        if cmd in ("quit", "exit", "shutdown"):
            break
        req_id = req.get("id", "")
        if "cancel" in req:
            continue
        quiet = bool(req.get("quiet", False)) or ("audio" not in req) or not req.get("audio")
        duration = float(req.get("duration", 0.0))
        seed = int(req.get("seed", 42))

        t0 = time.perf_counter()
        if quiet:
            duration = max(0.5, round((duration if duration > 0 else 1.0) * 2.0) / 2.0)
            pcm = np.zeros((2, int(round(duration * 48000))), dtype=np.float32)
        else:
            audio_path = Path(req["audio"])
            pcm = load_audio_pcm_f32(audio_path, sample_rate=48000, channels=2, duration=duration if duration > 0 else None)
            if duration <= 0:
                duration = max(0.5, math.ceil((pcm.shape[-1] / 48000.0) * 2.0) / 2.0)
            else:
                duration = max(0.5, round(duration * 2.0) / 2.0)

        audio_ref, speech_cond = build_avatar_audio_features(pcm, duration, dac, w2v)

        bb = backbone if backbone is not None else ViduS3BackboneMLX(paths.backbone)
        bb.reset()
        total_chunks = 1 + round(duration * 2)
        bb_chunks = []
        for idx in range(total_chunks):
            bb_req = BackboneRequestMLX(
                prompt=default_prompt_emb if idx == 0 else None,
                audio_ref=audio_ref,
                speech_cond=speech_cond,
                resolution=(bb_h, bb_w),
                duration=duration,
                seed=seed,
                cond_video_latent=source_latent if idx == 0 else None,
                mode="prefill" if idx == 0 else "decode",
            )
            bb_chunks.append(bb.infer(bb_req))
        if backbone is None:
            del bb
            gc.collect()
            mx.clear_cache()

        rf = refiner if refiner is not None else ViduS3RefinerMLX(paths.refiner)
        rf.reset()
        lightvae.reset_stream()
        windows = [mx.concatenate(bb_chunks[:2], axis=2), *bb_chunks[2:]]
        reference = hr_reference
        start = 0

        # Prepare 48 kHz stereo s16le PCM buffer (2000 stereo samples = 8000 bytes per 24 fps frame).
        # Drop the 1-frame static lead on window 0 so emitted frames match exact `round(duration * 24)`
        # expected by `apps/desktop/src-tauri/src/server.rs`.
        n_target_frames = int(round(duration * 24))
        pcm_padded = np.zeros((2, n_target_frames * 2000), dtype=np.float32)
        copy_n = min(pcm.shape[-1], pcm_padded.shape[-1])
        if copy_n > 0:
            pcm_padded[:, :copy_n] = pcm[:, :copy_n]
        pcm_s16 = np.clip(np.round(pcm_padded.T * 32767.0), -32768, 32767).astype("<i2")

        emitted = 0
        for w_idx, window in enumerate(windows):
            audio_start = 8 + w_idx * 25
            refined = rf.infer(window, audio_ref[:, :, audio_start : audio_start + 25], reference, start, seed=seed)
            win_rgb_parts = []
            last_f = None
            for pos in range(refined.shape[2]):
                f32 = lightvae.decode_streaming_chunk(refined[:, :, pos : pos + 1, :, :])
                last_f = f32[-1]
                u8 = mx.clip(mx.round((mx.clip(f32, -1.0, 1.0) + 1.0) * 127.5), 0.0, 255.0).astype(mx.uint8)
                mx.eval(u8)
                win_rgb_parts.append(np.asarray(u8))
            win_rgb = np.concatenate(win_rgb_parts, axis=0)
            if w_idx == 0 and win_rgb.shape[0] > 1:
                win_rgb = win_rgb[1:]
            rem = n_target_frames - emitted
            if rem <= 0:
                break
            if win_rgb.shape[0] > rem:
                win_rgb = win_rgb[:rem]
            if vsr is not None and upscale > 1:
                win_rgb = vsr.upscale_rgb24(win_rgb, scale=upscale, window_size=15)
            count = int(win_rgb.shape[0])
            pcm_slice = pcm_s16[emitted * 2000 : (emitted + count) * 2000]
            rgb_bytes = np.ascontiguousarray(win_rgb).tobytes()
            pcm_bytes = np.ascontiguousarray(pcm_slice).tobytes()
            ev = {
                "event": "frames",
                "id": req_id,
                "count": count,
                "width": out_w,
                "height": out_h,
                "rgb_bytes": len(rgb_bytes),
                "pcm_bytes": len(pcm_bytes),
            }
            sys.stdout.write(json.dumps(ev) + "\n")
            sys.stdout.flush()
            sys.stdout.buffer.write(rgb_bytes)
            sys.stdout.buffer.write(pcm_bytes)
            sys.stdout.buffer.flush()
            emitted += count
            if w_idx + 1 < len(windows) and last_f is not None:
                reference = wan_enc.encode_single_image(last_f)
            start += window.shape[2]

        if refiner is None:
            del rf
            gc.collect()
            mx.clear_cache()

        done_ev = {"event": "done", "id": req_id, "frames": emitted, "seconds": round(time.perf_counter() - t0, 3)}
        sys.stdout.write(json.dumps(done_ev) + "\n")
        sys.stdout.flush()
