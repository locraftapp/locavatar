"""End-to-end pure-MLX SenseNova-Realita-V1.0 (H3) 17-frame causal streaming pipeline.

Matches `engines/nvidia/h3/src/api/h3_stream_daemon.cpp`:
- 4-step Renoise (`schedule=euler, sampler=renoise, video_shift=5.0, audio_shift=3.0`)
- Supports RefA2V (portrait + driving audio -> lip-synced talking avatar) and RefA2VA
- Uses local MiniMax-H3 Qwen3-VL-32B MLX INT4, FP16 Video VAE encoder, FAST8 Video VAE
  decoder, Audio VAE, NanoVSR 2x/4x, plus SenseNova-Realita-V1.0 MLX Q4/Q8 DiT!
- Persists portrait + Qwen3-VL condition cache to disk by SHA256 session key so warm turns
  and multi-resolution benchmarks skip the 32B Qwen3-VL text+vision encoding completely.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from ..common.media_io import (
    load_audio_pcm_f32,
    load_image_rgb_f32,
    mux_mp4_from_rgb24,
    write_wav_f32,
)
from ..common.nanovsr_mlx import NanoVSRMLX
from .audio_vae_mlx import H3AudioVAEMLX
from .qwen3vl_mlx import Qwen3VLEncoderMLX
from .transformer_mlx import H3KVCacheMLX, H3TransformerMLX
from .video_vae_mlx import H3VideoVAEDecoderMLX, H3VideoVAEEncoderMLX


DEFAULT_H3_ROOT = Path("/Users/amadeuzou/Workspace/locraft/models/MiniMax-H3")
DEFAULT_NANOVSR = Path("/Users/amadeuzou/Workspace/locraft/models/Vidu-S3/upscale_models/nanovsr_644k_x4.safetensors")

OFFICIAL_REFA2V_GLOBAL_PROMPT = """subject_definitions:
<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing a vertical close-up portrait of <Subject 1> facing the camera; it is not a literal video frame.
<Subject 1> is defined as the person in <Picture 1>, maintaining identical facial features, hair, clothing, and indoor background.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human speaking clearly.

summary:
[reference generation + audio reuse] A vertical close-up frames <Subject 1> in the fixed composition, with <Picture 1> directing visual staging and composition while maintaining the unchanged 1:1 playback of <Audio 1>.

retention_analysis:
<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, background and lighting remain consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit and accessories remain consistent.
<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.

detailed_description:
[Shot 1] Static Shot. A clean vertical close-up portrait from eye level. <Subject 1> faces the camera with relaxed posture, natural eye contact, subtle breathing, and natural blinks. The composition, lighting, and background from <Picture 1> remain steady and clean.

overall_soundscape:
The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound.

non_diegetic_music:
N/A"""

OFFICIAL_REFA2V_MOTION_PROMPT = (
    "[Shot 1] Static Shot. A clean vertical close-up frames <Subject 1> facing the camera. "
    "<Subject 1> maintains natural eye contact, subtle breathing, natural blinks, and accurate lip-sync matching <Audio 1>."
)


@dataclass(frozen=True)
class H3Paths:
    dit: Path
    text_encoder: Path
    tokenizer: Path | None
    condition_vae: Path
    video_vae: Path
    audio_vae: Path
    nanovsr: Path | None


def resolve_h3_paths(
    model_root: Path | None = None,
    *,
    dit_override: Path | None = None,
    nanovsr_override: Path | None = None,
    vae_kind: str = "fast8",
) -> H3Paths:
    root = (model_root or DEFAULT_H3_ROOT).resolve()

    def _first(cands: list[Path]) -> Path | None:
        for p in cands:
            if p.is_file():
                return p.resolve()
        return None

    dit = dit_override.resolve() if dit_override else _first([
        root / "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors",
        root / "diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors",
        Path("/Volumes/BANQ/Workspace/locraft/models/SenseNova-Realita/diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors"),
    ])
    text_enc = _first([
        root / "text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors",
    ])
    tokenizer = _first([
        root / "tokenizer/tokenizer.json",
    ])
    cond_vae = _first([
        root / "vae/minimax_h3_video_vae_fp16.safetensors",
    ])
    fast8_vae = _first([
        root / "vae/minimax_h3_video_vae_fast8_bf16.safetensors",
        root / "vae/fast-8L/decoder.safetensors",
    ])
    video_vae = fast8_vae if (vae_kind == "fast8" and fast8_vae is not None) else cond_vae
    audio_vae = _first([
        root / "vae/minimax_h3_audio_vae_bf16.safetensors",
        root / "vae/minimax_h3_audio_vae_fp32.safetensors",
    ])
    nanovsr = nanovsr_override.resolve() if nanovsr_override else _first([
        root / "upscale_models/nanovsr_644k_x4.safetensors",
        DEFAULT_NANOVSR,
    ])

    missing = [
        k for k, v in (
            ("dit", dit),
            ("text_encoder", text_enc),
            ("condition_vae", cond_vae),
            ("video_vae", video_vae),
            ("audio_vae", audio_vae),
        )
        if v is None
    ]
    if missing:
        raise FileNotFoundError(f"Missing H3 MLX model components: {missing} under {root}")

    return H3Paths(
        dit=dit,  # type: ignore[arg-type]
        text_encoder=text_enc,  # type: ignore[arg-type]
        tokenizer=tokenizer,
        condition_vae=cond_vae,  # type: ignore[arg-type]
        video_vae=video_vae,  # type: ignore[arg-type]
        audio_vae=audio_vae,  # type: ignore[arg-type]
        nanovsr=nanovsr,
    )


def noise_schedule(steps: int, shift: float, schedule: str = "euler") -> list[float]:
    points = 50 if schedule == "picked50" else steps + 1
    step = -1.0 / (points - 1)
    result = []
    for i in range(points):
        if schedule == "picked50" and i not in (0, 16, 33, 49):
            continue
        base = 1.0 + step * i if i < points // 2 else -step * (points - 1 - i)
        result.append(float(shift * base / (1.0 + (shift - 1.0) * base)))
    return result


def temporal_position_grid(num_latent_frames: int, origin: float = 0.0) -> list[float]:
    out = []
    cur = origin
    for i in range(num_latent_frames):
        out.append(cur)
        cur += (5.0 / 3.0) * (1.0 if i % 5 == 0 else 4.0)
    return out


def _ceil_boundary(v: float) -> int:
    nearest = round(v)
    if abs(v - nearest) <= 1e-9:
        return int(nearest)
    return int(math.ceil(v))


@dataclass(frozen=True)
class ChunkSpec:
    frame_start: int
    frame_end: int
    audio_start: int
    audio_end: int
    video_frames: int


def build_chunk_specs(num_latent_frames: int, num_audio_latents: int, chunk_size: int = 5) -> list[ChunkSpec]:
    rel = temporal_position_grid(num_latent_frames, 0.0)
    specs = []
    fs = 0
    as_ = 0
    while fs < num_latent_frames:
        fe = min(fs + chunk_size, num_latent_frames)
        ae = num_audio_latents if fe == num_latent_frames else min(_ceil_boundary(rel[fe]), num_audio_latents)
        lt = fe - fs
        nb = (lt + 4) // 5
        specs.append(ChunkSpec(fs, fe, as_, ae, 4 * lt - 3 * nb))
        fs = fe
        as_ = ae
    return specs


def build_chunk_positions(spec: ChunkSpec, lh: int, lw: int, origin: float, time_shift: float) -> np.ndarray:
    lt = spec.frame_end - spec.frame_start
    ph, pw = lh // 2, lw // 2
    nv = lt * ph * pw
    at = spec.audio_end - spec.audio_start
    na = 2 * at
    pos = np.zeros((nv + na, 3), dtype=np.float32)
    area = math.sqrt(float(lh * lw))
    y_coords = np.array([((1.0 - lh / area) * 0.5 + y * 2.0 / area) * 32.0 for y in range(ph)], dtype=np.float32)
    x_coords = np.array([((1.0 - lw / area) * 0.5 + x * 2.0 / area) * 32.0 for x in range(pw)], dtype=np.float32)
    ftimes = temporal_position_grid(spec.frame_end, origin)

    row = 0
    for f in range(spec.frame_start, spec.frame_end):
        tval = float(ftimes[f] + time_shift)
        pos[row : row + ph * pw, 0] = tval
        pos[row : row + ph * pw, 1] = np.repeat(y_coords, pw)
        pos[row : row + ph * pw, 2] = np.tile(x_coords, ph)
        row += ph * pw

    low, high = float(x_coords[0]), float(x_coords[-1])
    t_aud = (origin + np.arange(spec.audio_start, spec.audio_end, dtype=np.float32) + time_shift).astype(np.float32)
    for ch in range(2):
        pos[row : row + at, 0] = t_aud
        pos[row : row + at, 2] = high if ch else low
        row += at
    return pos


def _align_h3_frames(frames: int) -> int:
    """Align frame count to `17*k + 5` (minimum 22) required by H3 Video VAE."""
    if frames < 22:
        return 22
    rem = (frames - 5) % 17
    if rem == 0:
        return frames
    return frames + (17 - rem)


def _reference_canvas(img_path: Path, max_pixels: int = 262144) -> tuple[int, int]:
    from PIL import Image, ImageOps

    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        iw, ih = im.size
    scale = min(1.0, math.sqrt(max_pixels / max(iw * ih, 1)))
    w = max(32, round(iw * scale / 32) * 32)
    h = max(32, round(ih * scale / 32) * 32)
    return int(w), int(h)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


class H3RealitaSessionMLX:
    """Persistent SenseNova-Realita-V1.0 MLX session supporting offline & live streaming."""

    def __init__(
        self,
        paths: H3Paths,
        *,
        condition_cache_dir: Path | None = None,
        upscale: int = 2,
        vae_tile_size: int = 16,
    ) -> None:
        self.paths = paths
        self.condition_cache_dir = condition_cache_dir
        self.upscale = upscale
        self.vae_tile_size = vae_tile_size
        self.dit: H3TransformerMLX | None = None
        self.vae_dec: H3VideoVAEDecoderMLX | None = None
        self.audio_vae: H3AudioVAEMLX | None = None
        self.vsr: NanoVSRMLX | None = None
        self._mem_cond_cache: dict[str, dict[str, Any]] = {}
        # Cap MLX Metal buffer pool so temporary activations/KV buffers never crowd macOS into swap on 24 GB Macs
        mx.set_cache_limit(512 * 1024 * 1024)

    def _ensure_dit_loaded(self) -> float:
        if self.dit is not None:
            return 0.0
        t0 = time.perf_counter()
        self.dit = H3TransformerMLX(self.paths.dit)
        return time.perf_counter() - t0

    def _ensure_decoders_loaded(self, need_audio: bool = False) -> float:
        t0 = time.perf_counter()
        if self.vae_dec is None:
            self.vae_dec = H3VideoVAEDecoderMLX(self.paths.video_vae, tile_size=self.vae_tile_size)
        if need_audio and self.audio_vae is None:
            self.audio_vae = H3AudioVAEMLX(self.paths.audio_vae)
        if self.upscale > 1 and self.paths.nanovsr is not None and self.vsr is None:
            self.vsr = NanoVSRMLX(self.paths.nanovsr)
        return time.perf_counter() - t0

    def prepare_conditions(
        self,
        *,
        image_path: Path,
        prompt: str,
        motion_prompt: str | None = None,
        reference_audio_path: Path | None = None,
        seed: int = 42,
        visual_cond_timestep: float = 0.999,
        reference_max_pixels: int = 262144,
    ) -> tuple[dict[str, Any], float, bool]:
        """Encode (or load cached) portrait VAE latent + Qwen3-VL global/motion embeddings."""
        h = hashlib.sha256()
        h.update(_sha256_file(image_path).encode())
        h.update(prompt.encode("utf-8"))
        h.update((motion_prompt or "").encode("utf-8"))
        if reference_audio_path is not None:
            h.update(_sha256_file(reference_audio_path).encode())
        h.update(f":{seed}:{visual_cond_timestep}:{reference_max_pixels}".encode())
        key = h.hexdigest()[:24]

        if key in self._mem_cond_cache:
            return self._mem_cond_cache[key], 0.0, True

        disk_file = (self.condition_cache_dir / f"{key}.npz") if self.condition_cache_dir else None
        if disk_file is not None and disk_file.is_file():
            t0 = time.perf_counter()
            d = np.load(disk_file)
            cond = {
                "ref_img_latent": d["ref_img_latent"],
                "ref_aud_latent": d["ref_aud_latent"] if "ref_aud_latent" in d else None,
                "global_emb": d["global_emb"],
                "global_tags": d["global_tags"].tolist(),
                "motion_emb": d["motion_emb"] if "motion_emb" in d else None,
                "motion_tags": d["motion_tags"].tolist() if "motion_tags" in d else [],
            }
            self._mem_cond_cache[key] = cond
            return cond, time.perf_counter() - t0, True

        # Ensure DiT is unloaded while running 32B Qwen3-VL encoder so 24 GB RAM stays super comfortable
        t0 = time.perf_counter()
        ref_w, ref_h = _reference_canvas(image_path, max_pixels=reference_max_pixels)
        ref_rgb = load_image_rgb_f32(image_path, ref_w, ref_h, unit_range=True)

        # 1. Encode portrait with FP16 Video VAE encoder
        vae_enc = H3VideoVAEEncoderMLX(self.paths.condition_vae)
        ref_img_latent = vae_enc.encode_image(ref_rgb)  # [1, lh, lw, 24]
        vae_enc.close()
        del vae_enc
        gc.collect()
        mx.clear_cache()

        # Apply noise augmentation at visual_cond_timestep (0.999)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(ref_img_latent.shape, dtype=np.float32)
        ref_img_latent = (visual_cond_timestep * ref_img_latent + (1.0 - visual_cond_timestep) * noise).astype(np.float32)

        # 2. Optional reference audio (RefA2VA)
        ref_aud_latent = None
        if reference_audio_path is not None:
            pcm_ref = load_audio_pcm_f32(reference_audio_path, sample_rate=32000, channels=2, duration=30.0)
            avae = self.audio_vae if self.audio_vae is not None else H3AudioVAEMLX(self.paths.audio_vae)
            ref_aud_latent = avae.encode(pcm_ref).astype(np.float32)
            if self.audio_vae is None:
                avae.close()

        # 3. Encode prompt + reference image via Qwen3-VL-32B MLX INT4
        qwen = Qwen3VLEncoderMLX(self.paths.text_encoder, self.paths.tokenizer)
        g_ids, g_tags, g_spans, g_pos = qwen.build_ref_prompt_inputs(
            prompt, ref_rgb, has_ref_audio=(reference_audio_path is not None)
        )
        global_emb = np.asarray(qwen.encode_text(g_ids, g_spans, g_pos), dtype=np.float32)
        motion_emb = None
        motion_tags: list[int] = []
        if motion_prompt:
            m_ids = qwen.tokenizer.encode(motion_prompt.strip(), add_special_tokens=False).ids
            motion_tags = [1] * len(m_ids)
            motion_emb = np.asarray(qwen.encode_text(m_ids), dtype=np.float32)
        qwen.close()
        del qwen
        gc.collect()
        mx.clear_cache()

        cond = {
            "ref_img_latent": ref_img_latent,
            "ref_aud_latent": ref_aud_latent,
            "global_emb": global_emb,
            "global_tags": g_tags,
            "motion_emb": motion_emb,
            "motion_tags": motion_tags,
        }
        self._mem_cond_cache[key] = cond
        if disk_file is not None:
            disk_file.parent.mkdir(parents=True, exist_ok=True)
            save_dict = {
                "ref_img_latent": ref_img_latent,
                "global_emb": global_emb,
                "global_tags": np.array(g_tags, dtype=np.int32),
            }
            if ref_aud_latent is not None:
                save_dict["ref_aud_latent"] = ref_aud_latent
            if motion_emb is not None:
                save_dict["motion_emb"] = motion_emb
                save_dict["motion_tags"] = np.array(motion_tags, dtype=np.int32)
            np.savez(disk_file, **save_dict)

        return cond, time.perf_counter() - t0, False

    def generate(
        self,
        *,
        image_path: Path,
        width: int,
        height: int,
        frames: int,
        driving_audio_path: Path | None = None,
        reference_audio_path: Path | None = None,
        prompt: str | None = None,
        motion_prompt: str | None = None,
        steps: int = 4,
        schedule: str = "euler",
        sampler: str = "renoise",
        video_shift: float = 5.0,
        audio_shift: float = 3.0,
        seed: int = 42,
        reuse_last_step_kv: bool = False,
        kv_bits: int = 0,
        on_chunk_rgb: Callable[[int, np.ndarray, dict[str, float]], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Run 17-frame causal KV-cache streaming generation. Returns `(rgb24, audio_32k_2l, report)`."""
        if width % 32 != 0 or height % 32 != 0:
            raise ValueError(f"H3 dimensions ({width}x{height}) must be multiples of 32")

        aligned_frames = _align_h3_frames(frames)
        total_lt = ((aligned_frames - 5) // 17) * 5 + 2
        total_at = int(round((aligned_frames / 24.0) * 40.0))
        lh, lw = height // 16, width // 16
        specs = build_chunk_specs(total_lt, total_at, chunk_size=5)
        num_chunks = len(specs)
        resolved_kv_bits = kv_bits if kv_bits in (4, 8, 16) else (4 if (width * height) > (384 * 640) else 8)

        prompt_text = prompt or OFFICIAL_REFA2V_GLOBAL_PROMPT
        motion_text = motion_prompt if motion_prompt is not None else (OFFICIAL_REFA2V_MOTION_PROMPT if driving_audio_path else None)
        driving_audio = driving_audio_path is not None

        mx.reset_peak_memory()
        t_wall_0 = time.perf_counter()
        timings: dict[str, float] = {}

        # 1. Conditions (portrait VAE + Qwen3-VL-32B, cached!)
        cond, cond_s, cond_hit = self.prepare_conditions(
            image_path=image_path,
            prompt=prompt_text,
            motion_prompt=motion_text,
            reference_audio_path=reference_audio_path,
            seed=seed,
        )
        timings["cond_encode_s"] = round(cond_s, 3)
        print(json.dumps({"stage": "h3_cond", "seconds": timings["cond_encode_s"], "cache_hit": cond_hit}), file=sys.stderr, flush=True)

        # 2. Encode driving audio BEFORE loading DiT (and immediately release audio VAE to save 0.30 GiB!)
        driving_audio_latent = None
        source_pcm = None
        if driving_audio and driving_audio_path is not None:
            t_a = time.perf_counter()
            target_samples = ((math.ceil(aligned_frames / 24.0 * 32000.0) + 799) // 800) * 800
            pcm = load_audio_pcm_f32(driving_audio_path, sample_rate=32000, channels=2, duration=aligned_frames / 24.0)
            source_pcm = np.zeros((2, target_samples), dtype=np.float32)
            n_copy = min(pcm.shape[1], target_samples)
            if n_copy > 0:
                source_pcm[:, :n_copy] = pcm[:, :n_copy]
            avae_tmp = self.audio_vae if self.audio_vae is not None else H3AudioVAEMLX(self.paths.audio_vae)
            driving_audio_latent = avae_tmp.encode(source_pcm)  # [2, total_at, 32]
            if self.audio_vae is None:
                avae_tmp.close()
                del avae_tmp
                gc.collect()
                mx.clear_cache()
            timings["driving_audio_encode_s"] = round(time.perf_counter() - t_a, 3)

        # 3. Load DiT + Video Decoder/SR (resident!)
        timings["dit_load_s"] = round(self._ensure_dit_loaded(), 3)
        timings["decoders_load_s"] = round(self._ensure_decoders_loaded(need_audio=False), 3)
        assert self.dit is not None and self.vae_dec is not None
        print(json.dumps({
            "stage": "h3_load",
            "dit_load_s": timings["dit_load_s"],
            "decoders_load_s": timings["decoders_load_s"],
            "kv_bits": resolved_kv_bits,
            "active_gib": round(mx.get_active_memory() / (1024 ** 3), 2),
        }), file=sys.stderr, flush=True)

        # 4. Refine text (loads 1.6 GB token_refiner once and frees it!) & Prefill KV-cache
        t_pre = time.perf_counter()
        if cond["motion_emb"] is not None:
            global_refined, motion_refined = self.dit.refine_text_batch([
                mx.array(cond["global_emb"], dtype=mx.float32),
                mx.array(cond["motion_emb"], dtype=mx.float32),
            ])
        else:
            global_refined = self.dit.refine_text(mx.array(cond["global_emb"], dtype=mx.float32))
            motion_refined = None
        global_tags = cond["global_tags"]
        motion_tags = cond["motion_tags"]

        kv_cache = H3KVCacheMLX(self.dit.num_blocks, kv_bits=resolved_kv_bits)
        n_global = global_refined.shape[0]
        global_pos = np.zeros((n_global, 3), dtype=np.float32)
        global_pos[:, 0] = np.arange(n_global, dtype=np.float32)
        self.dit.prefill_kv(global_refined, [1.0], global_tags, global_pos, None, kv_cache, "global", [], persist=True)

        # Reference block [ref_video | optional ref_audio]
        ref_img_lat = mx.array(cond["ref_img_latent"], dtype=mx.float32)
        ref_img_h, ref_img_w = ref_img_lat.shape[1], ref_img_lat.shape[2]
        ref_v_emb = self.dit.embed_video_patches(ref_img_lat)
        n_ref_v = ref_v_emb.shape[0]
        ref_aud_lat = cond["ref_aud_latent"]
        n_ref_a = 0
        if ref_aud_lat is not None:
            ref_a_emb = self.dit.embed_audio_patches(mx.array(ref_aud_lat, dtype=mx.float32))
            n_ref_a = ref_a_emb.shape[0]
            ref_hidden = mx.concatenate([ref_v_emb, ref_a_emb], axis=0)
        else:
            ref_hidden = ref_v_emb

        ref_pos = np.zeros((n_ref_v + n_ref_a, 3), dtype=np.float32)
        ca = math.sqrt(float(ref_img_h * ref_img_w))
        ry = np.array([((1.0 - ref_img_h / ca) * 0.5 + y * 2.0 / ca) * 32.0 for y in range(ref_img_h // 2)], dtype=np.float32)
        rx = np.array([((1.0 - ref_img_w / ca) * 0.5 + x * 2.0 / ca) * 32.0 for x in range(ref_img_w // 2)], dtype=np.float32)
        ref_pos[:n_ref_v, 0] = float(n_global)
        ref_pos[:n_ref_v, 1] = np.repeat(ry, ref_img_w // 2)
        ref_pos[:n_ref_v, 2] = np.tile(rx, ref_img_h // 2)
        if n_ref_a > 0 and ref_aud_lat is not None:
            ta = math.sqrt(float(lh * lw))
            low_x = ((1.0 - lw / ta) * 0.5) * 32.0
            high_x = ((1.0 - lw / ta) * 0.5 + (lw // 2 - 1) * 2.0 / ta) * 32.0
            rat = ref_aud_lat.shape[1]
            t_ra = (n_global + 1.0 + np.arange(rat, dtype=np.float32)).astype(np.float32)
            ref_pos[n_ref_v : n_ref_v + rat, 0] = t_ra
            ref_pos[n_ref_v : n_ref_v + rat, 2] = low_x
            ref_pos[n_ref_v + rat :, 0] = t_ra
            ref_pos[n_ref_v + rat :, 2] = high_x

        ref_timesteps = [0.999, 1.0] if n_ref_a > 0 else [0.999]
        ref_mod_rows = [0] * n_ref_v + [5] * n_ref_a
        self.dit.prefill_kv(ref_hidden, ref_timesteps, ref_mod_rows, ref_pos, global_pos, kv_cache, "reference", ["global"], persist=True)

        has_motion = motion_refined is not None and motion_refined.shape[0] > 0
        motion_pos = np.zeros((0, 3), dtype=np.float32)
        pref_gr_pos = np.concatenate([global_pos, ref_pos], axis=0)
        if has_motion and motion_refined is not None:
            nm = motion_refined.shape[0]
            motion_pos = np.zeros((nm, 3), dtype=np.float32)
            motion_pos[:, 0] = np.arange(nm, dtype=np.float32) + 20000.0
            self.dit.prefill_kv(motion_refined, [1.0], motion_tags, motion_pos, pref_gr_pos, kv_cache, "prompt", ["global", "reference"], persist=True)

        # Merge immutable pre-roped static prefixes into one contiguous entry to reduce per-layer dequant/concat!
        kv_cache.merge_entries(["global", "reference"], "prefix_gr", erase_sources=True)
        if has_motion:
            pref_grp_pos = np.concatenate([pref_gr_pos, motion_pos], axis=0)
            kv_cache.merge_entries(["prefix_gr", "prompt"], "prefix_grp", erase_sources=False)
            kv_cache.erase_entry("prompt")
        else:
            pref_grp_pos = pref_gr_pos

        timings["prefill_s"] = round(time.perf_counter() - t_pre, 3)

        # 5. Streaming 17-frame chunk loop
        sv = noise_schedule(steps, video_shift, schedule)
        sa = noise_schedule(steps, audio_shift, schedule)
        renoise = (sampler == "renoise")
        sink_chunk_num = 1
        latest_chunk_num = 2
        audio_latest_chunk_num = 7
        max_rope_offset = 7
        media_origin = 30000.0

        ftimes_all = temporal_position_grid(total_lt, media_origin)

        def rope_shift_for(chunk_idx: int, cur_idx: int) -> float:
            if chunk_idx < sink_chunk_num or cur_idx <= max_rope_offset:
                return 0.0
            return ftimes_all[specs[max_rope_offset].frame_start] - ftimes_all[specs[cur_idx].frame_start]

        rng = np.random.default_rng(seed)
        renoise_rng = np.random.default_rng(seed ^ 0x9E3779B97F4A7C15)

        all_video_latents = np.zeros((total_lt, lh, lw, 24), dtype=np.float32)
        all_audio_latents = np.zeros((2, total_at, 32), dtype=np.float32)

        vae_windows = max(1, (aligned_frames - 5) // 17)
        vae_win_idx = 0
        vae_emitted = 0
        vae_overlap: np.ndarray | None = None
        rgb_chunks: list[np.ndarray] = []

        total_denoise_s = 0.0
        total_kv_commit_s = 0.0
        total_vae_s = 0.0
        total_nanovsr_s = 0.0
        ttff_s = 0.0
        loop_t0 = time.perf_counter()

        for c, sp in enumerate(specs):
            clt = sp.frame_end - sp.frame_start
            cat = sp.audio_end - sp.audio_start

            full_hist = set(range(min(c, sink_chunk_num))) | set(range(max(0, c - latest_chunk_num + 1), c))
            aud_hist = set(range(max(0, c - audio_latest_chunk_num + 1), c))
            union_hist = sorted(full_hist | aud_hist)

            clean_keys = ["prefix_gr"]
            clean_pos_parts = [pref_gr_pos]
            noisy_keys = ["prefix_grp" if has_motion else "prefix_gr"]
            noisy_pos_parts = [pref_grp_pos]

            for hi in union_hist:
                is_full = hi in full_hist
                kname = (f"chunk_{hi}" if is_full else f"audio_chunk_{hi}")
                hpos = build_chunk_positions(specs[hi], lh, lw, media_origin, rope_shift_for(hi, c))
                if not is_full:
                    hnv = (specs[hi].frame_end - specs[hi].frame_start) * (lh // 2) * (lw // 2)
                    hpos = hpos[hnv:]
                clean_keys.append(kname)
                clean_pos_parts.append(hpos)
                noisy_keys.append(kname)
                noisy_pos_parts.append(hpos)

            clean_prefix_pos = np.concatenate(clean_pos_parts, axis=0)
            noisy_prefix_pos = np.concatenate(noisy_pos_parts, axis=0)
            chunk_pos = build_chunk_positions(sp, lh, lw, media_origin, rope_shift_for(c, c))

            dev_v = mx.array(rng.standard_normal((clt, lh, lw, 24), dtype=np.float32))
            if driving_audio and driving_audio_latent is not None:
                dev_a = mx.array(driving_audio_latent[:, sp.audio_start : sp.audio_end, :], dtype=mx.float32)
            else:
                dev_a = mx.array(rng.standard_normal((2, cat, 32), dtype=np.float32))

            d_t0 = time.perf_counter()
            can_persist_roped = (num_chunks <= max_rope_offset + 1) or (c == 0)
            for s in range(steps):
                persist_now = reuse_last_step_kv and (c + 1 < num_chunks) and (s == steps - 1)
                vel_v, vel_a = self.dit.forward_chunk_kv(
                    dev_v, dev_a,
                    1.0 - sv[s],
                    1.0 if driving_audio else (1.0 - sa[s]),
                    chunk_pos, noisy_prefix_pos, kv_cache,
                    f"chunk_{c}" if persist_now else "noisy",
                    noisy_keys,
                    persist=persist_now, clean_only=False,
                    persist_roped=(can_persist_roped if persist_now else False),
                )
                assert vel_v is not None and vel_a is not None
                if renoise:
                    x0_v = dev_v + sv[s] * vel_v
                    if sv[s + 1] > 0.0:
                        eps_v = mx.array(renoise_rng.standard_normal(dev_v.shape, dtype=np.float32))
                        dev_v = (1.0 - sv[s + 1]) * x0_v + sv[s + 1] * eps_v
                    else:
                        dev_v = x0_v
                    if not driving_audio:
                        x0_a = dev_a + sa[s] * vel_a
                        if sa[s + 1] > 0.0:
                            eps_a = mx.array(renoise_rng.standard_normal(dev_a.shape, dtype=np.float32))
                            dev_a = (1.0 - sa[s + 1]) * x0_a + sa[s + 1] * eps_a
                        else:
                            dev_a = x0_a
                else:
                    dev_v = dev_v + (sv[s] - sv[s + 1]) * vel_v
                    if not driving_audio:
                        dev_a = dev_a + (sa[s] - sa[s + 1]) * vel_a
                mx.eval(dev_v, dev_a)

            denoise_s = time.perf_counter() - d_t0
            total_denoise_s += denoise_s

            kv_commit_s = 0.0
            if c + 1 < num_chunks:
                kv_t0 = time.perf_counter()
                if not reuse_last_step_kv:
                    self.dit.forward_chunk_kv(
                        dev_v, dev_a, 1.0, 1.0, chunk_pos, clean_prefix_pos,
                        kv_cache, f"chunk_{c}", clean_keys,
                        persist=True, clean_only=True, persist_roped=can_persist_roped,
                    )
                # Prune expired KV entries
                nxt = c + 1
                keep_full = set(range(min(nxt, sink_chunk_num))) | set(range(max(0, nxt - latest_chunk_num + 1), nxt))
                keep_aud = set(range(max(0, nxt - audio_latest_chunk_num + 1), nxt)) - keep_full
                for i in range(nxt):
                    ck, ak = f"chunk_{i}", f"audio_chunk_{i}"
                    if kv_cache.has_entry(ck) and i not in keep_full:
                        if i in keep_aud:
                            inv = (specs[i].frame_end - specs[i].frame_start) * (lh // 2) * (lw // 2)
                            ina = 2 * (specs[i].audio_end - specs[i].audio_start)
                            kv_cache.keep_audio_slice(ck, ak, inv, ina)
                        else:
                            kv_cache.erase_entry(ck)
                    if kv_cache.has_entry(ak) and i not in keep_aud:
                        kv_cache.erase_entry(ak)
                kv_commit_s = time.perf_counter() - kv_t0
                total_kv_commit_s += kv_commit_s

            all_video_latents[sp.frame_start : sp.frame_end] = np.asarray(dev_v, dtype=np.float32)
            all_audio_latents[:, sp.audio_start : sp.audio_end, :] = np.asarray(dev_a, dtype=np.float32)

            # Decode any ready 7-latent FAST8 VAE windows immediately!
            chunk_vae_s = 0.0
            chunk_sr_s = 0.0
            while vae_win_idx < vae_windows:
                need_end = min(vae_win_idx * 5 + 7, total_lt)
                if sp.frame_end < need_end:
                    break
                win7 = np.empty((7, lh, lw, 24), dtype=np.float32)
                for j in range(7):
                    win7[j] = all_video_latents[min(vae_win_idx * 5 + j, total_lt - 1)]
                is_last_win = (vae_win_idx == vae_windows - 1)
                t_v = time.perf_counter()
                rgb_u8, vae_overlap = self.vae_dec.decode_streaming_window_rgb24(
                    win7, vae_overlap, is_last_win, aligned_frames - vae_emitted
                )
                chunk_vae_s += time.perf_counter() - t_v
                total_vae_s += chunk_vae_s

                if self.vsr is not None and self.upscale > 1:
                    t_sr = time.perf_counter()
                    rgb_u8 = self.vsr.upscale_rgb24(rgb_u8, scale=self.upscale, window_size=15)
                    sr_dt = time.perf_counter() - t_sr
                    chunk_sr_s += sr_dt
                    total_nanovsr_s += sr_dt

                if ttff_s == 0.0:
                    ttff_s = timings["prefill_s"] + (time.perf_counter() - loop_t0)

                if on_chunk_rgb is not None:
                    on_chunk_rgb(vae_win_idx, rgb_u8, {"denoise_s": denoise_s, "kv_commit_s": kv_commit_s, "vae_s": chunk_vae_s, "sr_s": chunk_sr_s})
                rgb_chunks.append(rgb_u8)
                vae_emitted += int(rgb_u8.shape[0])
                vae_win_idx += 1

            mx.clear_cache()
            print(json.dumps({
                "stage": f"h3_chunk_{c}",
                "frames_emitted": vae_emitted,
                "denoise_s": round(denoise_s, 3),
                "kv_commit_s": round(kv_commit_s, 3),
                "vae_s": round(chunk_vae_s, 3),
                "sr_s": round(chunk_sr_s, 3),
                "active_gib": round(mx.get_active_memory() / (1024 ** 3), 2),
            }), file=sys.stderr, flush=True)

        kv_cache.clear()
        mx.clear_cache()

        full_rgb = np.concatenate(rgb_chunks, axis=0)[:frames]

        # Decode audio if RefA2VA (otherwise return driving audio)
        audio_out_32k: np.ndarray | None = source_pcm
        if not driving_audio:
            t_ad = time.perf_counter()
            avae_dec = self.audio_vae if self.audio_vae is not None else H3AudioVAEMLX(self.paths.audio_vae)
            audio_out_32k = avae_dec.decode(all_audio_latents)
            if self.audio_vae is None:
                avae_dec.close()
            timings["audio_decode_s"] = round(time.perf_counter() - t_ad, 3)

        timings["denoise_s"] = round(total_denoise_s, 3)
        timings["kv_commit_s"] = round(total_kv_commit_s, 3)
        timings["vae_decode_s"] = round(total_vae_s, 3)
        timings["nanovsr_s"] = round(total_nanovsr_s, 3)
        timings["ttff_s"] = round(ttff_s, 3)

        video_gen_s = timings["prefill_s"] + total_denoise_s + total_kv_commit_s + total_vae_s + total_nanovsr_s
        n_frames = int(full_rgb.shape[0])
        out_h, out_w = int(full_rgb.shape[1]), int(full_rgb.shape[2])
        report = {
            "engine": "h3-realita-mlx",
            "mode": "refa2v" if driving_audio else "refa2va",
            "base_size": [width, height],
            "output_size": [out_w, out_h],
            "upscale": self.upscale,
            "kv_bits": resolved_kv_bits,
            "frames": n_frames,
            "aligned_frames": aligned_frames,
            "chunks": num_chunks,
            "steps": steps,
            "sampler": sampler,
            "seed": seed,
            "dit": str(self.paths.dit),
            "video_vae": str(self.paths.video_vae),
            "timings": timings,
            "video_gen_s": round(video_gen_s, 3),
            "video_gen_fps": round(n_frames / max(video_gen_s, 1e-6), 2),
            "total_wall_s": round(time.perf_counter() - t_wall_0, 3),
            "peak_memory_gib": round(mx.get_peak_memory() / (1024 ** 3), 2),
        }
        return full_rgb, audio_out_32k, report
