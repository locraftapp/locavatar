#!/usr/bin/env python3
"""RTX 4090 (24 GB) Streaming Video Editing CLI for JoyAI-Video-Edit-1.1 (face++).

Uses:
  - MiMo-VL-7B-RL-2508 (BF16 on GPU for ~0.4s prompt+anchor encoding, then fully unloaded to 0 GiB!)
  - JoyAIDiT4090 (FP8 E4M3 Image stream + INT4 g128 Text stream, ~11.6 GiB on GPU, 2-step Euler)
  - XVAEChunkCausal (BF16 channels_last_3d, ~1.43 GiB on GPU, seamless pseudo-latent chunk decode)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2Tokenizer, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joyai_dit import (
    FlowMatchDiscreteScheduler,
    JoyAIDiT4090,
    SELF_ATTN_MODE_REF_IMAGE_CACHE,
)
from joyai_vae import XVAEChunkCausal

PROMPT_TEMPLATE_MULTI_IMG = (
    "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "{}<|im_start|>assistant\n"
)
PROMPT_TEMPLATE_IMAGE = (
    "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)

PE_SYSTEM_PROMPT = (
    "You write precise English instructions for video-to-video editing. "
    "Use the source frame to interpret the user's requested changes. "
    "Preserve the user's intent and explicit exceptions, and return only the final editing prompt."
)

PE_V2V_TEMPLATE = (
    "User request: {user_prompt}\n"
    "The provided images are sampled SOURCE VIDEO FRAMES showing the video to edit across its shots.\n"
    "Return ONLY one cohesive English paragraph (55-105 words), starting directly with an action verb (e.g., Transform / Turn / Make / Dress / Remove). "
    "Never start with 'In the source frame'. No thinking tags, no labels, no lists, no preamble.\n"
    "Rules:\n"
    "- Inspect ALL provided frames carefully to ground every visible person, animal, outfit, accessory, and scene detail.\n"
    "- Never add extra people, animals, or objects that do not exist in the source video; strictly preserve the exact count and positions of all subjects.\n"
    "- For style/era/scene transformations (e.g. aristocratic castle style), explicitly specify period outfits, hairstyles, and architectural background details while preserving original faces, poses, and framing.\n"
    "- When adding colorful items (e.g. colorful hats), explicitly name varied colors (such as red, blue, green, purple, yellow) so another edit's color (such as hot pink sunglasses) does not bleed onto them, and keep hats small and perched on top of heads so faces and eyes remain completely visible.\n"
    "- For attribute/color edits on existing accessories (e.g. turning sunglasses hot pink), ONLY modify the specific subject(s) that visibly wear that accessory in the source frames; keep all other subjects' eyes bare and natural.\n"
    "- End with one brief clause preserving unedited motion, expressions, and camera framing."
)


def snap_multiple(v: int, m: int = 24) -> int:
    return max(m, int(round(v / m)) * m)


def current_vram_gib() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024 ** 3)


def load_video_rgb_frames(video_path: Path, target_w: int, target_h: int, fps: int = 24, max_frames: int = 0) -> list[Image.Image]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-an",
        "-vf", f"fps={fps}:round=up,scale={target_w}:{target_h}:flags=bicubic",
    ]
    if max_frames > 0:
        cmd.extend(["-frames:v", str(max_frames)])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    raw = subprocess.check_output(cmd)
    frame_bytes = target_w * target_h * 3
    n = len(raw) // frame_bytes
    if n == 0:
        raise RuntimeError(f"No frames decoded from {video_path}")
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, target_h, target_w, 3)
    return [Image.fromarray(arr[i], mode="RGB") for i in range(n)]


def write_mp4_from_rgb(frames: list[np.ndarray], out_path: Path, fps: int = 24) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")


def encode_prompt_mimo(
    mimo_dir: Path,
    prompt: str,
    anchor_frame: Image.Image,
    device: torch.device,
    max_seq_len: int = 1024,
    enhance_prompt: bool = False,
    pe_frames: list[Image.Image] | None = None,
) -> tuple[torch.Tensor, str, float, float, float]:
    """Optionally enhance prompt and encode (anchor_frame, prompt) via MiMo-VL-7B-RL-2508, then unload completely."""
    t0 = time.perf_counter()
    tokenizer = Qwen2Tokenizer.from_pretrained(str(mimo_dir), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(mimo_dir), local_files_only=True, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(mimo_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model = model.to(device).eval().requires_grad_(False)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    peak_vram = current_vram_gib()

    t1 = time.perf_counter()
    effective_prompt = prompt.strip()
    # Official JoyAI serving runs a VLM Prompt Enhancer (PE) for short user prompts before MLLM encoding.
    # Reuse the already-loaded MiMo-VL-7B with up to 3 sampled source frames before dropping lm_head.
    if enhance_prompt and len(effective_prompt.split()) < 45:
        src_ims = pe_frames if pe_frames else [anchor_frame]
        pe_ims: list[Image.Image] = []
        for im in src_ims[:3]:
            pe_scale = (384 * 384 / max(im.width * im.height, 1)) ** 0.5
            pe_ims.append(im.resize(
                (max(1, int(round(im.width * pe_scale))), max(1, int(round(im.height * pe_scale)))),
                Image.BILINEAR,
            ))
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in pe_ims]
        content.append({"type": "text", "text": PE_V2V_TEMPLATE.format(user_prompt=effective_prompt)})
        msgs = [
            {"role": "system", "content": PE_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        pe_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n</think>\n"
        pe_inputs = processor(text=[pe_text], images=pe_ims, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**pe_inputs, max_new_tokens=150, do_sample=False)
        decoded = processor.batch_decode(gen[:, pe_inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if "</think>" in decoded:
            decoded = decoded.split("</think>")[-1].strip()
        paras = [p.strip() for p in decoded.splitlines() if p.strip()]
        if paras:
            cand = paras[0]
            if len(cand.split()) >= 12:
                effective_prompt = cand
        del gen, pe_inputs
        torch.cuda.empty_cache()

    model.lm_head = torch.nn.Identity()
    user_id = tokenizer.convert_tokens_to_ids("user")
    img_prefix = tokenizer(PROMPT_TEMPLATE_IMAGE.split("{}")[0]).input_ids
    drop_idx = img_prefix.index(user_id)

    wrapped = f"<|im_start|>user\n<image>\n{effective_prompt}<|im_end|>\n"
    wrapped = wrapped.replace("<image>\n", "<|vision_start|><|image_pad|><|vision_end|>")
    formatted = PROMPT_TEMPLATE_MULTI_IMG.format(wrapped)

    # Exact VIT_FIXED_SIZE = 512 area resize from deploy/xvideo/models/pipeline.py:131-162
    target_area = 512 * 512
    scale = (target_area / max(anchor_frame.width * anchor_frame.height, 1)) ** 0.5
    vit_h = max(1, int(round(anchor_frame.height * scale)))
    vit_w = max(1, int(round(anchor_frame.width * scale)))
    resized_anchor = anchor_frame.resize((vit_w, vit_h), Image.BILINEAR)

    inputs = processor(text=[formatted], images=[resized_anchor], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]
        prompt_embeds = last_hidden[:, drop_idx:]
        if prompt_embeds.shape[1] > max_seq_len:
            prompt_embeds = prompt_embeds[:, -max_seq_len:, :]
        prompt_embeds_cpu = prompt_embeds.to(dtype=torch.bfloat16).cpu().contiguous()

    torch.cuda.synchronize()
    enc_s = time.perf_counter() - t1
    peak_vram = max(peak_vram, current_vram_gib())

    del out, last_hidden, prompt_embeds, inputs, model, processor, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return prompt_embeds_cpu, effective_prompt, load_s, enc_s, peak_vram


def frames_to_vae_tensor(frames: list[Image.Image], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.stack([np.asarray(im, dtype=np.uint8) for im in frames], axis=0)  # [T, H, W, 3]
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    t = t.permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # [1, 3, T, H, W]
    t = (t / 127.5 - 1.0).to(dtype=dtype).to(memory_format=torch.channels_last_3d)
    return t


def vae_tensor_to_rgb_list(pixels: torch.Tensor) -> list[np.ndarray]:
    # pixels: [1, 3, T, H, W] in [-1, 1]
    u8 = (
        (pixels[0].float() * 0.5 + 0.5)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 3, 0)
        .contiguous()
        .cpu()
        .numpy()
    )
    return [u8[i] for i in range(u8.shape[0])]


def resize_ref_image_for_vae(img: Image.Image, base_size: int = 768) -> Image.Image:
    w, h = img.size
    scale = math.sqrt((base_size * base_size) / max(1, w * h))
    nw = snap_multiple(int(round(w * scale)), 24)
    nh = snap_multiple(int(round(h * scale)), 24)
    return img.convert("RGB").resize((nw, nh), Image.BICUBIC)


def get_chunk_window(chunk_idx: int, local_window_size: int = 3, global_sink: bool = True) -> list[int]:
    if global_sink and chunk_idx > 0:
        tail_start = max(1, chunk_idx - max(local_window_size - 1, 1) + 1)
        return [0] + list(range(tail_start, chunk_idx + 1))
    return list(range(max(0, chunk_idx - local_window_size + 1), chunk_idx + 1))


def gather_temporal_ids(selected_chunk_ids: list[int], max_temporal_ids: int = 8) -> torch.Tensor:
    abs_ids = torch.tensor(selected_chunk_ids, dtype=torch.long)
    shift = max(0, int(abs_ids.max().item()) - max_temporal_ids)
    return (abs_ids - shift).clamp_min(0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dit-ckpt", type=Path, required=True, help="Quantized joyai_video_edit_1101_face++_4090.safetensors")
    p.add_argument("--vae-dir", type=Path, required=True, help="Directory with vae/config.json and diffusion_pytorch_model.safetensors")
    p.add_argument("--mimo-dir", type=Path, required=True, help="Directory with MiMo-VL-7B-RL-2508")
    p.add_argument("--video", type=Path, required=True, help="Input source video MP4")
    p.add_argument("--prompt", type=str, default="", help="Edit instruction prompt")
    p.add_argument("--prompt-file", type=Path, default=None, help="Optional file containing prompt")
    p.add_argument("--reference-image", "--ref", type=Path, default=None, help="Optional reference image for RV2V")
    p.add_argument("--width", type=int, default=0, help="Target width (auto-snapped to multiple of 24; 0 = auto from source)")
    p.add_argument("--height", type=int, default=0, help="Target height (auto-snapped to multiple of 24; 0 = auto from source)")
    p.add_argument("--short-side", type=int, default=480, help="Auto short-side when width/height=0 (default 480)")
    p.add_argument("--frames", type=int, default=0, help="Max frames at 24 fps (0 = full video)")
    p.add_argument("--duration", type=float, default=0.0, help="Duration in seconds at 24 fps (overrides frames if > 0)")
    p.add_argument("--steps", type=int, default=2, help="Denoise steps per chunk (default 2)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enhance-prompt", action=argparse.BooleanOptionalAction, default=True,
                   help="Use built-in MiMo-VL-7B Prompt Enhancer for short (<45w) text prompts (default True)")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    prompt_text = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt.strip()
    if not prompt_text:
        raise ValueError("Provide --prompt or --prompt-file")

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Probe source geometry
    cap = cv2.VideoCapture(str(args.video))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if src_w <= 0 or src_h <= 0:
        raise RuntimeError(f"Failed to read video dimensions from {args.video}")

    if args.width > 0 and args.height > 0:
        width, height = snap_multiple(args.width, 24), snap_multiple(args.height, 24)
    else:
        scale = args.short_side / min(src_w, src_h)
        width = snap_multiple(int(round(src_w * scale)), 24)
        height = snap_multiple(int(round(src_h * scale)), 24)

    max_frames = args.frames
    if args.duration > 0:
        max_frames = max(1, int(round(args.duration * 24)))

    wall_t0 = time.perf_counter()
    source_frames = load_video_rgb_frames(args.video, width, height, fps=24, max_frames=max_frames)
    expected_frames = len(source_frames)

    # Phase A: Encode prompt + frame 0 via MiMo-VL-7B (then unload completely for 24 GB 4090 headroom!)
    use_pe = bool(args.enhance_prompt and (args.reference_image is None or not args.reference_image.is_file()))
    pe_sample_indices = sorted({0, expected_frames // 2, max(0, expected_frames - 1)})
    pe_frames = [source_frames[i] for i in pe_sample_indices]
    prompt_embeds_cpu, effective_prompt, mimo_load_s, mimo_enc_s, peak_vram = encode_prompt_mimo(
        args.mimo_dir, prompt_text, source_frames[0], device, enhance_prompt=use_pe, pe_frames=pe_frames
    )

    # Phase B: Load XVAEChunkCausal (~1.43 GiB) + JoyAIDiT4090 (~11.6 GiB)
    t_vae_load = time.perf_counter()
    vae = XVAEChunkCausal.from_pretrained(args.vae_dir, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    vae_load_s = time.perf_counter() - t_vae_load
    peak_vram = max(peak_vram, current_vram_gib())

    t_dit_load = time.perf_counter()
    dit = JoyAIDiT4090.from_quantized_safetensors(args.dit_ckpt, device=device)
    torch.cuda.synchronize()
    dit_load_s = time.perf_counter() - t_dit_load
    peak_vram = max(peak_vram, current_vram_gib())

    scheduler = FlowMatchDiscreteScheduler(num_train_timesteps=1000, shift=5.159, reverse=True)
    prompt_embeds = prompt_embeds_cpu.to(device=device, dtype=torch.bfloat16)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    # Optional reference image prefill (RV2V)
    ref_image_kv_prefilled = False
    ref_prefill_s = 0.0
    if args.reference_image is not None and args.reference_image.is_file():
        t_rp = time.perf_counter()
        ref_img = resize_ref_image_for_vae(Image.open(args.reference_image), base_size=768)
        ref_t = frames_to_vae_tensor([ref_img], device, torch.bfloat16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_lat = vae.encode(ref_t, normalize=True, deterministic=False)[:, :, :1].to(torch.bfloat16)
            dit(
                hidden_states=ref_lat,
                timestep=torch.zeros((1,), device=device, dtype=torch.bfloat16),
                encoder_hidden_states=prompt_embeds,
                current_temporal_ids=torch.zeros((1, 1), device=device, dtype=torch.long),
                kv_cache_mode="store",
                kv_cache_chunk_id=-1,
                kv_cache_selected_chunk_ids=[],
                kv_cache_pre_rope=False,
                self_attn_input_mode=SELF_ATTN_MODE_REF_IMAGE_CACHE,
                skip_text_stream=True,
            )
        ref_image_kv_prefilled = True
        torch.cuda.synchronize()
        ref_prefill_s = time.perf_counter() - t_rp
        peak_vram = max(peak_vram, current_vram_gib())

    ffactor_t = vae.ffactor_temporal  # 8
    latent_h = height * vae.stem.group // vae.stem.stride // vae.ffactor_spatial
    latent_w = width * vae.stem.group // vae.stem.stride // vae.ffactor_spatial
    latent_c = vae.latent_channels  # 64

    # Warmup cuDNN Conv3d algorithms for T=1/9 encode and T=1/2 decode (excluded from streaming latency,
    # matching official joyomni_streaming.py warmup_encode / warmup_decode)
    t_warm = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for wt in (1, 1 + ffactor_t):
            wx = torch.zeros((1, 3, wt, height, width), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d)
            _ = vae.encode(wx, normalize=False, deterministic=True)
            del wx
        for wt in (1, 2):
            wz = torch.zeros((1, latent_c, wt, latent_h, latent_w), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d)
            _ = vae.decode(wz, denormalize=False)
            del wz
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_warm
    peak_vram = max(peak_vram, current_vram_gib())

    # Build streaming chunks: chunk 0 = [frame 0], chunks 1..N = 8 frames each (pad last chunk if partial)
    chunks_in: list[tuple[list[Image.Image], int]] = [(source_frames[:1], 1)]
    pos = 1
    while pos < expected_frames:
        part = source_frames[pos: pos + ffactor_t]
        valid = len(part)
        if valid < ffactor_t:
            part = part + [part[-1]] * (ffactor_t - valid)
        chunks_in.append((part, valid))
        pos += ffactor_t

    out_rgb_frames: list[np.ndarray] = []
    prev_source_frame: torch.Tensor | None = None
    pseudo_latent: torch.Tensor | None = None

    vae_enc_s = 0.0
    dit_denoise_s = 0.0
    kv_store_s = 0.0
    vae_dec_s = 0.0
    pseudo_enc_s = 0.0
    ttff_s = 0.0
    steady_s = 0.0
    steady_frames = 0

    stream_t0 = time.perf_counter()
    for chunk_idx, (chunk_frames, valid_count) in enumerate(chunks_in):
        c_t0 = time.perf_counter()

        # 1. Causal overlapping VAE encode of source chunk (joyomni_streaming.py:1641-1691)
        t0 = time.perf_counter()
        if chunk_idx == 0:
            src_win = frames_to_vae_tensor(chunk_frames[:1], device, torch.bfloat16)
        else:
            new_t = frames_to_vae_tensor(chunk_frames, device, torch.bfloat16)
            assert prev_source_frame is not None
            src_win = torch.cat([prev_source_frame, new_t], dim=2).to(memory_format=torch.channels_last_3d)
        prev_source_frame = src_win[:, :, -1:].detach().clone()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_chunk_lat = vae.encode(src_win, normalize=True, deterministic=False)[:, :, -1:].to(torch.bfloat16)
        torch.cuda.synchronize()
        vae_enc_s += time.perf_counter() - t0

        # 2. 2-step Causal DiT denoise with Global Sink + Local Window 3 + Optional Ref KV
        t1 = time.perf_counter()
        selected_ids = get_chunk_window(chunk_idx, local_window_size=3, global_sink=True)
        history_ids = selected_ids[:-1]
        active_id = selected_ids[-1]
        win_t_ids = gather_temporal_ids(selected_ids, max_temporal_ids=8)
        cur_t_ids = win_t_ids[-1:].unsqueeze(0)
        cached_t_ids = win_t_ids[:-1].unsqueeze(0) if len(history_ids) > 0 else None

        cache_read_ids = list(history_ids)
        if ref_image_kv_prefilled:
            cache_read_ids.append(-1)

        latents = torch.randn((1, latent_c, 1, latent_h, latent_w), generator=generator, device=device, dtype=torch.float32)
        scheduler.set_timesteps(args.steps, device=device)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for ts in scheduler.timesteps:
                noise_pred = dit(
                    hidden_states=latents.to(torch.bfloat16),
                    timestep=ts.view(1),
                    encoder_hidden_states=prompt_embeds,
                    ref_video_latent=ref_chunk_lat,
                    current_temporal_ids=cur_t_ids,
                    cached_temporal_ids=cached_t_ids,
                    kv_cache_mode="reuse",
                    kv_cache_chunk_id=active_id,
                    kv_cache_selected_chunk_ids=cache_read_ids,
                    kv_cache_pre_rope=True,
                    skip_text_stream=False,
                )
                latents = scheduler.step(noise_pred, latents)
        latents = latents.to(torch.bfloat16)
        torch.cuda.synchronize()
        dit_denoise_s += time.perf_counter() - t1

        # 3. Clean KV cache store (skip_text_stream=True, store_self_only=True)
        t2 = time.perf_counter()
        keep_ids = set(history_ids)
        if ref_image_kv_prefilled:
            keep_ids.add(-1)
        dit.evict_kv_cache(keep_ids)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            dit(
                hidden_states=latents.to(torch.bfloat16),
                timestep=torch.zeros((1,), device=device, dtype=torch.bfloat16),
                encoder_hidden_states=prompt_embeds,
                current_temporal_ids=cur_t_ids,
                cached_temporal_ids=None,
                kv_cache_mode="store",
                kv_cache_chunk_id=active_id,
                kv_cache_selected_chunk_ids=[],
                kv_cache_pre_rope=True,
                skip_text_stream=True,
            )
        # Evict anything not needed for chunk_idx + 1
        next_keep = set(get_chunk_window(chunk_idx + 1, local_window_size=3, global_sink=True))
        if ref_image_kv_prefilled:
            next_keep.add(-1)
        dit.evict_kv_cache(next_keep)
        torch.cuda.synchronize()
        kv_store_s += time.perf_counter() - t2

        # 4. Seamless overlapping VAE decode (pseudo-latent + current latent)
        t3 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            denorm_lat = vae.denormalize(latents)
            if chunk_idx > 0:
                assert pseudo_latent is not None
                dec_in = torch.cat([pseudo_latent, denorm_lat], dim=2).to(memory_format=torch.channels_last_3d)
            else:
                dec_in = denorm_lat.to(memory_format=torch.channels_last_3d)
            decoded = vae.decode(dec_in, denormalize=False)
            if chunk_idx > 0:
                decoded = decoded[:, :, -ffactor_t:]
        torch.cuda.synchronize()
        vae_dec_s += time.perf_counter() - t3

        if chunk_idx == 0:
            ttff_s = time.perf_counter() - stream_t0

        # 5. Encode last decoded pixel frame into unnormalized pseudo-latent for next chunk's decode seam
        if chunk_idx + 1 < len(chunks_in):
            t4 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                last_px = decoded[:, :, -1:].detach().to(memory_format=torch.channels_last_3d)
                pseudo_latent = vae.encode(last_px, normalize=False, deterministic=False)
            torch.cuda.synchronize()
            pseudo_enc_s += time.perf_counter() - t4

        rgb_list = vae_tensor_to_rgb_list(decoded)
        out_rgb_frames.extend(rgb_list[:valid_count])

        c_dt = time.perf_counter() - c_t0
        if chunk_idx > 0 and valid_count == ffactor_t:
            steady_s += c_dt
            steady_frames += valid_count
        peak_vram = max(peak_vram, current_vram_gib())

    out_rgb_frames = out_rgb_frames[:expected_frames]
    write_mp4_from_rgb(out_rgb_frames, args.output, fps=24)

    infer_total_s = ref_prefill_s + vae_enc_s + dit_denoise_s + kv_store_s + vae_dec_s + pseudo_enc_s
    wall_total_s = time.perf_counter() - wall_t0
    e2e_fps = expected_frames / max(1e-6, infer_total_s)
    steady_fps = (steady_frames / max(1e-6, steady_s)) if steady_frames > 0 else e2e_fps

    report: dict[str, Any] = {
        "engine": "joyai-video-edit-1.1-4090",
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "dit_img=FP8_E4M3(_scaled_mm), dit_txt=INT4_g128(triton), vae=BF16, mimo_vl=BF16(unloaded)",
        "output_size": [width, height],
        "latent_size": [latent_w, latent_h],
        "frames": expected_frames,
        "chunks": len(chunks_in),
        "steps": args.steps,
        "fps": 24,
        "has_ref_image": ref_image_kv_prefilled,
        "enhanced_prompt": effective_prompt,
        "steady_fps": steady_fps,
        "e2e_infer_fps": e2e_fps,
        "ttff_s": ttff_s,
        "infer_total_s": infer_total_s,
        "wall_total_s": wall_total_s,
        "peak_vram_gib": peak_vram,
        "timings": {
            "mimo_load_s": mimo_load_s,
            "mimo_encode_s": mimo_enc_s,
            "vae_load_s": vae_load_s,
            "dit_load_s": dit_load_s,
            "warmup_s": warmup_s,
            "ref_prefill_s": ref_prefill_s,
            "vae_encode_s": vae_enc_s,
            "dit_denoise_s": dit_denoise_s,
            "kv_store_s": kv_store_s,
            "vae_decode_s": vae_dec_s,
            "pseudo_encode_s": pseudo_enc_s,
        },
        "output": str(args.output),
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
