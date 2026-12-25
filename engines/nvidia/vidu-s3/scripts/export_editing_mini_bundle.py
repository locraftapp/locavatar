#!/usr/bin/env python3
"""Pack and quantize Vidu-S3 Editing-Mini (INT8 -> INT4 backbone + INT8 refiner) into a LocAvatar bundle."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

COMPONENTS = {
    "backbone": "diffusion_models/vidu_s3_editing_mini_backbone_int4.safetensors",
    "refiner": "diffusion_models/vidu_s3_editing_refiner_int8.safetensors",
    "video_vae": "vae/vidu_s3_wan22_encoder_bf16.safetensors",
    "lightvae": "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
    "text_encoder": "text_encoders/vidu_s3_t5gemma_9b_int4",
}
BUNDLE_NAME = "editing-mini-int4.json"
BUNDLE_FORMAT = "vidu-s3-editing-mini-int4-v1"
GROUP_SIZE = 128


def load_sharded_safetensors(src_dir: Path) -> dict[str, torch.Tensor]:
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shards: dict[str, list[str]] = {}
        for k, fn in weight_map.items():
            shards.setdefault(fn, []).append(k)
    else:
        sf_files = sorted(src_dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No safetensors found in {src_dir}")
        shards = {f.name: [] for f in sf_files}

    tensors: dict[str, torch.Tensor] = {}
    for fn, keys in sorted(shards.items()):
        with safe_open(src_dir / fn, framework="pt", device="cpu") as f:
            use_keys = keys if keys else list(f.keys())
            for k in use_keys:
                tensors[k] = f.get_tensor(k)
    return tensors


def quantize_int8_linear_to_int4(w_i8: torch.Tensor, s_f32: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize grouped INT8 weight (group 64 or 128) and re-quantize to packed signed INT4 (group 128).

    Matches vidu_avatar.cu unpack():
      weight[2*i]   = (((pair & 15) ^ 8) - 8) * scale[i // 64]
      weight[2*i+1] = (((pair >> 4) ^ 8) - 8) * scale[i // 64]
    """
    out_dim, in_dim = w_i8.shape
    src_groups = s_f32.shape[1]
    src_group = in_dim // src_groups
    assert in_dim % GROUP_SIZE == 0, f"in_dim {in_dim} not divisible by {GROUP_SIZE}"

    # Dequantize to FP32 on GPU (fast!)
    w = w_i8.to(device=device, dtype=torch.float32).view(out_dim, src_groups, src_group)
    s = s_f32.to(device=device, dtype=torch.float32).unsqueeze(-1)
    w_fp32 = (w * s).view(out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)

    # Symmetric per-group-128 signed 4-bit quantization in [-7, 7] (avoids -8 asymmetry drift)
    amax = w_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp_min(1e-8)
    q = torch.round(w_fp32 / scale_f32).clamp(-8, 7).to(torch.int8)
    q_u8 = (q & 0x0F).to(torch.uint8).view(out_dim, in_dim // 2, 2)
    packed = (q_u8[..., 0] | (q_u8[..., 1] << 4)).contiguous()
    return packed.cpu(), scale.squeeze(-1).contiguous().cpu()


def quantize_bf16_to_int4(w_bf16: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    out_dim, in_dim = w_bf16.shape
    assert in_dim % GROUP_SIZE == 0, f"in_dim {in_dim} not divisible by {GROUP_SIZE}"
    w_fp32 = w_bf16.to(device=device, dtype=torch.float32).view(out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)
    amax = w_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp_min(1e-8)
    q = torch.round(w_fp32 / scale_f32).clamp(-8, 7).to(torch.int8)
    q_u8 = (q & 0x0F).to(torch.uint8).view(out_dim, in_dim // 2, 2)
    packed = (q_u8[..., 0] | (q_u8[..., 1] << 4)).contiguous()
    return packed.cpu(), scale.squeeze(-1).contiguous().cpu()


def pack_backbone_int4(src_dir: Path, dst_file: Path, device: torch.device) -> None:
    t0 = time.time()
    print(f"[backbone] Loading shards from {src_dir}...", flush=True)
    raw = load_sharded_safetensors(src_dir)
    print(f"[backbone] Loaded {len(raw)} tensors in {time.time()-t0:.1f}s; quantizing to INT4...", flush=True)
    out: dict[str, torch.Tensor] = {}
    q_count = 0
    bf16_proj_suffixes = (".self_attention.c_qkv.weight", ".self_attention.c_proj.weight",
                          ".self_attention.x_qkv.weight", ".self_attention.x_proj.weight")
    for k in sorted(raw.keys()):
        if k.endswith(".weight_scale"):
            continue
        if k.endswith(".weight") and (k[:-7] + ".weight_scale") in raw and raw[k].dtype == torch.int8:
            prefix = k[:-7]
            packed, scale = quantize_int8_linear_to_int4(raw[k], raw[prefix + ".weight_scale"], device)
            out[k] = packed
            out[prefix + ".weight_scale"] = scale
            q_count += 1
        elif k.startswith("vidu_blocks.") and any(k.endswith(s) for s in bf16_proj_suffixes) and raw[k].dtype == torch.bfloat16:
            prefix = k[:-7]
            packed, scale = quantize_bf16_to_int4(raw[k], device)
            out[k] = packed
            out[prefix + ".weight_scale"] = scale
            q_count += 1
        else:
            out[k] = raw[k].contiguous()
        raw[k] = torch.empty(0)

    print(f"[backbone] Quantized {q_count} layers in {time.time()-t0:.1f}s; writing {dst_file}...", flush=True)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_file), metadata={"format": "pt"})
    cfg = json.loads((src_dir / "config.json").read_text())
    cfg["gemm_backend"] = "int4"
    cfg["task"] = "editing"
    dst_file.with_suffix(".json").write_text(json.dumps(cfg, indent=2) + "\n")
    gb = dst_file.stat().st_size / (1024**3)
    print(f"[backbone] Saved {dst_file.name} ({gb:.2f} GiB, {q_count} INT4 layers) in {time.time()-t0:.1f}s", flush=True)


def pack_refiner_int8(src_dir: Path, dst_file: Path) -> None:
    t0 = time.time()
    print(f"[refiner] Merging INT8 shards from {src_dir}...", flush=True)
    raw = load_sharded_safetensors(src_dir)
    out = {k: v.contiguous() for k, v in raw.items()}
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_file), metadata={"format": "pt"})
    cfg = json.loads((src_dir / "config.json").read_text())
    cfg["gemm_backend"] = "int8"
    cfg["task"] = "editing"
    dst_file.with_suffix(".json").write_text(json.dumps(cfg, indent=2) + "\n")
    gb = dst_file.stat().st_size / (1024**3)
    print(f"[refiner] Saved {dst_file.name} ({gb:.2f} GiB, {len(out)} tensors) in {time.time()-t0:.1f}s", flush=True)


def symlink_shared(shared_root: Path, out_root: Path) -> None:
    links = [
        ("vae/vidu_s3_wan22_encoder_bf16.safetensors", "vae/vidu_s3_wan22_encoder_bf16.safetensors"),
        ("vae/vidu_s3_lightvae_decoder_pruned.safetensors", "vae/vidu_s3_lightvae_decoder_pruned.safetensors"),
        ("vae/vidu_s3_lightvae_decoder_pruned.json", "vae/vidu_s3_lightvae_decoder_pruned.json"),
        ("text_encoders/vidu_s3_t5gemma_9b_int4", "text_encoders/vidu_s3_t5gemma_9b_int4"),
        ("upscale_models/nanovsr_644k_x4.safetensors", "upscale_models/nanovsr_644k_x4.safetensors"),
    ]
    for src_rel, dst_rel in links:
        src = (shared_root / src_rel).resolve()
        dst = out_root / dst_rel
        if not src.exists():
            if "nanovsr" in src_rel:
                continue
            raise FileNotFoundError(f"Missing shared component: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        try:
            os.symlink(src, dst)
            print(f"[shared] Linked {dst_rel} -> {src}", flush=True)
        except OSError:
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            print(f"[shared] Copied {dst_rel} <- {src}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True, help="Downloaded GensPI/Vidu-S3 directory")
    p.add_argument("--shared-avatar-dir", type=Path, required=True, help="Existing avatar-mini-int4 bundle for shared VAE/T5Gemma/NanoVSR")
    p.add_argument("--output-dir", type=Path, required=True, help="Output editing-mini-int4 bundle directory")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bb_dst = args.output_dir / COMPONENTS["backbone"]
    if not (args.skip_existing and bb_dst.is_file() and bb_dst.with_suffix(".json").is_file()):
        pack_backbone_int4(args.raw_dir / "editing-mini/backbone/quantized", bb_dst, device)
    else:
        print(f"[backbone] Skipping existing {bb_dst}", flush=True)

    ref_dst = args.output_dir / COMPONENTS["refiner"]
    if not (args.skip_existing and ref_dst.is_file() and ref_dst.with_suffix(".json").is_file()):
        pack_refiner_int8(args.raw_dir / "refiner/editing/quantized", ref_dst)
    else:
        print(f"[refiner] Skipping existing {ref_dst}", flush=True)

    symlink_shared(args.shared_avatar_dir, args.output_dir)

    manifest = {"format": BUNDLE_FORMAT, "components": COMPONENTS}
    (args.output_dir / BUNDLE_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] Exported Vidu-S3 Editing-Mini INT4 bundle to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
