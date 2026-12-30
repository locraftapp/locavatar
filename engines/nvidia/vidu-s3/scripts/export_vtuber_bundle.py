#!/usr/bin/env python3
"""Export DiffSynth-Studio/Vidu-S3-VTuber into a LocAvatar native INT4 bundle (CPU-only, zero GPU needed).

Unpacks the official merged INT8+ConvRot checkpoint (`dit_int8.safetensors`, EntroPack RawConfig)
directly to FP32 on CPU, preserves unmodified timestep/AdaLN modulation weights from
`vidu_s3_avatar_mini_backbone_int4.safetensors` (with numerical verification against
`dit_int8.safetensors`'s precomputed modulation tables), and packs all 24-layer linear weights
into LocAvatar's native grouped signed INT4 (`g128`) format.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZE = 128
CONVROT_GROUP_REQ = 256
_ALIGN = 16
_LENGTH_PREFIX_BYTES = 8
_SEED = (
    (1.0, 1.0, 1.0, -1.0),
    (1.0, 1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0, 1.0),
)
_CONVROT_CACHE: dict[int, torch.Tensor] = {}


def _aligned(size: int) -> int:
    return -(-size // _ALIGN) * _ALIGN


def _choose_convrot_group(in_features: int, requested: int = CONVROT_GROUP_REQ) -> int:
    group = requested
    while group >= 4 and in_features % group:
        group //= 4
    if group < 4:
        raise ValueError(f"in_features={in_features} has no power-of-four factor >= 4")
    return group


def _build_convrot_matrix(order: int) -> torch.Tensor:
    mat = _CONVROT_CACHE.get(order)
    if mat is None:
        seed = torch.tensor(_SEED, dtype=torch.float32)
        mat = seed
        for _ in range(int(round(math.log(order, 4))) - 1):
            mat = torch.kron(mat, seed)
        mat = (mat / math.sqrt(order)).contiguous()
        _CONVROT_CACHE[order] = mat
    return mat


def unpack_entropack_int8_raw(quant_state: torch.Tensor, weight_scale: torch.Tensor, use_convrot: bool = True) -> torch.Tensor:
    """Decode EntroPack RawConfig INT8 + ConvRot weight directly into FP32 [out_features, in_features]."""
    assert quant_state.dtype == torch.uint8 and quant_state.ndim == 1
    header_len = int(quant_state[:_LENGTH_PREFIX_BYTES].view(torch.uint64).item())
    end = _LENGTH_PREFIX_BYTES + header_len
    meta = json.loads(bytes(quant_state[_LENGTH_PREFIX_BYTES:end].tolist()).decode("utf-8"))
    offset = _aligned(end)

    buffers: dict[str, torch.Tensor] = {}
    for name, dtype_name, shape in zip(meta["buffer_names"], meta["buffer_dtypes"], meta["buffer_shapes"]):
        dt = getattr(torch, dtype_name)
        nbytes = math.prod(shape) * dt.itemsize
        buffers[name] = quant_state[offset : offset + nbytes].view(dt).view(shape)
        offset = _aligned(offset + nbytes)

    if meta["compress_method"] != "raw":
        raise RuntimeError(f"Expected compress_method='raw', got {meta['compress_method']!r}")
    codes = next(iter(buffers.values()))
    out_dim, in_dim = codes.shape
    w = codes.to(torch.float32) * weight_scale.to(torch.float32).reshape(out_dim, 1)
    if use_convrot:
        group = _choose_convrot_group(in_dim, CONVROT_GROUP_REQ)
        mat = _build_convrot_matrix(group)
        # Inverse ConvRot: matmul(grouped, mat) (matches entropack/linear/convrot.py:rotate_weight(inverse=True))
        w = torch.matmul(w.reshape(out_dim, in_dim // group, group), mat).reshape(out_dim, in_dim)
    return w


def quantize_fp32_to_int4_g128(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group-128 signed 4-bit packing matching vidu_avatar.cu unpack()."""
    out_dim, in_dim = w_fp32.shape
    assert in_dim % GROUP_SIZE == 0, f"in_dim={in_dim} not divisible by {GROUP_SIZE}"
    g = w_fp32.view(out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp_min(1e-8)
    q = torch.round(g / scale_f32).clamp(-8, 7).to(torch.int8)
    q_u8 = (q & 0x0F).to(torch.uint8).view(out_dim, in_dim // 2, 2)
    packed = (q_u8[..., 0] | (q_u8[..., 1] << 4)).contiguous()
    return packed, scale.squeeze(-1).contiguous()


def verify_modulation_parity(dit_sf, base_sf) -> None:
    """Sanity-check that timestep_embed + adamod from base avatar-mini match dit_int8's modulation tables."""
    schedule = [0.0, 0.75, 0.953125, 1.0]
    feats = torch.zeros(4, 256, dtype=torch.bfloat16)
    idx = torch.arange(128, dtype=torch.float32)
    freq = torch.exp((-math.log(10000.0) * idx) / 128.0)
    for s, val in enumerate(schedule):
        t = torch.tensor(val * 1000.0, dtype=torch.bfloat16).float()
        ang = t * freq
        feats[s, :128] = torch.cos(ang).to(torch.bfloat16)
        feats[s, 128:] = torch.sin(ang).to(torch.bfloat16)
    h = torch.nn.functional.linear(
        feats.float(),
        base_sf.get_tensor("timestep_embed.linear1.weight").float(),
        base_sf.get_tensor("timestep_embed.linear1.bias").float(),
    )
    h = torch.nn.functional.silu(h)
    h = torch.nn.functional.linear(
        h,
        base_sf.get_tensor("timestep_embed.linear2.weight").float(),
        base_sf.get_tensor("timestep_embed.linear2.bias").float(),
    )
    h = torch.nn.functional.silu(h)
    final_mod = torch.nn.functional.linear(
        h,
        base_sf.get_tensor("final_layer.adaln_modulation.1.weight").float(),
        base_sf.get_tensor("final_layer.adaln_modulation.1.bias").float(),
    )
    final_scale = (1.0 + final_mod).to(torch.bfloat16).float()
    ref_scale = dit_sf.get_tensor("final_scale_table").float()
    diff = (final_scale - ref_scale).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    cos = torch.nn.functional.cosine_similarity(final_scale.flatten(), ref_scale.flatten(), dim=0).item()
    print(f"[verify] final_scale_table vs base adamod: cos={cos:.6f}, mean_abs={mean_diff:.6f}, max_abs={max_diff:.6f}", flush=True)
    if cos < 0.9999 or mean_diff > 0.01:
        raise RuntimeError(f"Modulation table mismatch (cos={cos}, mean={mean_diff})! Base adamod does not match dit_int8!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Vidu-S3-VTuber to LocAvatar native INT4 bundle (CPU-only)")
    ap.add_argument("--vtuber-dir", type=Path, required=True, help="Downloaded DiffSynth-Studio/Vidu-S3-VTuber dir")
    ap.add_argument("--avatar-bundle", type=Path, required=True, help="Existing LocAvatar avatar-mini-int4 dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output vtuber-int4 bundle directory")
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()

    dit_int8_path = args.vtuber_dir / "dit_int8.safetensors"
    base_bb_path = args.avatar_bundle / "diffusion_models" / "vidu_s3_avatar_mini_backbone_int4.safetensors"
    base_bb_cfg = args.avatar_bundle / "diffusion_models" / "vidu_s3_avatar_mini_backbone_int4.json"

    out_dir = args.out_dir
    (out_dir / "diffusion_models").mkdir(parents=True, exist_ok=True)
    (out_dir / "vae").mkdir(parents=True, exist_ok=True)

    dst_bb = out_dir / "diffusion_models" / "vidu_s3_vtuber_backbone_int4.safetensors"
    dst_cfg = out_dir / "diffusion_models" / "vidu_s3_vtuber_backbone_int4.json"

    out_tensors: dict[str, torch.Tensor] = {}

    with safe_open(dit_int8_path, framework="pt", device="cpu") as dit_sf, \
         safe_open(base_bb_path, framework="pt", device="cpu") as base_sf:

        verify_modulation_parity(dit_sf, base_sf)

        dit_keys = set(dit_sf.keys())
        base_keys = sorted(base_sf.keys())

        q_count = 0
        bf16_unpacked = 0
        copied_base = 0

        for k in base_keys:
            if k.endswith(".weight_scale"):
                continue

            # 1. Quantized linear weights in vidu_blocks.* (INT4 g128 in LocAvatar)
            if k.endswith(".weight") and (k[:-7] + ".weight_scale") in base_keys:
                prefix = k[:-7]
                qs_key = k + ".entropack_quant_state"
                sc_key = prefix + ".weight_quant_scale"
                if qs_key in dit_keys and sc_key in dit_keys:
                    w_fp32 = unpack_entropack_int8_raw(
                        dit_sf.get_tensor(qs_key),
                        dit_sf.get_tensor(sc_key),
                        use_convrot=True,
                    )
                    packed, scale = quantize_fp32_to_int4_g128(w_fp32)
                    out_tensors[k] = packed
                    out_tensors[prefix + ".weight_scale"] = scale
                    q_count += 1
                    if q_count % 40 == 0:
                        print(f"  [quant] {q_count} layers packed ({time.time()-t0:.1f}s)", flush=True)
                else:
                    raise KeyError(f"Expected {qs_key} in dit_int8.safetensors for {k}")
                continue

            # 2. BF16 non-block weights that were entropack-quantized in dit_int8 (patch_embed.0, a_embed.0, c_embed.y_proj, final_layer.linear)
            qs_key = k + ".entropack_quant_state"
            if k.endswith(".weight") and qs_key in dit_keys:
                sc_key = k[:-7] + ".weight_quant_scale"
                w_fp32 = unpack_entropack_int8_raw(
                    dit_sf.get_tensor(qs_key),
                    dit_sf.get_tensor(sc_key),
                    use_convrot=True,
                )
                out_tensors[k] = w_fp32.to(torch.bfloat16).contiguous()
                bf16_unpacked += 1
                continue

            # 3. Direct BF16 tensors present in dit_int8 (biases, layernorms, r_embed, y_embedding)
            if k in dit_keys:
                out_tensors[k] = dit_sf.get_tensor(k).to(torch.bfloat16).contiguous()
                continue

            # 4. Unmodified timestep_embed & *_adamod tensors (pruned in dit_int8, verified identical to modulation tables)
            out_tensors[k] = base_sf.get_tensor(k).contiguous()
            copied_base += 1

    print(
        f"[export] Done unpacking in {time.time()-t0:.1f}s: "
        f"{q_count} INT4 layers, {bf16_unpacked} BF16 unpacked linears, {copied_base} base adamod/timestep tensors. "
        f"Saving {dst_bb}...",
        flush=True,
    )
    save_file(out_tensors, str(dst_bb))

    # Write backbone json config (identical schema to Avatar Mini)
    cfg = json.loads(base_bb_cfg.read_text(encoding="utf-8"))
    dst_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Copy tiny static audio_embedding.safetensors (58 KB) and reference shared components via shared_root
    # (works on network/FUSE filesystems without symlinks and avoids duplicating ~25 GiB of shared weights).
    shutil.copy2(args.vtuber_dir / "audio_embedding.safetensors", out_dir / "audio_embedding.safetensors")

    manifest = {
        "format": "vidu-s3-avatar-mini-int4-v1",
        "variant": "vtuber",
        "source": "DiffSynth-Studio/Vidu-S3-VTuber",
        "shared_root": str(args.avatar_bundle.resolve()),
        "components": {
            "backbone": "diffusion_models/vidu_s3_vtuber_backbone_int4.safetensors",
            "refiner": "diffusion_models/vidu_s3_avatar_refiner_int8.safetensors",
            "video_vae": "vae/vidu_s3_wan22_encoder_bf16.safetensors",
            "lightvae": "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
            "text_encoder": "text_encoders/vidu_s3_t5gemma_9b_int4",
            "audio_vae": "audio_encoders/vidu_s3_dac_fp32.safetensors",
            "wav2vec": "audio_encoders/vidu_s3_wav2vec2_bf16.safetensors",
        },
    }
    (out_dir / "avatar-mini-int4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Bundle ready at {out_dir} ({dst_bb.stat().st_size / (1024**3):.2f} GiB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
