#!/usr/bin/env python3
"""Export pre-quantized FP8 E4M3 Loxi-Edit DiT checkpoints (fused QKV + precomputed cross-attn K/V)
and pure BF16 safetensors Wan2.1 VAE / LightVAE checkpoints for the pure C++/CUDA loxi_native engine.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

FP8_MAX = 448.0


def quantize_fp8_e4m3(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w_f32 = w_bf16.float()
    amax = w_f32.abs().max().clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.float32)
    q = (w_f32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.reshape(1).contiguous()


def rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(torch.bfloat16) * weight.to(torch.bfloat16)


def export_dit_fp8(src_safetensors: Path, replace_npz: Path, dst_safetensors: Path) -> None:
    print(f"[EXPORT] Loading DiT: {src_safetensors}", flush=True)
    sd = load_file(str(src_safetensors), device="cpu")
    ctx_raw = torch.from_numpy(np.load(str(replace_npz))["context"]).float()  # [1, 28, 4096]
    ctx_pad = F.pad(ctx_raw, (0, 0, 0, 512 - ctx_raw.shape[1]))[0]  # [512, 4096]

    # Precompute text_embedding(ctx_pad) once so runtime needs zero text_embedding GEMMs!
    te0_w = sd["text_embedding.0.weight"].float()
    te0_b = sd["text_embedding.0.bias"].float()
    te2_w = sd["text_embedding.2.weight"].float()
    te2_b = sd["text_embedding.2.bias"].float()
    h_ctx = F.gelu(F.linear(ctx_pad, te0_w, te0_b), approximate="tanh")
    ctx_emb = F.linear(h_ctx, te2_w, te2_b).to(torch.bfloat16)  # [512, 1536]

    out: dict[str, torch.Tensor] = {}
    out["precomputed_ctx_emb"] = ctx_emb.contiguous()

    # Keep non-block weights in BF16 (patch_embedding reshaped to [C, 16*4], time_*, head.*)
    for k, v in sd.items():
        if k.startswith("blocks.") or k.startswith("text_embedding."):
            continue
        out[k] = v.to(torch.bfloat16).contiguous()

    num_layers = 30
    fp8_count = 0
    for i in range(num_layers):
        p = f"blocks.{i}."
        # Fuse self_attn.{q,k,v} -> self_attn.qkv
        qw, kw, vw = sd[f"{p}self_attn.q.weight"], sd[f"{p}self_attn.k.weight"], sd[f"{p}self_attn.v.weight"]
        qb, kb, vb = sd[f"{p}self_attn.q.bias"], sd[f"{p}self_attn.k.bias"], sd[f"{p}self_attn.v.bias"]
        qkv_w = torch.cat([qw, kw, vw], dim=0)
        qkv_b = torch.cat([qb, kb, vb], dim=0)

        q_w, q_s = quantize_fp8_e4m3(qkv_w)
        out[f"{p}self_attn.qkv.weight"] = q_w
        out[f"{p}self_attn.qkv.weight_scale"] = q_s
        out[f"{p}self_attn.qkv.bias"] = qkv_b.to(torch.bfloat16).contiguous()
        fp8_count += 1

        # Quantize hot Linears: self_attn.o, cross_attn.{q,o}, ffn.{0,2}
        for sub in ("self_attn.o", "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2"):
            w_q, w_s = quantize_fp8_e4m3(sd[f"{p}{sub}.weight"])
            out[f"{p}{sub}.weight"] = w_q
            out[f"{p}{sub}.weight_scale"] = w_s
            out[f"{p}{sub}.bias"] = sd[f"{p}{sub}.bias"].to(torch.bfloat16).contiguous()
            fp8_count += 1

        # Precompute fixed cross_attn K (RMSNorm'd) and V for all 512 context tokens!
        cak_w, cak_b = sd[f"{p}cross_attn.k.weight"].float(), sd[f"{p}cross_attn.k.bias"].float()
        cav_w, cav_b = sd[f"{p}cross_attn.v.weight"].float(), sd[f"{p}cross_attn.v.bias"].float()
        ca_k_raw = F.linear(ctx_emb.float(), cak_w, cak_b).to(torch.bfloat16)
        ca_k = rms_norm_f32(ca_k_raw, sd[f"{p}cross_attn.norm_k.weight"])
        ca_v = F.linear(ctx_emb.float(), cav_w, cav_b).to(torch.bfloat16)
        out[f"{p}cross_attn.k_cache"] = ca_k.contiguous()  # [512, 1536]
        out[f"{p}cross_attn.v_cache"] = ca_v.contiguous()  # [512, 1536]

        # Norms & modulation in BF16 (modulation kept FP32 for exact parity!)
        out[f"{p}self_attn.norm_q.weight"] = sd[f"{p}self_attn.norm_q.weight"].to(torch.bfloat16).contiguous()
        out[f"{p}self_attn.norm_k.weight"] = sd[f"{p}self_attn.norm_k.weight"].to(torch.bfloat16).contiguous()
        out[f"{p}cross_attn.norm_q.weight"] = sd[f"{p}cross_attn.norm_q.weight"].to(torch.bfloat16).contiguous()
        out[f"{p}norm3.weight"] = sd[f"{p}norm3.weight"].to(torch.bfloat16).contiguous()
        out[f"{p}norm3.bias"] = sd[f"{p}norm3.bias"].to(torch.bfloat16).contiguous()
        out[f"{p}modulation"] = sd[f"{p}modulation"].to(torch.bfloat16).contiguous()

    dst_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_safetensors))
    gb = dst_safetensors.stat().st_size / 1024**3
    print(f"[EXPORT] Wrote {dst_safetensors} ({gb:.2f} GiB, {fp8_count} FP8 Linears, 30 precomputed CA K/V)", flush=True)


def export_vae_bf16(src_path: Path, dst_path: Path) -> None:
    print(f"[EXPORT] Converting VAE -> BF16 safetensors: {src_path}", flush=True)
    if src_path.suffix == ".safetensors":
        sd = load_file(str(src_path), device="cpu")
    else:
        sd = torch.load(str(src_path), map_location="cpu", weights_only=True)
    out = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_path))
    mb = dst_path.stat().st_size / 1024**2
    print(f"[EXPORT] Wrote {dst_path} ({mb:.1f} MB, {len(out)} tensors)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Soul-AILab/Loxi-Edit checkpoint dir")
    ap.add_argument("--replace-npz", type=Path, required=True, help="Path to replace.npz")
    ap.add_argument("--lightvae", type=Path, default=None, help="Optional lightvaew2_1.safetensors")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output FP8 pack dir")
    args = ap.parse_args()

    export_dit_fp8(
        args.ckpt_dir / "high_noise_model" / "diffusion_pytorch_model.safetensors",
        args.replace_npz,
        args.out_dir / "loxi_high_fp8_e4m3.safetensors",
    )
    export_dit_fp8(
        args.ckpt_dir / "low_noise_model" / "diffusion_pytorch_model.safetensors",
        args.replace_npz,
        args.out_dir / "loxi_low_fp8_e4m3.safetensors",
    )
    export_vae_bf16(args.ckpt_dir / "Wan2.1_VAE.pth", args.out_dir / "wan21_vae_bf16.safetensors")
    if args.lightvae and args.lightvae.is_file():
        export_vae_bf16(args.lightvae, args.out_dir / "lightvaew2_1_bf16.safetensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
