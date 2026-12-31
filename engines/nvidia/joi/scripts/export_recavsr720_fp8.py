#!/usr/bin/env python3
"""Export ReCaVSR-5B EMA-150 (weights/recavsr_720p/) into a compact, single-file FP8 E4M3 safetensors
bundle for LocAvatar's pure C++20/CUDA engine (`recavsr720_native`).

Precomputes the fixed timestep (1000.0) modulation tables and fixed prompt cross-attention K/V once,
eliminating condition_embedder and attn2 K/V weights at runtime (~5.3 GiB total vs 10.6 GiB BF16).
Runs 100% on CPU (zero GPU required).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def quantize_fp8_per_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3 quantization matching wearact/native cuBLASLt convention."""
    wf = w.float()
    amax = wf.abs().amax().clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)  # scalar FP32
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.reshape(1).contiguous()


@torch.no_grad()
def main() -> int:
    storage = Path(os.environ.get("LOCAVATAR_STORAGE_ROOT", "/mnt/WujieAITeam/private/zgp/locraft/locavatar"))
    joi_base = storage / "Joi-C1-Avatar"

    parser = argparse.ArgumentParser(description="Export ReCaVSR-5B EMA-150 to FP8 E4M3 for C++/CUDA native engine")
    parser.add_argument("--repo-dir", type=Path, default=joi_base / "repo")
    parser.add_argument("--src-dir", type=Path, default=joi_base / "models" / "weights" / "recavsr_720p")
    parser.add_argument("--out", type=Path, default=joi_base / "models" / "weights" / "recavsr_720p" / "recavsr720_fp8.safetensors")
    args = parser.parse_args()

    t0 = time.perf_counter()
    sys.path.insert(0, str(args.repo_dir.resolve()))
    from avatar.h3.recavsr.runtime.constants import INFERENCE_TIMESTEP
    from avatar.h3.recavsr.weights import load_model

    print(f"[export] Loading ReCaVSR-5B EMA-150 on CPU from {args.src_dir} ...", flush=True)
    model = load_model(args.src_dir, device="cpu")
    prompt = load_file(args.src_dir / "prompt.safetensors")["positive"].to(dtype=model.patch_embedding.weight.dtype)

    # Precompute fixed conditioning (timestep=1000.0 + fixed positive prompt)
    cond = model._cache_streaming_conditioning(torch.tensor([INFERENCE_TIMESTEP]), prompt)

    out: dict[str, torch.Tensor] = {}

    # 1. Patch embedding & sr_proj (patch_embedding is Conv3d(48, 3072, (1,2,2)) -> reshape [3072, 192])
    pe_w = model.patch_embedding.weight.detach().to(torch.bfloat16)  # [3072, 48, 1, 2, 2]
    out["patch_embedding.weight"] = pe_w.reshape(3072, -1).contiguous()
    if model.patch_embedding.bias is not None:
        out["patch_embedding.bias"] = model.patch_embedding.bias.detach().to(torch.bfloat16).contiguous()

    out["sr_proj.weight"] = model.sr_proj.weight.detach().to(torch.bfloat16).contiguous()
    if model.sr_proj.bias is not None:
        out["sr_proj.bias"] = model.sr_proj.bias.detach().to(torch.bfloat16).contiguous()

    # 2. LQ4xProj (2 CausalConv3d + 2 ChannelRMSNorm3d + out_proj)
    lp = model.lq_proj
    # Conv3d weight [C_out, C_in, kt=4, kh=3, kw=3] stored in BF16 reshaped [C_out, C_in * 36]
    # Also store in [C_out, kt, kh, kw, C_in] or exact PyTorch [C_out, C_in, kt, kh, kw] layout!
    out["lq_proj.conv1.weight"] = lp.conv1.weight.detach().to(torch.bfloat16).contiguous()
    out["lq_proj.conv1.bias"] = lp.conv1.bias.detach().to(torch.bfloat16).contiguous()
    out["lq_proj.norm1.weight"] = lp.norm1.weight.detach().float().reshape(-1).contiguous()
    out["lq_proj.conv2.weight"] = lp.conv2.weight.detach().to(torch.bfloat16).contiguous()
    out["lq_proj.conv2.bias"] = lp.conv2.bias.detach().to(torch.bfloat16).contiguous()
    out["lq_proj.norm2.weight"] = lp.norm2.weight.detach().float().reshape(-1).contiguous()
    out["lq_proj.out_proj.weight"] = lp.out_proj.weight.detach().to(torch.bfloat16).contiguous()
    out["lq_proj.out_proj.bias"] = lp.out_proj.bias.detach().to(torch.bfloat16).contiguous()

    # 3. 30 Transformer blocks (FP8 E4M3 weights + precomputed modulation & cross K/V!)
    for i, blk in enumerate(model.blocks):
        pfx = f"blocks.{i}"
        # Precomputed modulation [6, 3072] FP32
        mod = (blk.scale_shift_table.unsqueeze(0) + cond.timestep_proj.float()).squeeze(0).squeeze(0)  # [6, 3072]
        assert mod.shape == (6, 3072), f"Unexpected modulation shape: {mod.shape}"
        out[f"{pfx}.modulation"] = mod.float().contiguous()

        # Precomputed cross-attention K/V [512, 24, 128] BF16
        ck, cv = blk.attn2.precompute_cross_attention_kv(cond.encoder_hidden_states)
        out[f"{pfx}.cross_k"] = ck.squeeze(0).to(torch.bfloat16).contiguous()
        out[f"{pfx}.cross_v"] = cv.squeeze(0).to(torch.bfloat16).contiguous()

        # Fused self-attention QKV (3*3072 = 9216, 3072) -> FP8 E4M3
        qkv_w = torch.cat([blk.attn1.to_q.weight, blk.attn1.to_k.weight, blk.attn1.to_v.weight], dim=0)
        qkv_b = torch.cat([blk.attn1.to_q.bias, blk.attn1.to_k.bias, blk.attn1.to_v.bias], dim=0)
        w_q, w_s = quantize_fp8_per_tensor(qkv_w)
        out[f"{pfx}.attn1.qkv.weight"] = w_q
        out[f"{pfx}.attn1.qkv.weight_scale"] = w_s
        out[f"{pfx}.attn1.qkv.bias"] = qkv_b.detach().to(torch.bfloat16).contiguous()

        # QK RMSNorm weights [3072] BF16
        out[f"{pfx}.attn1.norm_q.weight"] = blk.attn1.norm_q.weight.detach().to(torch.bfloat16).contiguous()
        out[f"{pfx}.attn1.norm_k.weight"] = blk.attn1.norm_k.weight.detach().to(torch.bfloat16).contiguous()

        # attn1.to_out.0 -> FP8 E4M3
        w_q, w_s = quantize_fp8_per_tensor(blk.attn1.to_out[0].weight)
        out[f"{pfx}.attn1.out.weight"] = w_q
        out[f"{pfx}.attn1.out.weight_scale"] = w_s
        out[f"{pfx}.attn1.out.bias"] = blk.attn1.to_out[0].bias.detach().to(torch.bfloat16).contiguous()

        # norm2 (affine LayerNorm on hidden before cross-attn)
        out[f"{pfx}.norm2.weight"] = blk.norm2.weight.detach().to(torch.bfloat16).contiguous()
        out[f"{pfx}.norm2.bias"] = blk.norm2.bias.detach().to(torch.bfloat16).contiguous()

        # attn2.to_q + norm_q + attn2.to_out.0 -> FP8 E4M3
        w_q, w_s = quantize_fp8_per_tensor(blk.attn2.to_q.weight)
        out[f"{pfx}.attn2.q.weight"] = w_q
        out[f"{pfx}.attn2.q.weight_scale"] = w_s
        out[f"{pfx}.attn2.q.bias"] = blk.attn2.to_q.bias.detach().to(torch.bfloat16).contiguous()
        out[f"{pfx}.attn2.norm_q.weight"] = blk.attn2.norm_q.weight.detach().to(torch.bfloat16).contiguous()

        w_q, w_s = quantize_fp8_per_tensor(blk.attn2.to_out[0].weight)
        out[f"{pfx}.attn2.out.weight"] = w_q
        out[f"{pfx}.attn2.out.weight_scale"] = w_s
        out[f"{pfx}.attn2.out.bias"] = blk.attn2.to_out[0].bias.detach().to(torch.bfloat16).contiguous()

        # FFN: net.0.proj (3072 -> 14336) + net.2 (14336 -> 3072) -> FP8 E4M3
        w_q, w_s = quantize_fp8_per_tensor(blk.ffn.net[0].proj.weight)
        out[f"{pfx}.ffn.up.weight"] = w_q
        out[f"{pfx}.ffn.up.weight_scale"] = w_s
        out[f"{pfx}.ffn.up.bias"] = blk.ffn.net[0].proj.bias.detach().to(torch.bfloat16).contiguous()

        w_q, w_s = quantize_fp8_per_tensor(blk.ffn.net[2].weight)
        out[f"{pfx}.ffn.down.weight"] = w_q
        out[f"{pfx}.ffn.down.weight_scale"] = w_s
        out[f"{pfx}.ffn.down.bias"] = blk.ffn.net[2].bias.detach().to(torch.bfloat16).contiguous()

    # 4. Final output head (precomputed final_shift/final_scale + proj_out)
    final_mod = (model.scale_shift_table.unsqueeze(0) + cond.temb.unsqueeze(2)).squeeze(0).squeeze(0)  # [2, 3072]
    out["final_shift"] = final_mod[0].float().contiguous()
    out["final_scale"] = final_mod[1].float().contiguous()
    out["proj_out.weight"] = model.proj_out.weight.detach().to(torch.bfloat16).contiguous()
    out["proj_out.bias"] = model.proj_out.bias.detach().to(torch.bfloat16).contiguous()

    # Save model metadata (router actions + vae latents_mean/std)
    model_cfg = json.loads((args.src_dir / "model_config.json").read_text())
    vae_cfg = json.loads((args.src_dir / "vae_config.json").read_text())
    out["vae.latents_mean"] = torch.tensor(vae_cfg["latents_mean"], dtype=torch.float32)
    out["vae.latents_std"] = torch.tensor(vae_cfg["latents_std"], dtype=torch.float32)

    meta = {
        "format": "locavatar_recavsr720_fp8_v1",
        "num_layers": str(len(model.blocks)),
        "layer_actions": json.dumps(model_cfg["static_kv_router"]["layer_actions"]),
        "anchor_capacity": str(model_cfg["static_kv_router"]["anchor"]["capacity_latents"]),
        "anchor_initial": str(model_cfg["static_kv_router"]["anchor"]["initial_index"]),
        "anchor_stride": str(model_cfg["static_kv_router"]["anchor"]["stride_latents"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial")
    save_file(out, tmp, metadata=meta)
    tmp.replace(args.out)
    gb = args.out.stat().st_size / (1024 ** 3)
    print(f"[export] Wrote {args.out} ({gb:.2f} GiB, {len(out)} tensors) in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
