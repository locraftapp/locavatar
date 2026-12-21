#!/usr/bin/env python3
"""Export official BF16 WearAct-480p checkpoint to pre-quantized FP8 E4M3 safetensors.

Fuses self_attn.{q,k,v} into self_attn.qkv and quantizes the 180 hot DiT Linear
weights (self_attn.{qkv,o}, cross_attn.{q,o}, ffn.{0,2} across all 30 blocks) to
per-tensor float8_e4m3fn + float32 weight_scale, matching wearact_fast.py bit-for-bit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def quantize_fp8_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.detach().to(torch.float32)
    scale = (wf.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).reshape(())
    wq = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return wq, scale


def export_fp8(src_path: Path, dst_path: Path) -> None:
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        raw = {k: f.get_tensor(k) for k in f.keys()}

    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    # 1. Fuse self_attn.{q,k,v} -> self_attn.qkv and quantize to FP8 E4M3.
    block_indices = sorted({
        int(k.split(".")[2])
        for k in raw
        if k.startswith("model.blocks.") and k.endswith(".self_attn.q.weight")
    })
    quant_count = 0
    for bi in block_indices:
        prefix = f"model.blocks.{bi}.self_attn"
        qw = raw[f"{prefix}.q.weight"]
        kw = raw[f"{prefix}.k.weight"]
        vw = raw[f"{prefix}.v.weight"]
        qkv_w = torch.cat([qw, kw, vw], dim=0)
        wq, scale = quantize_fp8_tensor(qkv_w)
        out[f"{prefix}.qkv.weight"] = wq
        out[f"{prefix}.qkv.weight_scale"] = scale
        consumed.update({f"{prefix}.q.weight", f"{prefix}.k.weight", f"{prefix}.v.weight"})
        quant_count += 1

        if f"{prefix}.q.bias" in raw:
            qkv_b = torch.cat([raw[f"{prefix}.q.bias"], raw[f"{prefix}.k.bias"], raw[f"{prefix}.v.bias"]], dim=0)
            out[f"{prefix}.qkv.bias"] = qkv_b.to(torch.bfloat16).contiguous()
            consumed.update({f"{prefix}.q.bias", f"{prefix}.k.bias", f"{prefix}.v.bias"})

        for sub in ("self_attn.o", "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2"):
            wk = f"model.blocks.{bi}.{sub}.weight"
            wq, scale = quantize_fp8_tensor(raw[wk])
            out[wk] = wq
            out[f"model.blocks.{bi}.{sub}.weight_scale"] = scale
            consumed.add(wk)
            quant_count += 1

    # 2. Copy all remaining tensors unchanged (norms, biases, embeddings, cross_attn.{k,v}, head).
    for k, v in raw.items():
        if k in consumed:
            continue
        out[k] = v.contiguous()

    metadata["dtype"] = "fp8_e4m3fn"
    metadata["quantization"] = "fp8_e4m3_per_tensor_fused_qkv"
    metadata["quantized_linear_count"] = str(quant_count)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_path), metadata=metadata)
    src_gb = src_path.stat().st_size / (1024**3)
    dst_gb = dst_path.stat().st_size / (1024**3)
    print(
        f"[export_fp8] Quantized {quant_count} Linear weights (fused QKV) | "
        f"{src_gb:.2f} GiB -> {dst_gb:.2f} GiB | saved: {dst_path}",
        flush=True,
    )


def export_vae_encoder(vae_pth: Path, dst_path: Path) -> None:
    st = torch.load(str(vae_pth), map_location="cpu", weights_only=True)
    out = {
        k: v.to(torch.bfloat16).contiguous()
        for k, v in st.items()
        if k.startswith("encoder.") or k.startswith("conv1.")
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_path), metadata={"base_model": "Wan-AI/Wan2.2-TI2V-5B", "component": "vae_encoder", "dtype": "bfloat16"})
    dst_mb = dst_path.stat().st_size / (1024**2)
    print(f"[export_fp8] Exported {len(out)} VAE encoder tensors ({dst_mb:.1f} MiB) -> {dst_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=None, help="Official BF16 WearAct-480p model.safetensors")
    parser.add_argument("--dst", type=Path, default=None, help="Output FP8 E4M3 safetensors path")
    parser.add_argument("--vae-src", type=Path, default=None, help="Optional Wan2.2_VAE.pth to extract pure BF16 encoder safetensors")
    parser.add_argument("--vae-dst", type=Path, default=None, help="Output wan22_vae_encoder_bf16.safetensors path")
    args = parser.parse_args()
    if args.src and args.dst:
        export_fp8(args.src, args.dst)
    if args.vae_src and args.vae_dst:
        export_vae_encoder(args.vae_src, args.vae_dst)
    if not ((args.src and args.dst) or (args.vae_src and args.vae_dst)):
        parser.error("Provide (--src and --dst) and/or (--vae-src and --vae-dst)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
