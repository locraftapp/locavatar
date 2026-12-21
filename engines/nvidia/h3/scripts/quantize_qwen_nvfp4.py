#!/usr/bin/env python3
"""Quantize pruned Qwen3-VL-32B INT8 ConvRot-256 text encoder to Four-Over-Six NVFP4 ConvRot-256.

Converts `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (~25.3 GiB) ->
`qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors` (~15.3 GiB, -10 GiB disk/RAM & ~44% less I/O),
preserving 100% of vision encoder (`visual.*`), token embeddings, and norms verbatim.
Uses exact Four-Over-Six block-16 NVFP4 quantization on GPU (~45s on RTX 5090).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_realita_svdquant_nvfp4 import (
    MmapSafetensors,
    quantize_nvfp4_four_over_six,
    write_safetensors_streaming,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True,
                    help="Source qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    ap.add_argument("--output", type=Path, required=True,
                    help="Destination qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Quantizing Qwen3-VL-32B INT8 ConvRot-256 -> Four-Over-Six NVFP4 on {device}", flush=True)
    t0 = time.time()

    comfy_quant_json = json.dumps(
        {"format": "nvfp4", "convrot": True, "convrot_groupsize": 256},
        separators=(",", ":"),
    ).encode("utf-8")
    comfy_quant_tensor = torch.from_numpy(np.frombuffer(comfy_quant_json, dtype=np.uint8).copy())

    out_tensors: dict[str, torch.Tensor] = {}
    rel_errs = []
    frac4s = []

    with MmapSafetensors(args.input) as sf:
        meta = dict(sf.metadata() or {})
        quant_prefixes = sorted(k[:-len(".comfy_quant")] for k in sf.keys() if k.endswith(".comfy_quant"))
        quant_set = set(quant_prefixes)
        print(f"Found {len(quant_prefixes)} ConvRot-256 linear projections", flush=True)

        # Copy all non-quantized tensors verbatim (vision encoder, embed_tokens, norms)
        for k in sf.keys():
            if any(k == f"{p}.{suf}" for p in quant_set for suf in ("weight", "weight_scale", "comfy_quant")):
                continue
            out_tensors[k] = sf.get_tensor(k)
        print(f"Copied {len(out_tensors)} non-quantized tensors in {time.time()-t0:.1f}s", flush=True)

        # Quantize all 350 ConvRot-256 linear projections using Four-Over-Six NVFP4
        for idx, pfx in enumerate(quant_prefixes):
            w_i8 = sf.get_tensor(f"{pfx}.weight").to(device=device, dtype=torch.float32)
            sc = sf.get_tensor(f"{pfx}.weight_scale").to(device=device, dtype=torch.float32)
            while sc.ndim < w_i8.ndim:
                sc = sc.unsqueeze(-1)
            w_fp32 = w_i8 * sc
            packed, scales_fp8, scale2, w_deq, f4 = quantize_nvfp4_four_over_six(
                w_fp32, col_weights=None, use_four_over_six=True)
            rel_err = float((w_fp32 - w_deq).norm().item() / w_fp32.norm().clamp(min=1e-8).item())
            rel_errs.append(rel_err)
            frac4s.append(f4)

            out_tensors[f"{pfx}.weight"] = packed.cpu()
            out_tensors[f"{pfx}.weight_scale"] = scales_fp8.cpu()
            out_tensors[f"{pfx}.weight_scale_2"] = torch.tensor([scale2], dtype=torch.float32)
            out_tensors[f"{pfx}.comfy_quant"] = comfy_quant_tensor

            if (idx + 1) % 35 == 0 or idx == 0:
                print(f"  [{idx+1:3d}/{len(quant_prefixes)}] {pfx:40s} rel_err={rel_err*100:5.2f}% "
                      f"(4/6={f4*100:4.1f}%, elapsed={time.time()-t0:.1f}s)", flush=True)

    mean_err = float(np.mean(rel_errs))
    max_err = float(np.max(rel_errs))
    mean_46 = float(np.mean(frac4s))
    meta.update({
        "format": "locraft-h3-qwen-nvfp4-convrot",
        "four_over_six": "true",
        "quantized_projections": str(len(quant_prefixes)),
        "mean_rel_err": f"{mean_err:.6f}",
        "max_rel_err": f"{max_err:.6f}",
        "four_over_six_frac": f"{mean_46:.4f}",
    })
    print(f"Quantization complete in {time.time()-t0:.1f}s: mean_rel_err={mean_err*100:.2f}% "
          f"(max={max_err*100:.2f}%), 4/6={mean_46*100:.1f}%", flush=True)
    t_save = time.time()
    write_safetensors_streaming(args.output, out_tensors, meta)
    print(f"SAVED: {args.output} ({args.output.stat().st_size / 1024**3:.2f} GiB) in {time.time()-t_save:.1f}s", flush=True)


if __name__ == "__main__":
    main()
