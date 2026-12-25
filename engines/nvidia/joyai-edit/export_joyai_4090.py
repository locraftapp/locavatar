#!/usr/bin/env python3
"""Quantize JoyAI-Video-Edit-1.1 (joyai_video_edit_dit_1101_face++.pth, 30.29 GiB BF16)
into a compact 11.6 GiB RTX 4090 checkpoint:
  - Image stream Linears (40 blocks x 4 = 160 layers): FP8 E4M3 per-channel (7.50 GiB)
  - Text stream Linears (40 blocks x 4 = 160 layers): INT4 group-128 (3.75 GiB)
  - Embeddings / norms / modulations / biases: BF16 (~0.35 GiB)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_ops import quantize_bf16_to_fp8_colmajor, quantize_bf16_to_int4_g128

IMG_QUANT_SUFFIXES = (
    ".img_attn_qkv.weight",
    ".img_attn_proj.weight",
    ".img_mlp.net.0.proj.weight",
    ".img_mlp.net.2.weight",
)
TXT_QUANT_SUFFIXES = (
    ".txt_attn_qkv.weight",
    ".txt_attn_proj.weight",
    ".txt_mlp.net.0.proj.weight",
    ".txt_mlp.net.2.weight",
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Path to joyai_video_edit_dit_1101_face++.pth")
    p.add_argument("--output", type=Path, required=True, help="Output .safetensors path")
    p.add_argument("--txt-mode", choices=["int4", "fp8"], default="int4",
                   help="Quantization for text stream (default: int4 -> 11.6 GiB total for 24 GB 4090)")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[joyai-quant] Loading {args.input} (sequential CPU read)...", flush=True)
    sd = torch.load(str(args.input), map_location="cpu", weights_only=True, mmap=False)
    if "model" in sd:
        sd = sd["model"]

    # Strip any wrapper prefix
    for prefix in ("model.", "module.", "transformer."):
        if any(k.startswith(prefix) for k in sd):
            sd = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items()}

    out: dict[str, torch.Tensor] = {}
    n_fp8 = 0
    n_int4 = 0
    n_bf16 = 0

    keys = sorted(sd.keys())
    for idx, k in enumerate(keys):
        v = sd.pop(k)
        if k.startswith("double_blocks.") and any(k.endswith(s) for s in IMG_QUANT_SUFFIXES):
            wq, ws = quantize_bf16_to_fp8_colmajor(v.to(device=device, dtype=torch.bfloat16))
            out[k] = wq.cpu()
            out[k[:-7] + ".weight_scale"] = ws.cpu()
            n_fp8 += 1
        elif k.startswith("double_blocks.") and any(k.endswith(s) for s in TXT_QUANT_SUFFIXES):
            if args.txt_mode == "int4":
                wq, ws = quantize_bf16_to_int4_g128(v.to(device=device, dtype=torch.bfloat16))
                out[k] = wq.cpu()
                out[k[:-7] + ".weight_scale"] = ws.cpu()
                n_int4 += 1
            else:
                wq, ws = quantize_bf16_to_fp8_colmajor(v.to(device=device, dtype=torch.bfloat16))
                out[k] = wq.cpu()
                out[k[:-7] + ".weight_scale"] = ws.cpu()
                n_fp8 += 1
        else:
            if k == "img_in.weight" and v.ndim == 2:
                # Keep standard 5D Conv3d shape [4096, 64, 1, 1, 1]
                v = v.reshape(v.shape[0], v.shape[1], 1, 1, 1)
            out[k] = v.to(torch.bfloat16).contiguous()
            n_bf16 += 1

        if (idx + 1) % 200 == 0 or idx + 1 == len(keys):
            print(f"[joyai-quant] Processed {idx + 1}/{len(keys)} tensors ({time.time() - t0:.1f}s)...", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[joyai-quant] Saving {args.output}...", flush=True)
    save_file(out, str(args.output), metadata={
        "format": "joyai-video-edit-1.1-4090-v1",
        "img_quant": "fp8_e4m3_per_channel",
        "txt_quant": "int4_g128" if args.txt_mode == "int4" else "fp8_e4m3_per_channel",
    })
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps({
        "format": "joyai-video-edit-1.1-4090-v1",
        "source": args.input.name,
        "img_quant": "fp8_e4m3_per_channel",
        "txt_quant": "int4_g128" if args.txt_mode == "int4" else "fp8_e4m3_per_channel",
        "fp8_layers": n_fp8,
        "int4_layers": n_int4,
        "bf16_tensors": n_bf16,
    }, indent=2) + "\n")
    gb = args.output.stat().st_size / (1024**3)
    print(f"[joyai-quant] DONE: {args.output} ({gb:.2f} GiB | fp8={n_fp8}, int4={n_int4}, bf16={n_bf16}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
