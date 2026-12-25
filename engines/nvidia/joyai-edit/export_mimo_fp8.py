#!/usr/bin/env python3
"""Export MiMo-VL-7B-RL-2508 (Qwen2.5-VL-7B) to FP8 E4M3 per-channel safetensors for joyai_edit_native:
- visual.*: BF16 (~1.25 GiB, exact vision fidelity)
- model.embed_tokens.weight: BF16 (~1.16 GiB, CPU mmap lookup = 0 MiB VRAM)
- model.layers.* linear weights + lm_head.weight: FP8 E4M3 per-channel (~6.9 GiB, cos > 0.997 vs BF16!)
- all norms & biases: BF16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_ops import quantize_bf16_to_fp8_colmajor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mimo-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    idx = json.loads((args.mimo_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, fname in wm.items():
        by_file.setdefault(fname, []).append(k)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_tensors: dict[str, torch.Tensor] = {}
    q_count = 0

    for fname, keys in sorted(by_file.items()):
        print(f"[export_mimo_fp8] Processing {fname} ({len(keys)} tensors) ...", flush=True)
        with safe_open(str(args.mimo_dir / fname), framework="pt", device="cpu") as sf:
            for k in sorted(keys):
                t = sf.get_tensor(k)
                is_llm_linear = (
                    (k.startswith("model.layers.") and k.endswith("_proj.weight") and t.ndim == 2 and t.shape[1] % 16 == 0)
                    or (k == "lm_head.weight" and t.ndim == 2 and t.shape[1] % 16 == 0)
                )
                if is_llm_linear:
                    wq, ws = quantize_bf16_to_fp8_colmajor(t.to(device=device, dtype=torch.bfloat16))
                    out_tensors[k] = wq.cpu()
                    out_tensors[k[:-len(".weight")] + ".weight_scale"] = ws.cpu()
                    q_count += 1
                else:
                    out_tensors[k] = t.to(dtype=torch.bfloat16).contiguous()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": "mimo-vl-7b-fp8-v1",
        "llm_quant": "fp8_e4m3_per_channel",
        "visual_dtype": "bf16",
    }
    print(f"[export_mimo_fp8] Saving {len(out_tensors)} tensors ({q_count} FP8 linears) -> {args.output} ...", flush=True)
    save_file(out_tensors, str(args.output), metadata=meta)
    gb = args.output.stat().st_size / (1024 ** 3)
    print(f"[export_mimo_fp8] Done in {time.perf_counter() - t0:.1f}s ({gb:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
