#!/usr/bin/env python3
"""Encode a text prompt with UMT5-XXL into a standalone BF16 safetensors file for wearact_native --cond."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pipeline_wan as pw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True, help="Path to Wan2.2-TI2V-5B/ (needs models_t5_umt5-xxl-enc-bf16.pth + google/)")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="Output prompt_embeds.safetensors path")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if args.prompt is not None:
        prompt = args.prompt.strip()
    elif args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    else:
        raise ValueError("Provide either --prompt or --prompt-file")

    backend = pw._backend(None)
    t5 = backend.WanTextEncoder(**pw._filter_kwargs(backend.WanTextEncoder.__init__, {
        "model_name": str(args.base_dir), "device": torch.device("cpu"), "dtype": torch.bfloat16,
    })).to(device=args.device, dtype=torch.bfloat16)

    with torch.inference_mode():
        out = t5(text_prompts=[prompt])
        emb = out["prompt_embeds"][0].to(device="cpu", dtype=torch.bfloat16).contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"prompt_embeds": emb}, str(args.out), metadata={"prompt": prompt})
    print(f"[encode_prompt] Saved {tuple(emb.shape)} BF16 -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
