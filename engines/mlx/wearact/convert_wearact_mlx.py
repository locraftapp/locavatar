#!/usr/bin/env python3
"""Convert WearAct-480p FP8 E4M3 safetensors to native MLX affine Q4/Q8 (g64).

Usage:
    wearact_convert_mlx \
      --src /Volumes/BANQ/Workspace/locraft/models/WearAct-480p/wearact-480p-fp8-e4m3.safetensors \
      --out /Volumes/BANQ/Workspace/locraft/models/WearAct-480p/wearact-480p-mlx-int4-g64.safetensors \
      --bits 4 --group-size 64
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engines.mlx.common.fp8_utils import dequantize_fp8_e4m3_to_mlx
from engines.mlx.common.safetensors_io import (
    CheckpointStore,
    mlx_array_to_bytes,
    mlx_dtype_to_safetensors,
    save_safetensors_stream,
)


def convert_wearact_fp8_to_mlx(
    src_path: Path,
    out_path: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> Path:
    t0 = time.perf_counter()
    specs: list[tuple[str, str, list[int], int]] = []
    # Stream tensors into a temp buffer list of (action, key) to avoid holding 5B weights in RAM at once
    plan: list[tuple[str, str]] = []

    with CheckpointStore(src_path) as store:
        keys = sorted(store.keys())
        fp8_prefixes: set[str] = set()
        for k in keys:
            if k.endswith(".weight_scale"):
                fp8_prefixes.add(k[: -len(".weight_scale")])

        for k in keys:
            if k.endswith(".weight_scale"):
                continue
            if k.endswith(".weight") and k[: -len(".weight")] in fp8_prefixes:
                pfx = k[: -len(".weight")]
                _, shape = store.info(k)
                n_out, n_in = int(shape[0]), int(shape[1])
                if n_in % group_size == 0:
                    packed_cols = (n_in * bits) // 32
                    grp_cols = n_in // group_size
                    specs.append((f"{pfx}.weight", "U32", [n_out, packed_cols], n_out * packed_cols * 4))
                    specs.append((f"{pfx}.scales", "BF16", [n_out, grp_cols], n_out * grp_cols * 2))
                    specs.append((f"{pfx}.biases", "BF16", [n_out, grp_cols], n_out * grp_cols * 2))
                    plan.append(("quant_fp8", pfx))
                else:
                    specs.append((k, "BF16", list(shape), n_out * n_in * 2))
                    plan.append(("dequant_fp8", pfx))
            else:
                dt_str, shape = store.info(k)
                arr_dt = mx.bfloat16 if dt_str in ("BF16", "F32", "F16") else None
                out_dt_str = "BF16" if arr_dt == mx.bfloat16 else dt_str
                itemsize = 2 if out_dt_str == "BF16" else (4 if out_dt_str in ("F32", "I32", "U32") else 2)
                numel = 1
                for d in shape:
                    numel *= int(d)
                specs.append((k, out_dt_str, list(shape), numel * itemsize))
                plan.append(("copy", k))

        def writer(fp) -> None:
            q_count = 0
            for idx, (kind, key_or_pfx) in enumerate(plan):
                if kind == "quant_fp8":
                    raw = store.get_numpy(f"{key_or_pfx}.weight")
                    scale = store.get_numpy(f"{key_or_pfx}.weight_scale")
                    w = dequantize_fp8_e4m3_to_mlx(raw, scale, dtype=mx.bfloat16)
                    qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits)
                    qs = qs.astype(mx.bfloat16)
                    qb = qb.astype(mx.bfloat16)
                    mx.eval(qw, qs, qb)
                    fp.write(mlx_array_to_bytes(qw))
                    fp.write(mlx_array_to_bytes(qs))
                    fp.write(mlx_array_to_bytes(qb))
                    del w, qw, qs, qb
                    q_count += 1
                    if q_count % 30 == 0:
                        mx.clear_cache()
                        sys.stderr.write(f"[wearact-convert] quantized {q_count}/{len(fp8_prefixes)} layers...\n")
                        sys.stderr.flush()
                elif kind == "dequant_fp8":
                    raw = store.get_numpy(f"{key_or_pfx}.weight")
                    scale = store.get_numpy(f"{key_or_pfx}.weight_scale")
                    w = dequantize_fp8_e4m3_to_mlx(raw, scale, dtype=mx.bfloat16)
                    fp.write(mlx_array_to_bytes(w))
                    del w
                else:
                    dt_str, _ = store.info(key_or_pfx)
                    target_dt = mx.bfloat16 if dt_str in ("BF16", "F32", "F16") else None
                    arr = store.get_mlx(key_or_pfx, dtype=target_dt)
                    fp.write(mlx_array_to_bytes(arr))
                    del arr

        meta = {
            "format": "locavatar_wearact_mlx",
            "quant_bits": str(bits),
            "quant_group_size": str(group_size),
            "source": src_path.name,
        }
        save_safetensors_stream(out_path, specs, writer, metadata=meta)

    dt = time.perf_counter() - t0
    gb = out_path.stat().st_size / (1024 ** 3)
    print(f"[wearact-convert] Wrote {out_path} ({gb:.2f} GiB, Q{bits} g{group_size}) in {dt:.1f}s")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert WearAct-480p FP8 safetensors to MLX Q4/Q8")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()
    convert_wearact_fp8_to_mlx(args.src, args.out, bits=args.bits, group_size=args.group_size)


if __name__ == "__main__":
    main()
