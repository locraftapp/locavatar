#!/usr/bin/env python3
"""Convert SenseNova-Realita-V1.0 pruned INT8 ConvRot-256 checkpoint to native MLX affine Q4/Q8.

De-rotates ConvRot-256 weights losslessly on Apple Silicon GPU (`W_orig = W_rot @ H256`
per 256-wide K-block, since `H256` is symmetric orthogonal: `H256^T = H256`, `H256^2 = I`),
then packs each quantized projection into MLX affine Q4 (g64, ~10.9 GB total, 100% resident
on 24 GB Apple Silicon) or Q8 (g64, ~20.8 GB).

All compact non-quantized layers (rank-8 AdaLN `[96768, 8]` F16, `adaln_t_table`, norms,
`token_refiner`, patch embeddings, output heads, `rope.inv_freq`) are copied cleanly.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..common.safetensors_io import (
    AlignedSafetensorsFile,
    mlx_array_to_bytes,
    mlx_dtype_to_safetensors,
    save_safetensors_stream,
)


def build_h256_mlx() -> mx.array:
    """Exact ConvRot-256 symmetric orthogonal matrix (radix-4 H4^{otimes 4} / 16)."""
    h4 = np.array(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    h = h4
    for _ in range(3):
        h = np.kron(h, h4)
    return mx.array(h * (1.0 / 16.0), dtype=mx.float32)


def derotate_convrot256(w_rot: mx.array, h256: mx.array) -> mx.array:
    """Apply inverse ConvRot-256 along K axis: `[N, K] -> [N, K//256, 256] @ H256 -> [N, K]`."""
    n, k = w_rot.shape
    assert k % 256 == 0, f"K={k} not divisible by 256"
    # Process in row chunks to keep peak GPU RAM tiny
    chunk = 4096
    parts = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        blk = w_rot[start:end].astype(mx.float32).reshape(end - start, k // 256, 256)
        unrot = (blk @ h256).reshape(end - start, k).astype(mx.bfloat16)
        mx.eval(unrot)
        parts.append(unrot)
    return mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def convert_realita_int8_convrot_to_mlx(
    src_path: Path,
    out_path: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> Path:
    t0 = time.perf_counter()
    h256 = build_h256_mlx()
    mx.eval(h256)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_path.with_suffix(".raw.tmp")
    specs: list[tuple[str, str, list[int], int]] = []
    parity_checked = False

    def emit(fp, name: str, arr: mx.array) -> None:
        mx.eval(arr)
        dt_str, bpe = mlx_dtype_to_safetensors(arr.dtype)
        raw = mlx_array_to_bytes(arr)
        assert len(raw) == arr.size * bpe
        fp.write(raw)
        specs.append((name, dt_str, list(arr.shape), len(raw)))

    with AlignedSafetensorsFile(src_path) as sf, raw_tmp.open("wb") as raw_fp:
        all_keys = sorted(sf.keys())
        src_meta = dict(sf.metadata)

        # Find all ConvRot INT8 prefixes (`*.comfy_quant` + `*.weight_scale`)
        convrot_prefixes: set[str] = set()
        for k in all_keys:
            if k.endswith(".comfy_quant"):
                pfx = k[: -len(".comfy_quant")]
                cfg = json.loads(sf.get_bytes(k).decode("utf-8"))
                if cfg.get("convrot", False):
                    convrot_prefixes.add(pfx)

        print(
            f"[realita-mlx-q{bits}] source={src_path.name} tensors={len(all_keys)} convrot_linears={len(convrot_prefixes)}",
            flush=True,
        )

        skip_keys: set[str] = set()
        for pfx in convrot_prefixes:
            skip_keys.add(f"{pfx}.comfy_quant")
            skip_keys.add(f"{pfx}.weight")
            skip_keys.add(f"{pfx}.weight_scale")
            skip_keys.add(f"{pfx}.weight_scale_2")

        # Emit all non-ConvRot tensors directly (skip comfy_attention.config metadata bytes)
        for k in all_keys:
            if k in skip_keys or k.endswith(".comfy_attention.config"):
                continue
            arr = sf.get_mlx(k)
            emit(raw_fp, k, arr)

        # De-rotate & quantize each ConvRot-256 INT8 weight to MLX affine Q4/Q8
        sorted_prefixes = sorted(convrot_prefixes)
        for idx, pfx in enumerate(sorted_prefixes):
            w_i8 = sf.get_mlx(f"{pfx}.weight").astype(mx.float32)  # [N, K]
            scale = sf.get_mlx(f"{pfx}.weight_scale").astype(mx.float32)  # [N, 1] or scalar
            w_rot = w_i8 * scale
            w_orig = derotate_convrot256(w_rot, h256)

            wq, sc, bi = mx.quantize(w_orig, group_size=group_size, bits=bits)
            mx.eval(wq, sc, bi)

            if not parity_checked:
                # Verify (x @ H256) @ w_rot.T == x @ w_orig.T and measure Q-error
                x_test = mx.random.normal((16, w_orig.shape[1]), dtype=mx.float32)
                x_rot = (x_test.reshape(16, -1, 256) @ h256).reshape(16, -1)
                y_ref = x_rot @ w_rot.T
                y_mlx = mx.quantized_matmul(
                    x_test.astype(mx.bfloat16), wq, sc.astype(mx.bfloat16), bi.astype(mx.bfloat16),
                    transpose=True, group_size=group_size, bits=bits,
                ).astype(mx.float32)
                mx.eval(y_ref, y_mlx)
                rel_rms = float(mx.sqrt(mx.mean((y_ref - y_mlx) ** 2)) / (mx.sqrt(mx.mean(y_ref ** 2)) + 1e-8))
                print(f"[realita-mlx-q{bits}] parity check on {pfx}: rel_rms={rel_rms * 100:.2f}%", flush=True)
                parity_checked = True

            emit(raw_fp, f"{pfx}.weight", wq)
            emit(raw_fp, f"{pfx}.scales", sc.astype(mx.bfloat16))
            emit(raw_fp, f"{pfx}.biases", bi.astype(mx.bfloat16))
            del w_i8, scale, w_rot, w_orig, wq, sc, bi
            if (idx + 1) % 20 == 0 or idx + 1 == len(sorted_prefixes):
                mx.clear_cache()
                print(f"[realita-mlx-q{bits}] {idx + 1}/{len(sorted_prefixes)} matrices ({time.perf_counter() - t0:.1f}s)", flush=True)

    def copy_raw(fp):
        with raw_tmp.open("rb") as src:
            while True:
                buf = src.read(32 * 1024 * 1024)
                if not buf:
                    break
                fp.write(buf)

    meta = {
        "minimax_h3": src_meta.get("minimax_h3", "adaln_basis"),
        "source": src_meta.get("source", "transformer_realita"),
        "format": "mlx_affine",
        "quantization": json.dumps({"bits": bits, "group_size": group_size, "mode": "affine"}),
    }
    save_safetensors_stream(out_path, specs, copy_raw, metadata=meta)
    raw_tmp.unlink(missing_ok=True)
    print(
        f"[realita-mlx-q{bits}] wrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SenseNova-Realita-V1.0 INT8 ConvRot to MLX Q4/Q8")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()
    convert_realita_int8_convrot_to_mlx(args.src, args.out, bits=args.bits, group_size=args.group_size)


if __name__ == "__main__":
    main()
