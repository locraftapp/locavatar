#!/usr/bin/env python3
"""Offline weight converter & AdaLN folder for Vidu-S3 Avatar Mini MLX.

Produces compact, fast-loading MLX safetensors checkpoints:
1. `extract-wan22-encoder`: extracts only `encoder.*` and `conv1.*` (285 MB) from
   the 2.8 GB `Wan2.2_VAE.pth` into a single `.safetensors` file (0.2 s load, zero PyTorch).
2. `compact-backbone`: folds the 5.15 GB AdaLN `modulate_proj` weights into tiny
   precomputed `(0.0, 0.75, 0.953125, 1.0)` tables and quantizes/repacks the remaining
   linear layers to MLX affine Q4 (g64, ~7.6 GB) or Q8 (g64, ~15.3 GB).
3. `compact-refiner`: folds the 6.48 GB AdaLN `modulate_proj` weights into `(0.0, 0.5)`
   tables and packs all linear layers to MLX affine Q8 (~10.3 GB) or Q4 (~5.2 GB).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ..common.safetensors_io import (
    CheckpointStore,
    mlx_array_to_bytes,
    mlx_dtype_to_safetensors,
    save_safetensors_stream,
)
from .backbone_mlx import _eval_adamod, _timestep_embedding, load_linear_from_store
from .refiner_mlx import _eval_refiner_adamod
from .video_vae_mlx import _load_pth_encoder_tensors


def extract_wan22_encoder(pth_path: Path, out_path: Path) -> Path:
    t0 = time.perf_counter()
    sd = _load_pth_encoder_tensors(pth_path, dtype=mx.bfloat16)
    specs = []
    ordered_keys = sorted(sd.keys())
    for k in ordered_keys:
        arr = sd[k]
        mx.eval(arr)
        dt_str, bpe = mlx_dtype_to_safetensors(arr.dtype)
        nbytes = arr.size * bpe
        specs.append((k, dt_str, list(arr.shape), nbytes))

    def writer(fp):
        for k in ordered_keys:
            fp.write(mlx_array_to_bytes(sd[k]))

    res = save_safetensors_stream(out_path, specs, writer, metadata={"format": "mlx", "component": "wan22_encoder"})
    print(f"[wan22-encoder] saved {len(ordered_keys)} tensors ({res.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s -> {res}", flush=True)
    return res


def _dequantize_or_load_bf16(store: CheckpointStore, prefix: str, default_bits: int, default_gs: int) -> mx.array:
    if f"{prefix}.scales" in store:
        lin = load_linear_from_store(store, prefix, default_bits=default_bits, default_group_size=default_gs)
        return mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits).astype(mx.bfloat16)
    if f"{prefix}.weight_scale" in store:
        lin = load_linear_from_store(store, prefix, default_bits=8, default_group_size=default_gs)
        return mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=8).astype(mx.bfloat16)
    return store.get_mlx(f"{prefix}.weight", dtype=mx.bfloat16)


def compact_backbone(src_dir: Path, out_dir: Path, bits: int = 4, group_size: int = 64) -> Path:
    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_layers"])
    src_q = cfg.get("quantization", {})
    src_bits = int(src_q.get("bits", 8))
    src_gs = int(src_q.get("group_size", 64))
    timesteps = (0.0, 0.75, 0.953125, 1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model.safetensors"

    # Build ordered list of output tensors (streaming to disk in 2 passes would double work;
    # instead quantize block-by-block and write per-shard or single file via temp raw data file!)
    raw_tmp = out_file.with_suffix(".raw.tmp")
    specs: list[tuple[str, str, list[int], int]] = []

    def emit(fp, name: str, arr: mx.array) -> None:
        mx.eval(arr)
        dt_str, bpe = mlx_dtype_to_safetensors(arr.dtype)
        raw = mlx_array_to_bytes(arr)
        assert len(raw) == arr.size * bpe
        fp.write(raw)
        specs.append((name, dt_str, list(arr.shape), len(raw)))

    def emit_linear(fp, store: CheckpointStore, prefix: str, quantize: bool = True) -> None:
        if f"{prefix}.bias" in store:
            emit(fp, f"{prefix}.bias", store.get_mlx(f"{prefix}.bias", dtype=mx.bfloat16))
        if not quantize:
            w = _dequantize_or_load_bf16(store, prefix, src_bits, src_gs)
            emit(fp, f"{prefix}.weight", w)
            return
        # If already quantized with matching bits & group_size, copy verbatim
        if f"{prefix}.scales" in store and bits == src_bits and group_size == src_gs:
            emit(fp, f"{prefix}.weight", store.get_mlx(f"{prefix}.weight"))
            emit(fp, f"{prefix}.scales", store.get_mlx(f"{prefix}.scales", dtype=mx.bfloat16))
            emit(fp, f"{prefix}.biases", store.get_mlx(f"{prefix}.biases", dtype=mx.bfloat16))
            return
        w_bf16 = _dequantize_or_load_bf16(store, prefix, src_bits, src_gs)
        if w_bf16.shape[-1] % group_size == 0 and w_bf16.size >= 65536:
            wq, sc, bi = mx.quantize(w_bf16, group_size=group_size, bits=bits)
            emit(fp, f"{prefix}.weight", wq)
            emit(fp, f"{prefix}.scales", sc.astype(mx.bfloat16))
            emit(fp, f"{prefix}.biases", bi.astype(mx.bfloat16))
        else:
            emit(fp, f"{prefix}.weight", w_bf16)

    with CheckpointStore(src_dir) as store, raw_tmp.open("wb") as raw_fp:
        # 1. Precompute timestep embeddings and final_layer.scale
        tl1 = load_linear_from_store(store, "timestep_embed.linear1", default_bits=src_bits, default_group_size=src_gs)
        tl2 = load_linear_from_store(store, "timestep_embed.linear2", default_bits=src_bits, default_group_size=src_gs)
        t_embs = [_timestep_embedding(t, tl1, tl2, fp32_silu=True) for t in timesteps]
        mx.eval(*t_embs)
        del tl1, tl2

        fl_mod = load_linear_from_store(store, "final_layer.adaln_modulation.1", default_bits=src_bits, default_group_size=src_gs)
        final_scale = mx.concatenate([1.0 + fl_mod(nn.silu(e.astype(mx.float32)).astype(mx.bfloat16)) for e in t_embs], axis=0)
        emit(raw_fp, "final_layer.scale", final_scale.astype(mx.bfloat16))
        del fl_mod

        # Small edge layers stay BF16 or quantized
        emit_linear(raw_fp, store, "patch_embed.0", quantize=False)
        emit(raw_fp, "patch_embed.1.weight", store.get_mlx("patch_embed.1.weight", dtype=mx.bfloat16))
        emit_linear(raw_fp, store, "a_embed.0", quantize=False)
        emit(raw_fp, "a_embed.1.weight", store.get_mlx("a_embed.1.weight", dtype=mx.bfloat16))
        emit_linear(raw_fp, store, "c_embed.y_proj", quantize=True)
        emit_linear(raw_fp, store, "final_layer.linear", quantize=False)

        for i in range(num_layers):
            p = f"vidu_blocks.{i}"
            last = (i == num_layers - 1)
            # Fold AdaLN
            xm = load_linear_from_store(store, f"{p}.x_adamod.modulate_proj", default_bits=src_bits, default_group_size=src_gs)
            emit(raw_fp, f"{p}.x_modulation", mx.stack([_eval_adamod(e, xm, fp32_silu=True) for e in t_embs], axis=0))
            del xm
            am = load_linear_from_store(store, f"{p}.a_adamod.modulate_proj", default_bits=src_bits, default_group_size=src_gs)
            emit(raw_fp, f"{p}.a_modulation", _eval_adamod(t_embs[0], am, fp32_silu=True))
            del am
            cm = load_linear_from_store(store, f"{p}.c_adamod.modulate_proj", default_bits=src_bits, default_group_size=src_gs)
            emit(raw_fp, f"{p}.c_modulation", _eval_adamod(t_embs[0], cm, fp32_silu=True))
            del cm

            for name in (
                "self_attention.x_qkv", "self_attention.a_qkv", "self_attention.c_qkv",
                "self_attention.x_proj", "self_attention.a_proj",
                "x_mlp.linear_fc1", "x_mlp.linear_fc2",
                "a_mlp.linear_fc1", "a_mlp.linear_fc2",
            ):
                emit_linear(raw_fp, store, f"{p}.{name}", quantize=True)
            if not last:
                for name in ("self_attention.c_proj", "c_mlp.linear_fc1", "c_mlp.linear_fc2"):
                    emit_linear(raw_fp, store, f"{p}.{name}", quantize=True)

            for norm_k in (
                "self_attention.q_layernorm.weight", "self_attention.k_layernorm.weight",
                "self_attention.a_q_layernorm.weight", "self_attention.a_k_layernorm.weight",
                "self_attention.c_q_layernorm.weight", "self_attention.c_k_layernorm.weight",
            ):
                emit(raw_fp, f"{p}.{norm_k}", store.get_mlx(f"{p}.{norm_k}", dtype=mx.bfloat16))
            if f"{p}.self_attention.r_embed.weight" in store:
                emit(raw_fp, f"{p}.self_attention.r_embed.weight", store.get_mlx(f"{p}.self_attention.r_embed.weight", dtype=mx.bfloat16))
            mx.clear_cache()
            if (i + 1) % 6 == 0 or i == num_layers - 1:
                print(f"[backbone-q{bits}] block {i + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Assemble final safetensors header + raw body
    def copy_raw(fp):
        with raw_tmp.open("rb") as src:
            while True:
                chunk = src.read(32 * 1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)

    save_safetensors_stream(
        out_file, specs, copy_raw,
        metadata={"format": "mlx_affine_folded", "bits": str(bits), "group_size": str(group_size)},
    )
    raw_tmp.unlink(missing_ok=True)
    new_cfg = dict(cfg)
    new_cfg["gemm_backend"] = "mlx_affine"
    new_cfg["adaln_folded"] = True
    new_cfg["quantization"] = {"bits": bits, "group_size": group_size, "mode": "affine"}
    (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[backbone-q{bits}] done: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_dir


def compact_refiner(src_dir: Path, out_dir: Path, bits: int = 8, group_size: int = 64) -> Path:
    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_layers"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model.safetensors"
    raw_tmp = out_file.with_suffix(".raw.tmp")
    specs: list[tuple[str, str, list[int], int]] = []

    def emit(fp, name: str, arr: mx.array) -> None:
        mx.eval(arr)
        dt_str, bpe = mlx_dtype_to_safetensors(arr.dtype)
        raw = mlx_array_to_bytes(arr)
        fp.write(raw)
        specs.append((name, dt_str, list(arr.shape), len(raw)))

    def emit_linear(fp, store: CheckpointStore, prefix: str, quantize: bool = True, gs_override: int | None = None) -> None:
        if f"{prefix}.bias" in store:
            emit(fp, f"{prefix}.bias", store.get_mlx(f"{prefix}.bias", dtype=mx.bfloat16))
        if not quantize:
            w = _dequantize_or_load_bf16(store, prefix, 8, 64)
            emit(fp, f"{prefix}.weight", w)
            return
        if bits == 8 and f"{prefix}.weight_scale" in store:
            # Exact lossless signed-INT8 -> MLX affine Q8 conversion (preserving original group size!)
            lin = load_linear_from_store(store, prefix, default_bits=8, default_group_size=gs_override or group_size)
            emit(fp, f"{prefix}.weight", lin.weight)
            emit(fp, f"{prefix}.scales", lin.scales)  # type: ignore[arg-type]
            emit(fp, f"{prefix}.biases", lin.biases)  # type: ignore[arg-type]
            return
        w_bf16 = _dequantize_or_load_bf16(store, prefix, 8, gs_override or group_size)
        gs = gs_override or group_size
        wq, sc, bi = mx.quantize(w_bf16, group_size=gs, bits=bits)
        emit(fp, f"{prefix}.weight", wq)
        emit(fp, f"{prefix}.scales", sc.astype(mx.bfloat16))
        emit(fp, f"{prefix}.biases", bi.astype(mx.bfloat16))

    with CheckpointStore(src_dir) as store, raw_tmp.open("wb") as raw_fp:
        t_embs = None
        if "final_layer.scale" in store:
            emit(raw_fp, "final_layer.scale", store.get_mlx("final_layer.scale", dtype=mx.float32))
        else:
            tl1 = load_linear_from_store(store, "timestep_embed.linear1", default_bits=8, default_group_size=64)
            tl2 = load_linear_from_store(store, "timestep_embed.linear2", default_bits=8, default_group_size=64)
            t_embs = [_timestep_embedding(t, tl1, tl2, fp32_silu=False) for t in (0.0, 0.5)]
            mx.eval(*t_embs)
            del tl1, tl2

            fl_mod = load_linear_from_store(store, "final_layer.adaln_modulation.1", default_bits=8, default_group_size=64)
            final_scale = mx.concatenate([1.0 + fl_mod(nn.silu(e)).astype(mx.float32) for e in t_embs], axis=0)
            emit(raw_fp, "final_layer.scale", final_scale)
            del fl_mod

        emit_linear(raw_fp, store, "patch_embed.0", quantize=False)
        emit(raw_fp, "patch_embed.1.weight", store.get_mlx("patch_embed.1.weight", dtype=mx.bfloat16))
        emit_linear(raw_fp, store, "a_embed.0", quantize=False)
        emit(raw_fp, "a_embed.1.weight", store.get_mlx("a_embed.1.weight", dtype=mx.bfloat16))
        emit_linear(raw_fp, store, "final_layer.linear", quantize=False)

        # Copy all upscaler tensors in FP32
        for k in sorted(store.keys()):
            if k.startswith("upscaler."):
                emit(raw_fp, k, store.get_mlx(k, dtype=mx.float32))

        for i in range(num_layers):
            p = f"vidu_blocks.{i}"
            if f"{p}.x_modulation" in store:
                emit(raw_fp, f"{p}.x_modulation", store.get_mlx(f"{p}.x_modulation", dtype=mx.float32))
                emit(raw_fp, f"{p}.a_modulation", store.get_mlx(f"{p}.a_modulation", dtype=mx.float32))
            else:
                assert t_embs is not None
                xm = load_linear_from_store(store, f"{p}.x_adamod.modulate_proj", default_bits=8, default_group_size=64)
                emit(raw_fp, f"{p}.x_modulation", mx.stack([_eval_refiner_adamod(e, xm) for e in t_embs], axis=0))
                del xm
                am = load_linear_from_store(store, f"{p}.a_adamod.modulate_proj", default_bits=8, default_group_size=64)
                emit(raw_fp, f"{p}.a_modulation", _eval_refiner_adamod(t_embs[0], am))
                del am

            for name, gs_o in (
                ("self_attention.x_qkv", 64),
                ("self_attention.x_proj", 64),
                ("self_attention.a_qkv", 64),
                ("self_attention.a_proj", 64),
                ("x_mlp.linear_fc1", 128 if bits == 8 else group_size),
                ("x_mlp.linear_fc2", 64),
                ("a_mlp.linear_fc1", 128 if bits == 8 else group_size),
                ("a_mlp.linear_fc2", 64),
            ):
                emit_linear(raw_fp, store, f"{p}.{name}", quantize=True, gs_override=gs_o)

            for norm_k in (
                "self_attention.q_layernorm.weight", "self_attention.k_layernorm.weight",
                "self_attention.a_q_layernorm.weight", "self_attention.a_k_layernorm.weight",
            ):
                emit(raw_fp, f"{p}.{norm_k}", store.get_mlx(f"{p}.{norm_k}", dtype=mx.bfloat16))
            mx.clear_cache()
            if (i + 1) % 6 == 0 or i == num_layers - 1:
                print(f"[refiner-q{bits}] block {i + 1}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)

    def copy_raw(fp):
        with raw_tmp.open("rb") as src:
            while True:
                chunk = src.read(32 * 1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)

    save_safetensors_stream(
        out_file, specs, copy_raw,
        metadata={"format": "mlx_affine_folded", "bits": str(bits), "group_size": str(group_size)},
    )
    raw_tmp.unlink(missing_ok=True)
    new_cfg = dict(cfg)
    new_cfg["gemm_backend"] = "mlx_affine"
    new_cfg["adaln_folded"] = True
    new_cfg["quantization"] = {"bits": bits, "group_size": group_size, "mode": "affine"}
    (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[refiner-q{bits}] done: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert & compact Vidu-S3 Avatar Mini checkpoints for Apple Silicon MLX")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_vae = sub.add_parser("extract-wan22-encoder")
    p_vae.add_argument("--src", type=Path, required=True)
    p_vae.add_argument("--out", type=Path, required=True)

    p_bb = sub.add_parser("compact-backbone")
    p_bb.add_argument("--src", type=Path, required=True)
    p_bb.add_argument("--out", type=Path, required=True)
    p_bb.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_bb.add_argument("--group-size", type=int, default=64)

    p_rf = sub.add_parser("compact-refiner")
    p_rf.add_argument("--src", type=Path, required=True)
    p_rf.add_argument("--out", type=Path, required=True)
    p_rf.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_rf.add_argument("--group-size", type=int, default=64)

    args = parser.parse_args()
    if args.cmd == "extract-wan22-encoder":
        extract_wan22_encoder(args.src, args.out)
    elif args.cmd == "compact-backbone":
        compact_backbone(args.src, args.out, bits=args.bits, group_size=args.group_size)
    elif args.cmd == "compact-refiner":
        compact_refiner(args.src, args.out, bits=args.bits, group_size=args.group_size)


if __name__ == "__main__":
    main()
