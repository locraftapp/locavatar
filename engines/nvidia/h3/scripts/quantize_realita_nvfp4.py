#!/usr/bin/env python3
"""Offline LoRA merger + NVFP4 (FP4 E2M1 block-16 + FP8 E4M3 scales) ConvRot-256 quantizer.

Produces a single self-contained safetensors checkpoint (~10.5 GiB for MiniMax-H3 /
SenseNova-Realita) with optional Pi-H3 1.5 DWD LoRA folded directly into ConvRot-256
weights and DWD pixel-head weights embedded.
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

try:
    from safetensors import safe_open as _st_safe_open
except ImportError:
    _st_safe_open = None


def safe_open(path: str, framework: str = "pt", device: str = "cpu"):
    if _st_safe_open is not None:
        return _st_safe_open(path, framework=framework, device=device)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quantize_realita_svdquant_nvfp4 import MmapSafetensors
    return MmapSafetensors(Path(path))


def build_h256(device: torch.device) -> torch.Tensor:
    """Build exact ConvRot-256 symmetric orthogonal matrix (radix-4 H4^{otimes 4} / 16)."""
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h * (1.0 / 16.0)


def float32_to_fp8_e4m3_u8_and_val(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode positive float32 tensor in [0, 448] to IEEE FP8 E4M3FN uint8 + exact decoded float32."""
    # Exact software encoder for PyTorch < 2.1 (no torch.float8_e4m3fn).
    # Positive FP8 E4M3FN has 126 distinct finite values (codes 0x00..0x7E, bias=7).
    codes = torch.arange(0, 0x7F, device=x.device, dtype=torch.int32)
    exp = (codes >> 3) & 0xF
    mant = codes & 0x7
    lut = torch.where(
        exp == 0,
        mant.float() * (2.0 ** -9),
        (1.0 + mant.float() / 8.0) * torch.pow(2.0, (exp - 7).float()),
    )  # monotonic increasing [0.0 .. 448.0]
    xc = x.clamp(min=0.0, max=448.0)
    # Use searchsorted on the 127-entry monotonic LUT for O(log 127) exact rounding-to-nearest.
    idx_hi = torch.searchsorted(lut, xc).clamp(max=126)
    idx_lo = (idx_hi - 1).clamp(min=0)
    v_lo = lut[idx_lo]
    v_hi = lut[idx_hi]
    pick_hi = (xc - v_lo) > (v_hi - xc)
    idx = torch.where(pick_hi, idx_hi, idx_lo)
    return idx.to(torch.uint8), lut[idx]


def quantize_nvfp4_block16(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Quantize [N, K] float32 matrix on GPU to NVFP4 E2M1 block-16 + FP8 E4M3 block scales."""
    N, K = w.shape
    assert K % 16 == 0
    wg = w.view(N, K // 16, 16)
    gmax = float(wg.abs().amax().item())
    scale_2 = max(gmax / (6.0 * 448.0), 1e-12)
    local_raw = (wg.abs().amax(dim=-1) / (6.0 * scale_2)).clamp(min=1e-6, max=448.0)
    scale_u8, scale_fp8_val = float32_to_fp8_e4m3_u8_and_val(local_raw)
    eff_s = (scale_fp8_val * scale_2).clamp(min=1e-12).unsqueeze(-1)  # [N, K/16, 1]

    scaled = wg / eff_s
    sign = (scaled < 0).to(torch.uint8) << 3
    a = scaled.abs()
    # Midpoints of E2M1 magnitudes [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    mag = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    nib = (sign | mag).view(N, K // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()

    # Measure reconstruction relative error on this matrix
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    rec_mag = lut[mag.long()]
    rec = torch.where(sign != 0, -rec_mag, rec_mag) * eff_s
    rel_err = float((wg - rec).norm().item() / max(wg.norm().item(), 1e-12))

    return (
        packed.cpu().numpy(),
        scale_u8.cpu().numpy(),
        np.array([scale_2], dtype=np.float32),
        rel_err,
    )


def map_adapter_replacement_name(name: str) -> str:
    base = name
    if base.startswith("transformer_blocks."):
        base = "blocks." + base[len("transformer_blocks.") :]
    if base.startswith("norm_out.linear."):
        base = "final_layer.adaln_proj.linear." + base[len("norm_out.linear.") :]
    elif base.startswith("norm_out.norm."):
        base = "final_layer.norm." + base[len("norm_out.norm.") :]
    elif base.startswith("audio_proj_out."):
        base = "final_layer.audio_out." + base[len("audio_proj_out.") :]
    elif base.startswith("proj_out."):
        base = "final_layer.video_out." + base[len("proj_out.") :]
    return base


TORCH_TO_ST_DTYPE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int32: "I32",
    torch.int64: "I64",
}


def tensor_to_raw_bytes(t: torch.Tensor) -> tuple[bytes, str, list[int]]:
    t = t.detach().cpu().contiguous()
    dt = TORCH_TO_ST_DTYPE[t.dtype]
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    return raw, dt, list(t.shape)


def write_streaming_safetensors(out_path: Path, records: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]):
    header = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, raw in records:
        if name in header:
            raise ValueError(f"Duplicate tensor name in safetensors output: {name}")
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in records:
            f.write(raw)
    tmp.replace(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dit", type=Path, required=True)
    ap.add_argument("--merge-adapter", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H256 = build_h256(device)

    # Index adapter LoRAs, full replacements, and DWD head tensors
    lora_map: dict[str, tuple[str, str, str | None]] = {}
    replace_map: dict[str, str] = {}
    dwd_keys: list[str] = []
    adapter_ctx = safe_open(str(args.merge_adapter), framework="pt", device="cpu") if args.merge_adapter else None
    if adapter_ctx is not None:
        all_akeys = set(adapter_ctx.keys())
        consumed = set()
        for k in sorted(all_akeys):
            if k.endswith(".lora_A.weight"):
                mod = k[: -len(".lora_A.weight")]
                base = mod
                if base.startswith("diffusion_model."):
                    base = base[len("diffusion_model.") :]
                if base.startswith("transformer."):
                    base = base[len("transformer.") :]
                if base.startswith("transformer_blocks."):
                    base = "blocks." + base[len("transformer_blocks.") :]
                swap_swiglu = False
                if base.endswith(".attn.to_out.0"):
                    base = base[: -len(".attn.to_out.0")] + ".attn.out_proj"
                elif base.endswith(".ff.net.0.proj"):
                    base = base[: -len(".ff.net.0.proj")] + ".mlp.fc1"
                    swap_swiglu = True
                elif base.endswith(".ff.net.2"):
                    base = base[: -len(".ff.net.2")] + ".mlp.fc2"
                up = mod + ".lora_B.weight"
                alpha = mod + ".alpha" if (mod + ".alpha") in all_akeys else None
                lora_map[base] = (k, up, alpha, swap_swiglu)
                consumed.add(k)
                consumed.add(up)
                if alpha:
                    consumed.add(alpha)
        for k in sorted(all_akeys):
            if k in consumed:
                continue
            if k.startswith("dwd_"):
                dwd_keys.append(k)
                consumed.add(k)
                continue
            mapped = map_adapter_replacement_name(k)
            replace_map[mapped] = k
            consumed.add(k)
        print(f"Adapter indexed: {len(lora_map)} LoRAs, {len(replace_map)} replacements, {len(dwd_keys)} DWD tensors", flush=True)

    nvfp4_meta_bytes = json.dumps(
        {"format": "nvfp4", "convrot": True, "convrot_groupsize": 256, "quant_groupsize": 16},
        separators=(",", ":"),
    ).encode("utf-8")

    records: list[tuple[str, str, list[int], bytes]] = []
    skipped = set()
    rel_errs = []
    verified_lora_fold = False

    with safe_open(str(args.dit), framework="pt", device="cpu") as dit:
        dit_keys = sorted(dit.keys())
        dit_key_set = set(dit_keys)

        def is_quant_target(name: str) -> bool:
            if not name.startswith("blocks.") or not name.endswith(".weight"):
                return False
            return any(
                name.endswith(s)
                for s in (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight", ".mlp.fc2.weight")
            )

        # Pre-populate skipped metadata keys before iterating alphabetically so
        # `*.comfy_quant` (which sorts before `*.weight`) is never emitted twice.
        for k in dit_keys:
            if is_quant_target(k):
                prefix = k[: -len(".weight")]
                skipped.add(prefix + ".weight_scale")
                skipped.add(prefix + ".comfy_quant")

        for k in dit_keys:
            if k in skipped:
                continue
            if is_quant_target(k):
                prefix = k[: -len(".weight")]
                skipped.add(prefix + ".weight_scale")
                skipped.add(prefix + ".comfy_quant")

                # 1. Load base (or adapter full-matrix replacement) INT8 ConvRot weight -> FP32 on GPU
                if k in replace_map and adapter_ctx is not None:
                    src = adapter_ctx
                    rk = replace_map[k]
                    rpref = rk[: -len(".weight")]
                    w_i8 = src.get_tensor(rk).to(device)
                    ws = src.get_tensor(rpref + ".weight_scale").to(device, torch.float32).view(-1, 1)
                else:
                    w_i8 = dit.get_tensor(k).to(device)
                    ws = dit.get_tensor(prefix + ".weight_scale").to(device, torch.float32).view(-1, 1)
                w = w_i8.float() * ws
                del w_i8, ws

                # 2. Fold LoRA delta into ConvRot-256 weight space: W_merged = W_rot + s * B @ (A @ H256)
                if prefix in lora_map and adapter_ctx is not None:
                    down_k, up_k, alpha_k, swap_swiglu = lora_map[prefix]
                    A = adapter_ctx.get_tensor(down_k).to(device, torch.float32)  # [r, K]
                    B = adapter_ctx.get_tensor(up_k).to(device, torch.float32)    # [N, r]
                    if swap_swiglu:
                        half = B.shape[0] // 2
                        B = torch.cat([B[half:], B[:half]], dim=0)
                    r, K = A.shape
                    alpha = float(adapter_ctx.get_tensor(alpha_k).float().item()) if alpha_k else float(r)
                    scale = args.strength * (alpha / r)
                    A_rot = (A.view(r, K // 256, 256) @ H256).reshape(r, K)
                    if not verified_lora_fold:
                        x_chk = torch.randn(16, K, device=device)
                        x_rot = (x_chk.view(16, K // 256, 256) @ H256).reshape(16, K)
                        y_sep = x_rot @ w.T + scale * ((x_chk @ A.T) @ B.T)
                        y_fld = x_rot @ (w + scale * (B @ A_rot)).T
                        chk_err = float((y_sep - y_fld).norm().item() / y_sep.norm().item())
                        assert chk_err < 1e-4, f"ConvRot LoRA fold mismatch: {chk_err}"
                        print(f"Verified ConvRot-256 LoRA fold equivalence on {prefix}: rel_err={chk_err:.2e}", flush=True)
                        verified_lora_fold = True
                    w = w + scale * (B @ A_rot)
                    del A, B, A_rot

                # 3. Quantize merged ConvRot-256 weight to NVFP4 block-16
                packed, bscales, scale2, rel = quantize_nvfp4_block16(w)
                del w
                rel_errs.append(rel)
                records.append((k, "U8", list(packed.shape), packed.tobytes()))
                records.append((prefix + ".weight_scale", "F8_E4M3", list(bscales.shape), bscales.tobytes()))
                records.append((prefix + ".weight_scale_2", "F32", [1], scale2.tobytes()))
                records.append((prefix + ".comfy_quant", "U8", [len(nvfp4_meta_bytes)], nvfp4_meta_bytes))
                if len(rel_errs) % 40 == 0 or len(rel_errs) == 200:
                    print(f"  quantized {len(rel_errs)}/200 projections (mean rel_err={np.mean(rel_errs):.4%})", flush=True)
                continue

            # Non-quantized tensor (replace from adapter if present)
            if k in replace_map and adapter_ctx is not None:
                t = adapter_ctx.get_tensor(replace_map[k])
            else:
                t = dit.get_tensor(k)
            raw, dt, shape = tensor_to_raw_bytes(t)
            records.append((k, dt, shape, raw))

        # Embed DWD pixel head tensors verbatim
        if adapter_ctx is not None and dwd_keys:
            for dk in dwd_keys:
                t = adapter_ctx.get_tensor(dk)
                raw, dt, shape = tensor_to_raw_bytes(t)
                records.append((dk, dt, shape, raw))

    meta = {
        "format": "locraft-h3-nvfp4-convrot",
        "source_dit": str(args.dit.name),
        "merged_adapter": str(args.merge_adapter.name) if args.merge_adapter else "none",
        "quantized_projections": str(len(rel_errs)),
        "mean_rel_err": f"{float(np.mean(rel_errs)):.6f}",
    }
    print(f"Writing {len(records)} tensors to {args.output}...", flush=True)
    write_streaming_safetensors(args.output, records, meta)
    size_gib = args.output.stat().st_size / (1024 ** 3)
    print(f"Done in {time.monotonic() - t0:.1f}s -> {args.output} ({size_gib:.2f} GiB, mean_rel_err={np.mean(rel_errs):.4%})", flush=True)


if __name__ == "__main__":
    main()
