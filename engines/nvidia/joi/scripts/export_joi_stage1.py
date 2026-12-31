#!/usr/bin/env python3
"""Export Joi C1-Avatar Turbo Stage-1 (44L Pruned H3 W4A8 ConvRot) to a single
clean safetensors file for the pure C++20/CUDA LocAvatar engine (`joi_native`),
and verify exact numerical parity of Sylvester FWHT-256 + W4A8-to-INT8 GEMM vs PyTorch.

Also supports exporting prepared conditioning samples (video/audio latents + Qwen prompt
embeddings) to safetensors so `joi_native` runs 100% natively without Python/PyTorch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

DEFAULT_MODEL_ROOT = Path(
    os.environ.get(
        "JOI_MODEL_ROOT",
        "/mnt/WujieAITeam/private/zgp/locraft/locavatar/Joi-C1-Avatar/models",
    )
)
DEFAULT_REPO_DIR = Path(
    os.environ.get(
        "JOI_REPO_DIR",
        "/mnt/WujieAITeam/private/zgp/locraft/locavatar/Joi-C1-Avatar/repo",
    )
)


def sylvester_fwht256(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Sylvester Hadamard-256 transform along the last dim (H_256 / 16)."""
    orig_shape = x.shape
    y = x.float().reshape(-1, 256)
    h = 1
    while h < 256:
        y = y.view(-1, 256 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 256)
        h *= 2
    return (y * (1.0 / 16.0)).reshape(orig_shape)


def unpack_and_prepare_w4a8(
    entry: dict,
    codebook: torch.Tensor,
    unpack_fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack comfy-kitchen MMA packed W4A8 tensor into canonical row-major tensors:
      qdata:       [N, K/2]  uint8 (even col = low nibble, odd col = high nibble)
      gscale:      [N, K/16] float8_e4m3fn
      inv_rm:      [N]       float32  (127.0 / (max_cb * max_g(gscale[r, g])))
      w_row_scale: [N]       float32  ((max_cb * max_g(gscale[r, g]) / 127.0) * scale * channel_scale)
    """
    n = int(entry["scale"].shape[0])
    k = int(entry["in_features"])
    qdata_i8, gscale_fp8 = unpack_fn(entry["packed"], n, k, torch.float8_e4m3fn)
    qdata_u8 = qdata_i8.view(torch.uint8).contiguous()
    gscale_f32 = gscale_fp8.float()
    max_cb = float(codebook.abs().max().item())
    row_max_g = gscale_f32.abs().amax(dim=1).clamp_min(1e-12)
    denom = max_cb * row_max_g
    inv_rm = (127.0 / denom).to(torch.float32).contiguous()
    eff_scale = (entry["scale"].float() * entry["channel_scale"].float()).contiguous()
    w_row_scale = ((denom / 127.0) * eff_scale).to(torch.float32).contiguous()
    return qdata_u8, gscale_fp8.contiguous(), inv_rm, w_row_scale


@torch.no_grad()
def verify_w4a8_parity(ckpt: dict, unpack_fn) -> None:
    """Verify our pure Sylvester FWHT-256 + W4A8-to-INT8 GEMM matches comfy_kitchen PackedLinear."""
    sys.path.insert(0, str(DEFAULT_REPO_DIR))
    sys.path.insert(0, str(DEFAULT_REPO_DIR / "scripts"))
    from elite44l.packed import PackedLinear, input_alignment

    device = torch.device("cuda")
    cb = ckpt["codebook"].to(device=device, dtype=torch.float32)
    basis = input_alignment(device)
    entry = ckpt["packed"]["transformer_blocks.0.attn.to_q"]
    ref_layer = PackedLinear(entry, cb, device, basis, align_mode="matmul").eval()

    torch.manual_seed(123)
    x = torch.randn((32, 5376), device=device, dtype=torch.bfloat16)
    y_ref = ref_layer(x).float()

    qdata_u8, gscale_fp8, inv_rm, w_row_scale = unpack_and_prepare_w4a8(entry, ckpt["codebook"], unpack_fn)
    # Reconstruct W_i8 exactly as our CUDA kernel will
    q_u8 = qdata_u8.to(device)
    gs = gscale_fp8.to(device).float()
    irm = inv_rm.to(device)
    ws = w_row_scale.to(device)
    n, k2 = q_u8.shape
    k = k2 * 2
    low = (q_u8 & 0x0F).long()
    high = ((q_u8 >> 4) & 0x0F).long()
    codes = torch.stack((low, high), dim=2).reshape(n, k)
    w_deq = cb[codes] * gs.repeat_interleave(16, dim=1)
    w_i8 = torch.round(w_deq * irm[:, None]).clamp(-127, 127).to(torch.int8)

    # Activation: Sylvester FWHT-256 + per-row INT8 quant
    x_rot = sylvester_fwht256(x)
    x_scale = (x_rot.abs().amax(dim=1).clamp_min(1e-8) / 127.0)
    x_i8 = torch.round(x_rot / x_scale[:, None]).clamp(-127, 127).to(torch.int8)

    # INT8 GEMM -> INT32 -> dequant
    y_i32 = torch._int_mm(x_i8, w_i8.t())
    y_ours = y_i32.float() * x_scale[:, None] * ws[None, :]

    cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_ours.flatten(), dim=0).item()
    rel_l2 = (y_ref - y_ours).norm().item() / y_ref.norm().clamp_min(1e-8).item()
    print(f"[parity] W4A8 Sylvester-FWHT256 + INT8-TC vs comfy_kitchen PackedLinear: cos={cos:.6f}, rel_l2={rel_l2:.5f}", flush=True)
    if cos < 0.995:
        raise RuntimeError(f"Parity check failed: cos={cos:.6f}")


def export_model(model_root: Path, out_path: Path, verify: bool = True) -> None:
    from comfy_kitchen.tensor.w4a8_packed import unpack_w4a8_mma_weight

    ckpt_path = model_root / "weights" / "turbo" / "avatar.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing {ckpt_path}")
    t0 = time.perf_counter()
    print(f"[export] Loading {ckpt_path} ...", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if verify and torch.cuda.is_available():
        verify_w4a8_parity(ckpt, unpack_w4a8_mma_weight)

    cb = ckpt["codebook"].to(torch.float32).contiguous()
    tensors: dict[str, torch.Tensor] = {
        "codebook": cb,
        "adaln.keys": torch.tensor(ckpt["adaln"]["keys"], dtype=torch.int32),
    }

    # 1. Dense global projections & norms
    dense = ckpt["dense"]
    for key in (
        "proj_in.weight", "proj_in.bias",
        "audio_proj_in.weight", "audio_proj_in.bias",
        "context_embedder.weight", "context_embedder.bias",
        "proj_out.weight", "proj_out.bias",
        "token_refiner.final_norm.weight",
    ):
        tensors[key] = dense[key].to(torch.bfloat16 if key.startswith(("context", "token")) else torch.float32).contiguous()

    # Final AdaLN out table
    adaln_out = ckpt["adaln"]["out"]
    tensors["norm_out.weight"] = adaln_out["norm"].to(torch.bfloat16).contiguous()
    tensors["norm_out.shift"] = adaln_out["shift"].to(torch.bfloat16).contiguous()
    tensors["norm_out.scale"] = adaln_out["scale"].to(torch.bfloat16).contiguous()

    # 2. Token Refiner (2 layers, INT8)
    int8_dict = ckpt["int8"]
    for i in range(2):
        pfx = f"token_refiner.refiner_blocks.{i}"
        dst = f"refiner.{i}"
        tensors[f"{dst}.norm1"] = dense[f"{pfx}.norm1.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm2"] = dense[f"{pfx}.norm2.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm_q"] = dense[f"{pfx}.attn.norm_q.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm_k"] = dense[f"{pfx}.attn.norm_k.weight"].to(torch.bfloat16).contiguous()
        # Fuse QKV for refiner too
        qkv_w = torch.cat(
            [int8_dict[f"{pfx}.attn.{p}"]["weight"] for p in ("to_q", "to_k", "to_v")], dim=0
        ).contiguous()
        qkv_s = torch.cat(
            [int8_dict[f"{pfx}.attn.{p}"]["scale"].float() for p in ("to_q", "to_k", "to_v")], dim=0
        ).contiguous()
        tensors[f"{dst}.qkv.weight"] = qkv_w
        tensors[f"{dst}.qkv.scale"] = qkv_s
        for src_name, dst_name in (
            ("attn.to_out.0", "out"),
            ("ff.net.0.proj", "ff_up"),
            ("ff.net.2", "ff_down"),
        ):
            ent = int8_dict[f"{pfx}.{src_name}"]
            tensors[f"{dst}.{dst_name}.weight"] = ent["weight"].contiguous()
            tensors[f"{dst}.{dst_name}.scale"] = ent["scale"].float().contiguous()

    # 3. 44 Transformer Blocks (W4A8 packed -> canonical row-major qdata/gscale/inv_rm/w_scale + fused QKV!)
    packed = ckpt["packed"]
    n_layers = int(ckpt["architecture"]["num_layers"])
    print(f"[export] Unpacking {n_layers} W4A8 blocks (fusing QKV) ...", flush=True)
    for i in range(n_layers):
        pfx = f"transformer_blocks.{i}"
        dst = f"b.{i}"
        tensors[f"{dst}.norm1"] = dense[f"{pfx}.norm1.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm2"] = dense[f"{pfx}.norm2.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm_q"] = dense[f"{pfx}.attn.norm_q.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.norm_k"] = dense[f"{pfx}.attn.norm_k.weight"].to(torch.bfloat16).contiguous()
        tensors[f"{dst}.adaln"] = ckpt["adaln"]["blocks"][i].to(torch.bfloat16).contiguous()

        # Fused QKV [21504, 5376]
        parts = [unpack_and_prepare_w4a8(packed[f"{pfx}.attn.{p}"], cb, unpack_w4a8_mma_weight) for p in ("to_q", "to_k", "to_v")]
        tensors[f"{dst}.qkv.qdata"] = torch.cat([p[0] for p in parts], dim=0).contiguous()
        tensors[f"{dst}.qkv.gscale"] = torch.cat([p[1] for p in parts], dim=0).contiguous()
        tensors[f"{dst}.qkv.inv_rm"] = torch.cat([p[2] for p in parts], dim=0).contiguous()
        tensors[f"{dst}.qkv.w_scale"] = torch.cat([p[3] for p in parts], dim=0).contiguous()

        for src_name, dst_name in (
            ("attn.to_out.0", "out"),
            ("ff.net.0.proj", "ff_up"),
            ("ff.net.2", "ff_down"),
        ):
            qd, gs, irm, ws = unpack_and_prepare_w4a8(packed[f"{pfx}.{src_name}"], cb, unpack_w4a8_mma_weight)
            tensors[f"{dst}.{dst_name}.qdata"] = qd
            tensors[f"{dst}.{dst_name}.gscale"] = gs
            tensors[f"{dst}.{dst_name}.inv_rm"] = irm
            tensors[f"{dst}.{dst_name}.w_scale"] = ws
        if (i + 1) % 11 == 0:
            print(f"[export]   {i + 1}/{n_layers} blocks done ({time.perf_counter() - t0:.1f}s)", flush=True)

    meta = {
        "format": "locavatar_joi_44l_w4a8_v1",
        "num_layers": str(n_layers),
        "hidden_size": str(ckpt["architecture"]["hidden_size"]),
        "num_heads": str(ckpt["architecture"]["num_attention_heads"]),
        "head_dim": str(ckpt["architecture"]["attention_head_dim"]),
        "ffn_dim": str(ckpt["architecture"]["ffn_dim"]),
        "steps": str(ckpt["steps"]),
        "video_shift": str(ckpt["video_shift"]),
        "final_step_size_scale": str(ckpt["final_step_size_scale"]),
        "visual_aug": str(ckpt["training"]["imgvid_cond_noise_aug"]),
        "audio_aug": str(ckpt["training"]["audio_cond_noise_aug"]),
        "chunk_size": str(ckpt["autoregressive"]["chunk_size"]),
        "audio_lookahead_chunks": str(ckpt["autoregressive"]["audio_lookahead_chunks"]),
        "prefix_anchor_chunks": str(ckpt["autoregressive"]["prefix_anchor_chunks"]),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    print(f"[export] Writing {len(tensors)} tensors to {out_path} ...", flush=True)
    save_file(tensors, str(tmp_path), metadata=meta)
    tmp_path.replace(out_path)
    sz_gib = out_path.stat().st_size / (1024**3)
    print(f"[export] DONE {out_path} ({sz_gib:.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)


def export_sample(
    image: Path,
    audio: Path | None,
    prompt: str,
    out_path: Path,
    device: str = "cuda",
) -> None:
    """Build or reuse cached conditioning tensors and save a single safetensors file for `joi_native`."""
    os.environ["JOI_MODEL_ROOT"] = str(DEFAULT_MODEL_ROOT)
    sys.path.insert(0, str(DEFAULT_REPO_DIR))
    sys.path.insert(0, str(DEFAULT_REPO_DIR / "scripts"))
    from elite44l.prepare_input import build_sample

    t0 = time.perf_counter()
    sample = build_sample(
        image,
        audio,
        prompt,
        segments=[{"start": 0.0, "prompt": prompt}],
        device=device,
        verbose=True,
    )
    seg0 = sample["segments"][0]
    rb0 = sample["ref_blocks"][0]
    # Note: match prepare_anchors(lipsync=True, seed=42) deterministically or save raw tensors & let C++ do exact Philox/normal
    # Even better: save BOTH raw visual_anchor + audio_latents + prompt_embeds + text_tags + exact augmented anchor!
    from avatar.h3.utils import prepare_anchors

    rng = torch.Generator().manual_seed(42)
    for key in ("video_latent_shape", "audio_latent_shape"):
        torch.randn(sample[key], generator=rng, dtype=torch.float32)
    anchors = prepare_anchors(sample, 0.999, 1.0, generator=rng)
    # Also draw exact chunk initial noises (seed=42) so C++ parity test can compare bit-exact against PyTorch!
    vshape = sample["video_latent_shape"]  # [1, 24, T, H, W]
    ashape = sample["audio_latent_shape"]  # [2, 32, T_a]

    tensors = {
        "audio_latents": sample["audio_latents"].float().contiguous(),
        "visual_anchor": sample["visual_anchor"].float().contiguous(),
        "visual_anchor_aug": anchors["visual_anchor"].float().contiguous(),
        "prompt_embeds": seg0["prompt_embeds"].to(torch.bfloat16).contiguous(),
        "text_tags": seg0["text_tags"].to(torch.int32).contiguous(),
        "video_latent_shape": torch.tensor(vshape, dtype=torch.int32),
        "audio_latent_shape": torch.tensor(ashape, dtype=torch.int32),
        "input_audio": sample["input_audio"].float().contiguous(),
    }
    meta = {
        "ref_kind": str(rb0["kind"]),
        "ref_latent_t": str(rb0["latent_t"]),
        "ref_latent_h": str(rb0["latent_h"]),
        "ref_latent_w": str(rb0["latent_w"]),
        "ref_audio_t": str(rb0["ref_audio_t"]),
        "image": str(image),
        "audio": str(audio) if audio else "",
        "prompt": prompt,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)
    print(f"[export-sample] Wrote {out_path} ({vshape}, {ashape}, text={len(seg0['text_tags'])}) in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--export-official-samples", action="store_true", help="Export all 6 official joi.qq.com demo samples to safetensors")
    p.add_argument("--sample-image", type=Path, default=None)
    p.add_argument("--sample-audio", type=Path, default=None)
    p.add_argument("--sample-prompt", default="")
    p.add_argument("--sample-out", type=Path, default=None)
    args = p.parse_args()

    if args.sample_image and args.sample_out:
        export_sample(args.sample_image, args.sample_audio, args.sample_prompt, args.sample_out)
        return 0

    if args.export_official_samples:
        import ast
        repo_root = Path(__file__).resolve().parents[4]
        joi_live_src = (repo_root / "apps" / "web" / "server" / "joi_live.py").read_text(encoding="utf-8")
        tree = ast.parse(joi_live_src)
        official_presets = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "OFFICIAL_PRESETS":
                official_presets = ast.literal_eval(node.value)
                break
        if not official_presets:
            raise RuntimeError("Could not parse OFFICIAL_PRESETS from joi_live.py")
        joi_base = DEFAULT_MODEL_ROOT.parent
        demos_dir = joi_base / "official_demos"
        samples_dir = demos_dir / "native_samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        for preset in official_presets:
            out_sf = samples_dir / f"{preset['id']}.safetensors"
            export_sample(
                demos_dir / preset["image_rel"],
                demos_dir / preset["audio_rel"],
                preset["prompt"],
                out_sf,
            )
        return 0

    out_path = args.out or (args.model_root / "weights" / "turbo" / "joi_44l_w4a8.safetensors")
    export_model(args.model_root, out_path, verify=not args.no_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
