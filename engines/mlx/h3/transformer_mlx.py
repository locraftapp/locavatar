"""Pure-MLX SenseNova-Realita-V1.0 (MiniMax H3) 50-block Causal KV-Cache Streaming DiT.

Architecture (matching `engines/nvidia/h3/src/models/h3_transformer.cpp`):
- Single-stream 50-block DiT (`hidden=5376`, `56 heads x 128 head_dim = 7168`, FFN `14336` SwiGLU gate-first).
- Rank-8 AdaLN (`adaln_t_table [1025, 8]` linear interpolation -> `adaln_proj.linear [96768, 8]` = 3 modalities x 6 vectors x 5376).
- 2-block `token_refiner` (`condition_proj` 5120 -> 5376 + 2 blocks + `final_norm`).
- 3D MRoPE rotating 96 of 128 head dims via `rope.inv_freq [16]`, leaving 32 untouched.
- Per-head Q/K RMSNorm (`eps=1e-5`), `mx.fast.scaled_dot_product_attention`.
- 17-frame causal KV-cache streaming (`prefill_kv`, `forward_chunk_kv`) with BF16 GPU KV cache!
- In MLX affine Q4 (g64), the entire 50-block model is ~10.9 GB and stays 100% resident on 24 GB Apple Silicon!
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import AlignedSafetensorsFile


class _H3Linear:
    __slots__ = ("kind", "weight", "scales", "biases", "bias", "group_size", "bits")

    def __init__(
        self,
        kind: str,
        weight: mx.array,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bias: mx.array | None = None,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        self.kind = kind
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bias = bias
        self.group_size = group_size
        self.bits = bits

    def __call__(self, x: mx.array) -> mx.array:
        if self.kind == "qmm":
            y = mx.quantized_matmul(
                x, self.weight, self.scales, self.biases,
                transpose=True, group_size=self.group_size, bits=self.bits,
            )
        else:
            y = x.astype(self.weight.dtype) @ self.weight.T
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y


def _load_h3_linear(sf: AlignedSafetensorsFile, prefix: str, bits: int = 4, group_size: int = 64, dtype=mx.bfloat16) -> _H3Linear:
    bias = sf.get_mlx(f"{prefix}.bias", dtype=dtype) if f"{prefix}.bias" in sf else None
    if f"{prefix}.scales" in sf:
        w = sf.get_mlx(f"{prefix}.weight")
        s = sf.get_mlx(f"{prefix}.scales", dtype=dtype)
        b = sf.get_mlx(f"{prefix}.biases", dtype=dtype)
        k_groups = s.shape[1]
        in_u32 = w.shape[1]
        det_bits = bits
        if (in_u32 * 8) % k_groups == 0 and (in_u32 * 8) // k_groups in (32, 64, 128) and bits == 4:
            det_bits = 4
        elif (in_u32 * 4) % k_groups == 0 and (in_u32 * 4) // k_groups in (32, 64, 128):
            det_bits = 8
        elif (in_u32 * 8) % k_groups == 0 and (in_u32 * 8) // k_groups in (32, 64, 128):
            det_bits = 4
        gs = (in_u32 * (32 // det_bits)) // k_groups
        return _H3Linear("qmm", w, s, b, bias, group_size=gs, bits=det_bits)
    w = sf.get_mlx(f"{prefix}.weight", dtype=dtype)
    return _H3Linear("dense", w, bias=bias)


@dataclass
class H3KVEntry:
    # Unquantized (kv_bits=16): key/value are [56, L, 128] bf16, scales/biases are None.
    # Quantized (kv_bits in (4, 8)): key/value are packed uint32, k_scales/k_biases/v_scales/v_biases are bf16.
    key: mx.array
    value: mx.array
    roped: bool = False
    kv_bits: int = 16
    k_scales: mx.array | None = None
    k_biases: mx.array | None = None
    v_scales: mx.array | None = None
    v_biases: mx.array | None = None


def _pack_kv_entry(k_bf16: mx.array, v_bf16: mx.array, roped: bool, kv_bits: int) -> H3KVEntry:
    if kv_bits in (4, 8):
        kw, ks, kb = mx.quantize(k_bf16, group_size=64, bits=kv_bits)
        vw, vs, vb = mx.quantize(v_bf16, group_size=64, bits=kv_bits)
        return H3KVEntry(kw, vw, roped=roped, kv_bits=kv_bits, k_scales=ks, k_biases=kb, v_scales=vs, v_biases=vb)
    return H3KVEntry(k_bf16, v_bf16, roped=roped, kv_bits=16)


def _unpack_kv_entry(ent: H3KVEntry) -> tuple[mx.array, mx.array]:
    if ent.kv_bits in (4, 8):
        k = mx.dequantize(ent.key, ent.k_scales, ent.k_biases, group_size=64, bits=ent.kv_bits).astype(mx.bfloat16)
        v = mx.dequantize(ent.value, ent.v_scales, ent.v_biases, group_size=64, bits=ent.kv_bits).astype(mx.bfloat16)
        return k, v
    return ent.key, ent.value


def _eval_kv_entry(ent: H3KVEntry) -> list[mx.array]:
    if ent.kv_bits in (4, 8):
        return [ent.key, ent.k_scales, ent.k_biases, ent.value, ent.v_scales, ent.v_biases]  # type: ignore[list-item]
    return [ent.key, ent.value]


class H3KVCacheMLX:
    def __init__(self, num_blocks: int = 50, kv_bits: int = 8) -> None:
        self.kv_bits = kv_bits
        self.blocks: list[dict[str, H3KVEntry]] = [{} for _ in range(num_blocks)]

    def clear(self) -> None:
        for b in self.blocks:
            b.clear()

    def erase_entry(self, key: str) -> None:
        for b in self.blocks:
            b.pop(key, None)

    def has_entry(self, key: str) -> bool:
        return key in self.blocks[0]

    def keep_audio_slice(self, src_key: str, dst_key: str, video_rows: int, audio_rows: int) -> None:
        # Must materialize a fresh copy of the audio slice so the giant parent video+audio buffer is freed!
        eval_list: list[mx.array] = []
        for b in self.blocks:
            ent = b.pop(src_key, None)
            if ent is not None:
                k_full, v_full = _unpack_kv_entry(ent)
                # Force contiguous copy via add(0) before packing so MLX doesn't keep a view into k_full
                k_a = k_full[:, video_rows : video_rows + audio_rows, :] + mx.array(0, dtype=mx.bfloat16)
                v_a = v_full[:, video_rows : video_rows + audio_rows, :] + mx.array(0, dtype=mx.bfloat16)
                new_ent = _pack_kv_entry(k_a, v_a, roped=ent.roped, kv_bits=self.kv_bits)
                b[dst_key] = new_ent
                eval_list.extend(_eval_kv_entry(new_ent))
        if eval_list:
            mx.eval(*eval_list)


    def merge_entries(self, src_keys: list[str], dst_key: str, erase_sources: bool = True) -> None:
        """Merge pre-roped static prefix entries into one contiguous quantized entry to cut per-layer concat/dequant."""
        eval_list: list[mx.array] = []
        for b in self.blocks:
            k_parts = []
            v_parts = []
            for sk in src_keys:
                ent = b.pop(sk, None) if erase_sources else b.get(sk)
                if ent is not None:
                    ek, ev = _unpack_kv_entry(ent)
                    k_parts.append(ek)
                    v_parts.append(ev)
            if k_parts:
                k_cat = mx.concatenate(k_parts, axis=1) if len(k_parts) > 1 else k_parts[0]
                v_cat = mx.concatenate(v_parts, axis=1) if len(v_parts) > 1 else v_parts[0]
                new_ent = _pack_kv_entry(k_cat, v_cat, roped=True, kv_bits=self.kv_bits)
                b[dst_key] = new_ent
                eval_list.extend(_eval_kv_entry(new_ent))
        if eval_list:
            mx.eval(*eval_list)


@mx.compile
def _apply_h3_rope_3d(x_hnd: mx.array, pos_n3: mx.array, inv_16: mx.array) -> mx.array:
    """Apply H3 3D MRoPE to `[56, N, 128]` (rotates first 96 dims = 2*48, leaves 32 untouched)."""
    ang = (pos_n3[:, :, None] * inv_16[None, None, :]).reshape(pos_n3.shape[0], 48)
    c = mx.cos(ang)[None, :, :]  # [1, N, 48]
    s = mx.sin(ang)[None, :, :]
    xf = x_hnd.astype(mx.float32)
    x0 = xf[..., :48]
    x1 = xf[..., 48:96]
    r0 = x0 * c - x1 * s
    r1 = x1 * c + x0 * s
    return mx.concatenate([r0.astype(x_hnd.dtype), r1.astype(x_hnd.dtype), x_hnd[..., 96:]], axis=-1)


@mx.compile
def _h3_adaln_norm(x: mx.array, norm_w: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    h = mx.fast.rms_norm(x, norm_w, 1e-6).astype(mx.float32)
    return (h * (1.0 + scale) + shift).astype(x.dtype)


@mx.compile
def _h3_gated_res(x: mx.array, branch: mx.array, gate: mx.array) -> mx.array:
    return (x.astype(mx.float32) + branch.astype(mx.float32) * gate).astype(x.dtype)


@mx.compile
def _h3_swiglu_act(ff: mx.array) -> mx.array:
    gate = ff[:, :14336].astype(mx.float32)
    up = ff[:, 14336:].astype(mx.float32)
    return (nn.silu(gate) * up).astype(ff.dtype)


@mx.compile
def _h3_qk_split_norm(qkv: mx.array, q_norm: mx.array, k_norm: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    lq = qkv.shape[0]
    q = mx.fast.rms_norm(qkv[:, :7168].reshape(lq, 56, 128), q_norm, 1e-5).transpose(1, 0, 2)
    k = mx.fast.rms_norm(qkv[:, 7168:14336].reshape(lq, 56, 128), k_norm, 1e-5).transpose(1, 0, 2)
    v = qkv[:, 14336:].reshape(lq, 56, 128).transpose(1, 0, 2)
    return q, k, v


def _load_h3_linear_from_dict(
    weights: dict[str, mx.array], prefix: str, bits: int = 4, group_size: int = 64, dtype=mx.bfloat16
) -> _H3Linear:
    bias = weights[f"{prefix}.bias"].astype(dtype) if f"{prefix}.bias" in weights else None
    if f"{prefix}.scales" in weights:
        w = weights[f"{prefix}.weight"]
        s = weights[f"{prefix}.scales"].astype(dtype)
        b = weights[f"{prefix}.biases"].astype(dtype)
        k_groups = s.shape[1]
        in_u32 = w.shape[1]
        det_bits = bits
        if (in_u32 * 8) % k_groups == 0 and (in_u32 * 8) // k_groups in (32, 64, 128) and bits == 4:
            det_bits = 4
        elif (in_u32 * 4) % k_groups == 0 and (in_u32 * 4) // k_groups in (32, 64, 128):
            det_bits = 8
        elif (in_u32 * 8) % k_groups == 0 and (in_u32 * 8) // k_groups in (32, 64, 128):
            det_bits = 4
        gs = (in_u32 * (32 // det_bits)) // k_groups
        return _H3Linear("qmm", w, s, b, bias, group_size=gs, bits=det_bits)
    w = weights[f"{prefix}.weight"].astype(dtype)
    return _H3Linear("dense", w, bias=bias)


class _H3Block:
    __slots__ = ("norm1", "norm2", "q_norm", "k_norm", "qkv", "out_proj", "fc1", "fc2", "adaln_w", "adaln_b")

    def __init__(self, weights: dict[str, mx.array], idx: int, bits: int, group_size: int) -> None:
        p = f"blocks.{idx}"
        self.norm1 = weights[f"{p}.norm1.weight"].astype(mx.bfloat16)
        self.norm2 = weights[f"{p}.norm2.weight"].astype(mx.bfloat16)
        self.q_norm = weights[f"{p}.attn.q_norm.weight"].astype(mx.bfloat16)
        self.k_norm = weights[f"{p}.attn.k_norm.weight"].astype(mx.bfloat16)
        self.qkv = _load_h3_linear_from_dict(weights, f"{p}.attn.qkv_proj", bits=bits, group_size=group_size)
        self.out_proj = _load_h3_linear_from_dict(weights, f"{p}.attn.out_proj", bits=bits, group_size=group_size)
        self.fc1 = _load_h3_linear_from_dict(weights, f"{p}.mlp.fc1", bits=bits, group_size=group_size)
        self.fc2 = _load_h3_linear_from_dict(weights, f"{p}.mlp.fc2", bits=bits, group_size=group_size)
        self.adaln_w = weights[f"{p}.adaln_proj.linear.weight"].astype(mx.float32)  # [96768, 8]
        self.adaln_b = weights[f"{p}.adaln_proj.linear.bias"].astype(mx.float32)    # [96768]

    def compute_mods(self, t_feat: mx.array) -> mx.array:
        # t_feat: [T_ts, 8] -> [T_ts * 3, 6, 5376] fp32
        raw = t_feat @ self.adaln_w.T + self.adaln_b  # [T_ts, 96768]
        return raw.reshape(t_feat.shape[0] * 3, 6, 5376)


class H3TransformerMLX:
    """Pure-MLX SenseNova-Realita-V1.0 50-block DiT with causal KV-cache streaming."""

    def __init__(self, weights_path: str | Path) -> None:
        self.path = Path(weights_path)
        self.dtype = mx.bfloat16
        self.num_blocks = 50
        self.hidden = 5376
        self.num_heads = 56
        self.head_dim = 128

        # Use native mx.load() for fast zero-copy safetensors mmap (~2-3s instead of ~28s),
        # and intentionally skip loading the 1.60 GB BF16 token_refiner/condition_proj into
        # resident memory (refine_text loads them on-demand once during prefill and frees them!).
        weights, meta = mx.load(str(self.path), return_metadata=True)
        qmeta = json.loads(meta.get("quantization", "{}"))
        self.bits = int(qmeta.get("bits", 4))
        self.group_size = int(qmeta.get("group_size", 64))

        # Drop token_refiner & condition_proj references before mx.eval so they stay unmaterialized!
        for k in list(weights.keys()):
            if k.startswith("token_refiner.") or k.startswith("condition_proj."):
                del weights[k]

        self.adaln_t_table = np.asarray(weights["adaln_t_table"].astype(mx.float32))  # [1025, 8]
        self.rope_inv = weights["rope.inv_freq"].astype(mx.float32)  # [16]

        self.video_patch_w = weights["video_patch_proj.weight"].astype(mx.float32)  # [5376, 96]
        self.video_patch_b = weights["video_patch_proj.bias"].astype(mx.float32)
        self.audio_patch_w = weights["audio_patch_proj.weight"].astype(mx.float32)  # [5376, 32]
        self.audio_patch_b = weights["audio_patch_proj.bias"].astype(mx.float32)

        # Final layer
        self.final_norm = weights["final_layer.norm.weight"].astype(mx.float32)
        self.final_adaln_w = weights["final_layer.adaln_proj.linear.weight"].astype(mx.float32)  # [10752, 8]
        self.final_adaln_b = weights["final_layer.adaln_proj.linear.bias"].astype(mx.float32)
        self.video_out_w = weights["final_layer.video_out.weight"].astype(mx.float32)  # [96, 5376]
        self.video_out_b = weights["final_layer.video_out.bias"].astype(mx.float32)
        self.audio_out_w = weights["final_layer.audio_out.weight"].astype(mx.float32)  # [32, 5376]
        self.audio_out_b = weights["final_layer.audio_out.bias"].astype(mx.float32)

        # 50 transformer blocks
        self.blocks = [_H3Block(weights, i, self.bits, self.group_size) for i in range(self.num_blocks)]
        del weights

        # Materialize all resident weights cleanly
        eval_items: list[mx.array] = [
            self.rope_inv, self.video_patch_w, self.video_patch_b, self.audio_patch_w, self.audio_patch_b,
            self.final_norm, self.final_adaln_w, self.final_adaln_b,
            self.video_out_w, self.video_out_b, self.audio_out_w, self.audio_out_b,
        ]
        for blk in self.blocks:
            eval_items.extend((blk.norm1, blk.norm2, blk.q_norm, blk.k_norm, blk.adaln_w, blk.adaln_b))
            for lin in (blk.qkv, blk.out_proj, blk.fc1, blk.fc2):
                eval_items.append(lin.weight)
                if lin.scales is not None:
                    eval_items.append(lin.scales)
                if lin.biases is not None:
                    eval_items.append(lin.biases)
                if lin.bias is not None:
                    eval_items.append(lin.bias)
        mx.eval(*eval_items)
        self._adaln_cache: dict[tuple[float, ...], tuple[list[mx.array], mx.array]] = {}

    def _time_features(self, timesteps: list[float]) -> mx.array:
        out = np.empty((len(timesteps), 8), dtype=np.float32)
        for i, t in enumerate(timesteps):
            p = min(max(float(t), 0.0), 1.0) * 1024.0
            lo = min(int(p), 1023)
            frac = p - lo
            out[i] = self.adaln_t_table[lo] + (self.adaln_t_table[lo + 1] - self.adaln_t_table[lo]) * frac
        return mx.array(out, dtype=mx.float32)

    def _get_adaln(self, timesteps: list[float]) -> tuple[list[mx.array], mx.array]:
        key = tuple(round(float(t), 6) for t in timesteps)
        if key in self._adaln_cache:
            return self._adaln_cache[key]
        tf = self._time_features(timesteps)
        block_mods = [blk.compute_mods(tf) for blk in self.blocks]
        # final_mods: [T_ts, 2, 5376] fp32
        final_mods = (tf @ self.final_adaln_w.T + self.final_adaln_b).reshape(len(timesteps), 2, 5376)
        mx.eval(*block_mods, final_mods)
        self._adaln_cache[key] = (block_mods, final_mods)
        return block_mods, final_mods

    def refine_text_batch(self, embeddings_list: list[mx.array]) -> list[mx.array]:
        """Load 2-block token_refiner on-demand, refine one or more `[N, 5120]` tensors -> `[N, 5376]` bf16, and free 1.6 GB immediately."""
        if not embeddings_list:
            return []
        with AlignedSafetensorsFile(self.path) as sf:
            cond_proj_w = sf.get_mlx("condition_proj.weight", dtype=mx.bfloat16)
            cond_proj_b = sf.get_mlx("condition_proj.bias", dtype=mx.bfloat16) if "condition_proj.bias" in sf else None
            refiner_blocks = []
            for r in range(2):
                rp = f"token_refiner.blocks.{r}"
                refiner_blocks.append({
                    "norm1": sf.get_mlx(f"{rp}.norm1.weight", dtype=mx.float32),
                    "norm2": sf.get_mlx(f"{rp}.norm2.weight", dtype=mx.float32),
                    "q_norm": sf.get_mlx(f"{rp}.attn.q_norm.weight", dtype=mx.float32),
                    "k_norm": sf.get_mlx(f"{rp}.attn.k_norm.weight", dtype=mx.float32),
                    "qkv": _load_h3_linear(sf, f"{rp}.attn.qkv_proj", bits=self.bits, group_size=self.group_size),
                    "out": _load_h3_linear(sf, f"{rp}.attn.out_proj", bits=self.bits, group_size=self.group_size),
                    "fc1": _load_h3_linear(sf, f"{rp}.mlp.fc1", bits=self.bits, group_size=self.group_size),
                    "fc2": _load_h3_linear(sf, f"{rp}.mlp.fc2", bits=self.bits, group_size=self.group_size),
                })
            refiner_final_norm = sf.get_mlx("token_refiner.final_norm.weight", dtype=mx.float32)

        scale = self.head_dim ** -0.5
        outs: list[mx.array] = []
        for emb in embeddings_list:
            h = emb.astype(mx.bfloat16) @ cond_proj_w.T
            if cond_proj_b is not None:
                h = h + cond_proj_b
            n = h.shape[0]
            for rb in refiner_blocks:
                h1 = mx.fast.rms_norm(h.astype(mx.float32), rb["norm1"], 1e-6).astype(mx.bfloat16)
                qkv = rb["qkv"](h1)
                q = mx.fast.rms_norm(qkv[:, :7168].reshape(n, 56, 128).astype(mx.float32), rb["q_norm"], 1e-5).astype(mx.bfloat16)
                k = mx.fast.rms_norm(qkv[:, 7168:14336].reshape(n, 56, 128).astype(mx.float32), rb["k_norm"], 1e-5).astype(mx.bfloat16)
                v = qkv[:, 14336:].reshape(n, 56, 128)
                att = mx.fast.scaled_dot_product_attention(
                    q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None], scale=scale
                )
                att = att[0].transpose(1, 0, 2).reshape(n, 7168)
                h = h + rb["out"](att)

                h2 = mx.fast.rms_norm(h.astype(mx.float32), rb["norm2"], 1e-6).astype(mx.bfloat16)
                ff = rb["fc1"](h2)
                gate = ff[:, :14336].astype(mx.float32)
                up = ff[:, 14336:].astype(mx.float32)
                h = h + rb["fc2"]((nn.silu(gate) * up).astype(mx.bfloat16))
            out = mx.fast.rms_norm(h.astype(mx.float32), refiner_final_norm, 1e-6).astype(mx.bfloat16)
            mx.eval(out)
            outs.append(out)
        del cond_proj_w, cond_proj_b, refiner_blocks, refiner_final_norm
        mx.clear_cache()
        return outs

    def refine_text(self, embeddings_n5120: mx.array) -> mx.array:
        """Project Qwen3-VL `[N, 5120]` -> refined `[N, 5376]` bf16."""
        return self.refine_text_batch([embeddings_n5120])[0]

    def embed_video_patches(self, latents_thwc: mx.array) -> mx.array:
        """Patchify `[T, H, W, 24]` (channel-major `[24, 2, 2]`) -> `[T*(H/2)*(W/2), 5376]` bf16."""
        t, h, w, c = latents_thwc.shape
        assert c == 24 and h % 2 == 0 and w % 2 == 0
        # Match patch_kernel: each token packs [24, 2(dy), 2(dx)]
        p = latents_thwc.astype(mx.float32).reshape(t, h // 2, 2, w // 2, 2, 24)
        p = p.transpose(0, 1, 3, 5, 2, 4).reshape(-1, 96)
        return (p @ self.video_patch_w.T + self.video_patch_b).astype(mx.bfloat16)

    def embed_audio_patches(self, audio_2tc: mx.array) -> mx.array:
        """Embed `[2, Ta, 32]` -> `[2*Ta, 5376]` bf16."""
        p = audio_2tc.astype(mx.float32).reshape(-1, 32)
        return (p @ self.audio_patch_w.T + self.audio_patch_b).astype(mx.bfloat16)

    def _run_block_kv(
        self,
        hidden: mx.array,      # [Lq, 5376] bf16
        idx: int,
        mods: mx.array,        # [M, 6, 5376] fp32
        mod_rows: mx.array | None,  # [Lq] int32 (prefill) or None when split_nv is used
        q_pos: mx.array,       # [Lq, 3] fp32
        k_pos: mx.array,       # [Lp + Lq, 3] fp32
        cache: H3KVCacheMLX,
        entry_key: str,
        prefix_keys: list[str],
        persist: bool,
        persist_roped: bool,
        skip_post_kv: bool,
        split_nv: int = -1,    # >=0: fast split [0:nv]->mods[0], [nv:]->mods[5] (avoids [Lq,6,5376] alloc!)
    ) -> mx.array:
        blk = self.blocks[idx]
        lq = hidden.shape[0]

        # 1. RMSNorm1 + AdaLN modulate -> QKV projection
        if split_nv >= 0:
            mv = mods[0]  # [6, 5376]
            ma = mods[5]  # [6, 5376]
            h1 = mx.concatenate([
                _h3_adaln_norm(hidden[:split_nv], blk.norm1, mv[0], mv[1]),
                _h3_adaln_norm(hidden[split_nv:], blk.norm1, ma[0], ma[1]),
            ], axis=0)
        else:
            assert mod_rows is not None
            m = mods[mod_rows]  # [Lq, 6, 5376] fp32
            h1 = _h3_adaln_norm(hidden, blk.norm1, m[:, 0, :], m[:, 1, :])

        qkv = blk.qkv(h1)  # [Lq, 21504] = [Q:7168 | K:7168 | V:7168]

        # Per-head QK RMSNorm (eps=1e-5) -> [56, Lq, 128] bf16
        q_raw, k_raw, v_cur = _h3_qk_split_norm(qkv, blk.q_norm, blk.k_norm)

        q_rot = _apply_h3_rope_3d(q_raw, q_pos, self.rope_inv)
        k_roped_cur = _apply_h3_rope_3d(k_raw, q_pos, self.rope_inv)

        bcache = cache.blocks[idx]
        if persist and skip_post_kv:
            ent = _pack_kv_entry(k_roped_cur if persist_roped else k_raw, v_cur, roped=persist_roped, kv_bits=cache.kv_bits)
            bcache[entry_key] = ent
            return hidden

        # Assemble prefix K/V segments (dequantizing per-layer on the fly and applying dynamic RoPE if un-roped)
        k_segs: list[mx.array] = []
        v_segs: list[mx.array] = []
        off = 0
        for pk in prefix_keys:
            ent = bcache[pk]
            ek, ev = _unpack_kv_entry(ent)
            seg_len = ek.shape[1]
            if ent.roped:
                k_segs.append(ek)
            else:
                k_segs.append(_apply_h3_rope_3d(ek, k_pos[off : off + seg_len], self.rope_inv))
            v_segs.append(ev)
            off += seg_len
        k_segs.append(k_roped_cur)
        v_segs.append(v_cur)

        k_all = mx.concatenate(k_segs, axis=1) if len(k_segs) > 1 else k_segs[0]
        v_all = mx.concatenate(v_segs, axis=1) if len(v_segs) > 1 else v_segs[0]

        att = mx.fast.scaled_dot_product_attention(q_rot[None], k_all[None], v_all[None], scale=self.head_dim ** -0.5)
        att = att[0].transpose(1, 0, 2).reshape(lq, 7168)

        if persist:
            bcache[entry_key] = _pack_kv_entry(
                k_roped_cur if persist_roped else k_raw, v_cur, roped=persist_roped, kv_bits=cache.kv_bits
            )

        # Out projection + gated residual 1 -> RMSNorm2 + AdaLN modulate -> SwiGLU -> gated residual 2
        attn_out = blk.out_proj(att)
        if split_nv >= 0:
            hidden = mx.concatenate([
                _h3_gated_res(hidden[:split_nv], attn_out[:split_nv], mv[2]),
                _h3_gated_res(hidden[split_nv:], attn_out[split_nv:], ma[2]),
            ], axis=0)
            h2 = mx.concatenate([
                _h3_adaln_norm(hidden[:split_nv], blk.norm2, mv[3], mv[4]),
                _h3_adaln_norm(hidden[split_nv:], blk.norm2, ma[3], ma[4]),
            ], axis=0)
            mlp_out = blk.fc2(_h3_swiglu_act(blk.fc1(h2)))
            hidden = mx.concatenate([
                _h3_gated_res(hidden[:split_nv], mlp_out[:split_nv], mv[5]),
                _h3_gated_res(hidden[split_nv:], mlp_out[split_nv:], ma[5]),
            ], axis=0)
        else:
            hidden = _h3_gated_res(hidden, attn_out, m[:, 2, :])
            h2 = _h3_adaln_norm(hidden, blk.norm2, m[:, 3, :], m[:, 4, :])
            mlp_out = blk.fc2(_h3_swiglu_act(blk.fc1(h2)))
            hidden = _h3_gated_res(hidden, mlp_out, m[:, 5, :])
        return hidden

    def prefill_kv(
        self,
        hidden_in: mx.array,       # [Lq, 5376] bf16
        timesteps: list[float],
        mod_rows: list[int],
        positions: np.ndarray,     # [Lq, 3] fp32
        prefix_positions: np.ndarray | None,
        cache: H3KVCacheMLX,
        entry_key: str,
        prefix_keys: list[str],
        persist: bool = True,
    ) -> None:
        q_pos = mx.array(positions, dtype=mx.float32)
        if prefix_positions is not None and len(prefix_positions) > 0:
            k_pos = mx.concatenate([mx.array(prefix_positions, dtype=mx.float32), q_pos], axis=0)
        else:
            k_pos = q_pos
        mod_idx = mx.array(mod_rows, dtype=mx.int32)
        block_mods, _ = self._get_adaln(timesteps)

        h = hidden_in.astype(mx.bfloat16)
        for i in range(self.num_blocks):
            h = self._run_block_kv(
                h, i, block_mods[i], mod_idx, q_pos, k_pos, cache,
                entry_key, prefix_keys, persist=persist, persist_roped=True,
                skip_post_kv=(persist and i == self.num_blocks - 1),
            )
            if persist:
                mx.eval(h, *_eval_kv_entry(cache.blocks[i][entry_key]))
            elif (i + 1) % 2 == 0 or i == self.num_blocks - 1:
                mx.eval(h)

    def forward_chunk_kv(
        self,
        chunk_video: mx.array,     # [T, lh, lw, 24] fp32
        chunk_audio: mx.array,     # [2, Ta, 32] fp32
        video_t: float,
        audio_t: float,
        chunk_positions: np.ndarray,
        prefix_positions: np.ndarray,
        cache: H3KVCacheMLX,
        entry_key: str,
        prefix_keys: list[str],
        *,
        persist: bool = False,
        clean_only: bool = False,
        persist_roped: bool = False,
    ) -> tuple[mx.array | None, mx.array | None]:
        frames, lh, lw, _ = chunk_video.shape
        nv = frames * (lh // 2) * (lw // 2)
        ta = chunk_audio.shape[1]
        na = 2 * ta

        v_emb = self.embed_video_patches(chunk_video)
        a_emb = self.embed_audio_patches(chunk_audio)
        h = mx.concatenate([v_emb, a_emb], axis=0)

        q_pos = mx.array(chunk_positions, dtype=mx.float32)
        k_pos = mx.concatenate([mx.array(prefix_positions, dtype=mx.float32), q_pos], axis=0) if len(prefix_positions) > 0 else q_pos
        block_mods, final_mods = self._get_adaln([video_t, audio_t])

        use_roped = persist_roped or (entry_key == "chunk_0")
        for i in range(self.num_blocks):
            h = self._run_block_kv(
                h, i, block_mods[i], None, q_pos, k_pos, cache,
                entry_key, prefix_keys, persist=persist, persist_roped=use_roped,
                skip_post_kv=(clean_only and persist and i == self.num_blocks - 1),
                split_nv=nv,
            )
            if persist:
                mx.eval(h, *_eval_kv_entry(cache.blocks[i][entry_key]))
            elif (i + 1) % 5 == 0 or i == self.num_blocks - 1:
                mx.eval(h)

        if clean_only:
            return None, None

        # Final norm + AdaLN modulate + output projections
        v_h = mx.fast.rms_norm(h[:nv].astype(mx.float32), self.final_norm, 1e-6)
        v_h = v_h * (1.0 + final_mods[0, 1]) + final_mods[0, 0]
        v_raw = v_h @ self.video_out_w.T + self.video_out_b  # [nv, 96]
        # Unpatchify [T, lh/2, lw/2, 24, 2, 2] -> [T, lh, lw, 24]
        v_vel = v_raw.reshape(frames, lh // 2, lw // 2, 24, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(frames, lh, lw, 24)

        a_h = mx.fast.rms_norm(h[nv:].astype(mx.float32), self.final_norm, 1e-6)
        a_h = a_h * (1.0 + final_mods[1, 1]) + final_mods[1, 0]
        a_vel = (a_h @ self.audio_out_w.T + self.audio_out_b).reshape(2, ta, 32)

        mx.eval(v_vel, a_vel)
        return v_vel, a_vel
