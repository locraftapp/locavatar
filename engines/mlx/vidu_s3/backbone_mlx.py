"""Pure-MLX Vidu-S3 Avatar Mini Dense Backbone (24 layers, hidden=4096, 32 heads).

Key Apple Silicon optimizations:
1. 100% pure MLX execution (zero PyTorch <-> MLX CPU round-trips).
2. Exact AdaLN folding at load time for the fixed 4-step schedule `(0.0, 0.75, 0.953125, 1.0)`:
   eliminates 5.15 GB of `adamod.modulate_proj` weights (15.27 GB Q8 or ~7.6 GB Q4 resident).
3. Also supports pre-folded compact checkpoints (zero load-time AdaLN projection).
4. Pure-MLX `mx.quantized_matmul`, `mx.fast.rms_norm`, `mx.fast.scaled_dot_product_attention`,
   and BF16 GPU KV cache (`sink_chunks=2`, `window_chunks=5`, max 19 latent frames).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import CheckpointStore


HEAD_AUDIO = 8
BODY_AUDIO = 25
BODY_FRAMES = 3


class RotaryPhasesMLX(NamedTuple):
    cos: mx.array  # float32 [N, dim//2]
    sin: mx.array  # float32 [N, dim//2]
    widths: tuple[int, ...]


class KVMLX(NamedTuple):
    key: mx.array    # [N, H, D] bf16
    value: mx.array  # [N, H, D] bf16


class ChunkKVMLX(NamedTuple):
    video: list[KVMLX]
    audio: list[KVMLX]


class ConditionsMLX(NamedTuple):
    reference: KVMLX | None
    audio: KVMLX
    caption: KVMLX


def _rotary_phases(positions: list[mx.array], widths: tuple[int, ...], mode: str) -> RotaryPhasesMLX:
    tables = []
    for pos, width in zip(positions, widths):
        pair = mx.arange(width // 2, dtype=mx.float32)
        if mode == "exp2":
            freq = mx.power(2.0, (-16.0 * pair) * (1.0 / width))
        elif mode == "exp":
            freq = mx.exp((-2.0 * pair) * (1.0 / width) * math.log(256.0))
        elif mode == "pow":
            freq = mx.power(256.0, (-2.0 * pair) * (1.0 / width))
        else:
            raise ValueError(f"Unknown RoPE mode: {mode}")
        tables.append(pos[:, None] * freq[None, :])
    angle = mx.concatenate(tables, axis=-1)
    return RotaryPhasesMLX(mx.cos(angle), mx.sin(angle), widths)


def video_rotary_mlx(
    grids: list[tuple[int, int, int]],
    start: int,
    head_dim: int,
    *,
    mode: str = "exp2",
    pinned: bool = False,
) -> RotaryPhasesMLX:
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    t_list, h_list, w_list = [], [], []
    cur = start
    for frames, height, width in grids:
        tok = mx.arange(frames * height * width, dtype=mx.int32)
        f_pos = mx.zeros_like(tok) if pinned else (tok // (height * width) + cur)
        h_pos = (tok // width) % height
        w_pos = tok % width
        t_list.append(f_pos.astype(mx.float32))
        h_list.append(h_pos.astype(mx.float32))
        w_list.append(w_pos.astype(mx.float32))
        cur += frames
    axes = [mx.concatenate(g, axis=0) if g else mx.zeros((0,), dtype=mx.float32) for g in (t_list, h_list, w_list)]
    return _rotary_phases(axes, widths, mode)


def temporal_rotary_mlx(
    start: int,
    length: int,
    dim: int,
    *,
    mode: str = "exp2",
    interpolation: float = 1.0,
) -> RotaryPhasesMLX:
    pos = mx.arange(start, start + length, dtype=mx.float32) * (1.0 / interpolation)
    return _rotary_phases([pos], (dim,), mode)


@mx.compile
def _rotary_pair_3d(x: mx.array, cos_all: mx.array, sin_all: mx.array) -> mx.array:
    # Fast compiled 3D RoPE for standard Vidu head_dim=128 -> widths (32, 48, 48)
    xf = x.astype(mx.float32)
    c = cos_all[:, None, :]
    s = sin_all[:, None, :]
    l0 = xf[..., 0:16] * c[..., 0:16] - xf[..., 16:32] * s[..., 0:16]
    r0 = xf[..., 16:32] * c[..., 0:16] + xf[..., 0:16] * s[..., 0:16]
    l1 = xf[..., 32:56] * c[..., 16:40] - xf[..., 56:80] * s[..., 16:40]
    r1 = xf[..., 56:80] * c[..., 16:40] + xf[..., 32:56] * s[..., 16:40]
    l2 = xf[..., 80:104] * c[..., 40:64] - xf[..., 104:128] * s[..., 40:64]
    r2 = xf[..., 104:128] * c[..., 40:64] + xf[..., 80:104] * s[..., 40:64]
    return mx.concatenate([l0, r0, l1, r1, l2, r2], axis=-1).astype(x.dtype)


@mx.compile
def _rotary_pair_1d(x: mx.array, cos_all: mx.array, sin_all: mx.array) -> mx.array:
    # Fast compiled 1D temporal RoPE on first 32 dims of head_dim=128
    xf = x.astype(mx.float32)
    c = cos_all[:, None, :]
    s = sin_all[:, None, :]
    l0 = xf[..., 0:16] * c - xf[..., 16:32] * s
    r0 = xf[..., 16:32] * c + xf[..., 0:16] * s
    return mx.concatenate([l0.astype(x.dtype), r0.astype(x.dtype), x[..., 32:]], axis=-1)


def apply_rotary_mlx(x: mx.array, phases: RotaryPhasesMLX, output_dtype: mx.Dtype | None = None) -> mx.array:
    """Apply split-axis half-rotation RoPE on `[..., N, H, D]` or `[N, H, D]` or `[B, H, N, D]`."""
    out_dt = output_dtype or x.dtype
    cos_all, sin_all, widths = phases
    if x.ndim == 3 and x.shape[-1] == 128 and out_dt == x.dtype:
        if widths == (32, 48, 48):
            return _rotary_pair_3d(x, cos_all, sin_all)
        if widths == (32,):
            return _rotary_pair_1d(x, cos_all, sin_all)
    xf = x.astype(mx.float32)
    pieces = []
    offset = 0
    for width in widths:
        half = width // 2
        first = xf[..., offset : offset + half]
        second = xf[..., offset + half : offset + width]
        c = cos_all[:, offset // 2 : offset // 2 + half]
        s = sin_all[:, offset // 2 : offset // 2 + half]
        if x.ndim == 3:  # [N, H, D]
            c = c[:, None, :]
            s = s[:, None, :]
        elif x.ndim == 4:  # [B, H, N, D]
            c = c[None, None, :, :]
            s = s[None, None, :, :]
        left = first * c - second * s
        right = second * c + first * s
        pieces.append(left.astype(out_dt))
        pieces.append(right.astype(out_dt))
        offset += width
    if offset < x.shape[-1]:
        pieces.append(x[..., offset:].astype(out_dt))
    return mx.concatenate(pieces, axis=-1)


@mx.compile
def _swiglu_act_compiled(h: mx.array) -> mx.array:
    half = h.shape[-1] // 2
    gate = h[..., :half].astype(mx.float32)
    up = h[..., half:].astype(mx.float32)
    return (nn.silu(gate) * up).astype(h.dtype)


@mx.compile
def _rms_res_compiled(x: mx.array, branch: mx.array, gate: mx.array) -> mx.array:
    return x + mx.fast.rms_norm(branch, gate, 1e-6)


def _rms_norm(x: mx.array, weight: mx.array | None = None, eps: float = 1e-6) -> mx.array:
    # mx.fast.rms_norm accumulates variance in FP32 internally even for BF16 inputs!
    if weight is not None:
        w = weight if weight.dtype == x.dtype else weight.astype(x.dtype)
        return mx.fast.rms_norm(x, w, eps)
    return mx.fast.rms_norm(x, None, eps)


class _QLinear:
    """Linear layer supporting MLX affine Q4/Q8 (`weight/scales/biases`), signed INT8, or BF16."""

    __slots__ = ("kind", "weight", "scales", "biases", "bias", "group_size", "bits")

    def __init__(
        self,
        kind: str,
        weight: mx.array,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bias: mx.array | None = None,
        group_size: int = 64,
        bits: int = 8,
    ) -> None:
        self.kind = kind  # "qmm" or "dense"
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
            y = x @ self.weight.T
        return y if self.bias is None else y + self.bias

    @property
    def nbytes(self) -> int:
        total = self.weight.nbytes
        if self.scales is not None:
            total += self.scales.nbytes
        if self.biases is not None:
            total += self.biases.nbytes
        if self.bias is not None:
            total += self.bias.nbytes
        return total


def load_linear_from_store(
    store: CheckpointStore,
    prefix: str,
    *,
    default_bits: int = 8,
    default_group_size: int = 64,
    dtype: mx.Dtype = mx.bfloat16,
) -> _QLinear:
    bias = store.get_mlx(f"{prefix}.bias", dtype=dtype) if f"{prefix}.bias" in store else None
    if f"{prefix}.scales" in store:
        w = store.get_mlx(f"{prefix}.weight")
        s = store.get_mlx(f"{prefix}.scales", dtype=dtype)
        b = store.get_mlx(f"{prefix}.biases", dtype=dtype)
        # Infer bits and group_size from tensor shapes
        k_groups = s.shape[1]
        in_u32 = w.shape[1]
        # bits * K = in_u32 * 32; group_size = K / k_groups
        # Common cases: bits=8 -> K = in_u32*4; bits=4 -> K = in_u32*8
        bits = default_bits
        if (in_u32 * 4) % k_groups == 0 and (in_u32 * 4) // k_groups in (32, 64, 128):
            if default_bits == 8 or (in_u32 * 8) // k_groups not in (32, 64, 128):
                bits = 8
        elif (in_u32 * 8) % k_groups == 0 and (in_u32 * 8) // k_groups in (32, 64, 128):
            bits = 4
        k_full = in_u32 * (32 // bits)
        gs = k_full // k_groups
        return _QLinear("qmm", w, s, b, bias, group_size=gs, bits=bits)

    if f"{prefix}.weight_scale" in store:
        # Signed INT8 [N, K] with groupwise scale [N, K/G] -> convert to MLX affine uint8 packed in uint32
        w_i8 = store.get_mlx(f"{prefix}.weight")
        s = store.get_mlx(f"{prefix}.weight_scale", dtype=dtype)
        gs = w_i8.shape[1] // s.shape[1]
        w_u8 = mx.bitwise_xor(w_i8.view(mx.uint8), mx.array(128, dtype=mx.uint8)).astype(mx.uint8)
        w_u32 = w_u8.view(mx.uint32)
        b = (-128.0 * s.astype(mx.float32)).astype(dtype)
        return _QLinear("qmm", w_u32, s, b, bias, group_size=gs, bits=8)

    w = store.get_mlx(f"{prefix}.weight", dtype=dtype)
    return _QLinear("dense", w, bias=bias)


def _timestep_embedding(t: float, lin1: _QLinear, lin2: _QLinear, fp32_silu: bool = True) -> mx.array:
    idx = mx.arange(128, dtype=mx.float32)
    freq = mx.exp(-math.log(10000.0) * idx / 128.0)
    phase = (t * 1000.0) * freq
    feat = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1)[None, :].astype(mx.bfloat16)
    h = lin1(feat)
    h = nn.silu(h.astype(mx.float32)).astype(mx.bfloat16) if fp32_silu else nn.silu(h)
    return lin2(h)  # [1, hidden] bf16


def _eval_adamod(t_emb: mx.array, mod_proj: _QLinear, fp32_silu: bool = True) -> mx.array:
    """Return `[4, hidden]` bf16 = `(1+attn_scale, tanh(attn_gate), 1+mlp_scale, tanh(mlp_gate))`."""
    h = nn.silu(t_emb.astype(mx.float32)).astype(mx.bfloat16) if fp32_silu else nn.silu(t_emb)
    out = mod_proj(h).reshape(4, -1)
    s0 = 1.0 + out[0]
    g0 = mx.tanh(out[1])
    s1 = 1.0 + out[2]
    g1 = mx.tanh(out[3])
    return mx.stack([s0, g0, s1, g1], axis=0)


class _BackboneBlock:
    __slots__ = (
        "last", "heads", "head_dim",
        "x_qkv", "a_qkv", "c_qkv",
        "x_proj", "a_proj", "c_proj",
        "q_ln", "k_ln", "a_q_ln", "a_k_ln", "c_q_ln", "c_k_ln",
        "r_embed",
        "x_fc1", "x_fc2", "a_fc1", "a_fc2", "c_fc1", "c_fc2",
        "x_mod", "a_mod", "c_mod",
    )

    def __init__(
        self,
        store: CheckpointStore,
        idx: int,
        heads: int,
        head_dim: int,
        last: bool,
        t_embs: list[mx.array] | None,
        bits: int,
        group_size: int,
    ) -> None:
        self.last = last
        self.heads = heads
        self.head_dim = head_dim
        p = f"vidu_blocks.{idx}"

        self.x_qkv = load_linear_from_store(store, f"{p}.self_attention.x_qkv", default_bits=bits, default_group_size=group_size)
        self.a_qkv = load_linear_from_store(store, f"{p}.self_attention.a_qkv", default_bits=bits, default_group_size=group_size)
        self.c_qkv = load_linear_from_store(store, f"{p}.self_attention.c_qkv", default_bits=bits, default_group_size=group_size)
        self.x_proj = load_linear_from_store(store, f"{p}.self_attention.x_proj", default_bits=bits, default_group_size=group_size)
        self.a_proj = load_linear_from_store(store, f"{p}.self_attention.a_proj", default_bits=bits, default_group_size=group_size)
        self.c_proj = None if last else load_linear_from_store(store, f"{p}.self_attention.c_proj", default_bits=bits, default_group_size=group_size)

        self.q_ln = store.get_mlx(f"{p}.self_attention.q_layernorm.weight", dtype=mx.bfloat16)
        self.k_ln = store.get_mlx(f"{p}.self_attention.k_layernorm.weight", dtype=mx.bfloat16)
        self.a_q_ln = store.get_mlx(f"{p}.self_attention.a_q_layernorm.weight", dtype=mx.bfloat16)
        self.a_k_ln = store.get_mlx(f"{p}.self_attention.a_k_layernorm.weight", dtype=mx.bfloat16)
        self.c_q_ln = store.get_mlx(f"{p}.self_attention.c_q_layernorm.weight", dtype=mx.bfloat16)
        self.c_k_ln = store.get_mlx(f"{p}.self_attention.c_k_layernorm.weight", dtype=mx.bfloat16)
        self.r_embed = (
            store.get_mlx(f"{p}.self_attention.r_embed.weight", dtype=mx.bfloat16)
            if f"{p}.self_attention.r_embed.weight" in store
            else None
        )

        self.x_fc1 = load_linear_from_store(store, f"{p}.x_mlp.linear_fc1", default_bits=bits, default_group_size=group_size)
        self.x_fc2 = load_linear_from_store(store, f"{p}.x_mlp.linear_fc2", default_bits=bits, default_group_size=group_size)
        self.a_fc1 = load_linear_from_store(store, f"{p}.a_mlp.linear_fc1", default_bits=bits, default_group_size=group_size)
        self.a_fc2 = load_linear_from_store(store, f"{p}.a_mlp.linear_fc2", default_bits=bits, default_group_size=group_size)
        if last:
            self.c_fc1 = None
            self.c_fc2 = None
        else:
            self.c_fc1 = load_linear_from_store(store, f"{p}.c_mlp.linear_fc1", default_bits=bits, default_group_size=group_size)
            self.c_fc2 = load_linear_from_store(store, f"{p}.c_mlp.linear_fc2", default_bits=bits, default_group_size=group_size)

        # Load pre-folded AdaLN modulations OR compute and drop the 215 MB/block modulate_proj weights immediately!
        if f"{p}.x_modulation" in store:
            self.x_mod = store.get_mlx(f"{p}.x_modulation", dtype=mx.bfloat16)
            self.a_mod = store.get_mlx(f"{p}.a_modulation", dtype=mx.bfloat16)
            self.c_mod = store.get_mlx(f"{p}.c_modulation", dtype=mx.bfloat16)
        else:
            assert t_embs is not None
            xm = load_linear_from_store(store, f"{p}.x_adamod.modulate_proj", default_bits=bits, default_group_size=group_size)
            self.x_mod = mx.stack([_eval_adamod(e, xm, fp32_silu=True) for e in t_embs], axis=0)
            mx.eval(self.x_mod)
            del xm

            am = load_linear_from_store(store, f"{p}.a_adamod.modulate_proj", default_bits=bits, default_group_size=group_size)
            self.a_mod = _eval_adamod(t_embs[0], am, fp32_silu=True)
            mx.eval(self.a_mod)
            del am

            cm = load_linear_from_store(store, f"{p}.c_adamod.modulate_proj", default_bits=bits, default_group_size=group_size)
            self.c_mod = _eval_adamod(t_embs[0], cm, fp32_silu=True)
            mx.eval(self.c_mod)
            del cm

        # Materialize block core weights and release temporary memory
        mx.eval(
            self.x_qkv.weight, self.a_qkv.weight, self.c_qkv.weight,
            self.x_proj.weight, self.a_proj.weight,
            self.x_fc1.weight, self.x_fc2.weight,
            self.a_fc1.weight, self.a_fc2.weight,
            self.x_mod, self.a_mod, self.c_mod,
        )

    @staticmethod
    def _swiglu(fc1: _QLinear, fc2: _QLinear, x: mx.array) -> mx.array:
        return fc2(_swiglu_act_compiled(fc1(x)))

    @staticmethod
    def _sdpa_nhd(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        # Inputs [N, H, D] -> [1, H, N, D] for mx.fast.scaled_dot_product_attention -> [N, H*D]
        q4 = mx.transpose(q, (1, 0, 2))[None]
        k4 = mx.transpose(k, (1, 0, 2))[None]
        v4 = mx.transpose(v, (1, 0, 2))[None]
        out = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=q.shape[-1] ** -0.5)
        out = mx.transpose(out[0], (1, 0, 2))
        return out.reshape(out.shape[0], -1)

    def prepare_conditions(
        self,
        caption: mx.array,
        audio: mx.array,
        reference: mx.array | None,
        audio_history: list[KVMLX],
        audio_rope: RotaryPhasesMLX,
        audio_history_rope: RotaryPhasesMLX,
        ref_rope: RotaryPhasesMLX | None,
        reference_ids: mx.array | None,
    ) -> tuple[mx.array | None, mx.array, mx.array | None, ConditionsMLX, KVMLX]:
        cs, cg, cms, cmg = self.c_mod[0], self.c_mod[1], self.c_mod[2], self.c_mod[3]
        aas, ag, ams, amg = self.a_mod[0], self.a_mod[1], self.a_mod[2], self.a_mod[3]

        c_in = _rms_norm(caption) * cs
        a_in = _rms_norm(audio) * aas

        cqkv = self.c_qkv(c_in).reshape(-1, self.heads, 3, self.head_dim)
        cq = _rms_norm(cqkv[:, :, 0, :], self.c_q_ln)
        ck = _rms_norm(cqkv[:, :, 1, :], self.c_k_ln)
        cv = cqkv[:, :, 2, :]

        caption_out = None
        if self.c_proj is not None:
            caption_out = self.c_proj(self._sdpa_nhd(cq, ck, cv))

        aqkv = self.a_qkv(a_in).reshape(-1, self.heads, 3, self.head_dim)
        aq = _rms_norm(aqkv[:, :, 0, :], self.a_q_ln)
        ak = _rms_norm(aqkv[:, :, 1, :], self.a_k_ln)
        av = aqkv[:, :, 2, :]
        raw_audio = KVMLX(ak, av)

        aq = apply_rotary_mlx(aq, audio_rope)
        ak = apply_rotary_mlx(ak, audio_rope)
        audio_kv = KVMLX(ak, av)

        k_parts = [ak, ck]
        v_parts = [av, cv]
        if audio_history:
            hk = mx.concatenate([item.key for item in audio_history], axis=0)
            hv = mx.concatenate([item.value for item in audio_history], axis=0)
            k_parts.insert(0, apply_rotary_mlx(hk, audio_history_rope))
            v_parts.insert(0, hv)
        audio_out = self.a_proj(self._sdpa_nhd(aq, mx.concatenate(k_parts, axis=0), mx.concatenate(v_parts, axis=0)))

        ref_kv = None
        reference_out = None
        if reference is not None:
            assert ref_rope is not None
            rs, rg, rms, rmg = self.x_mod[0, 0], self.x_mod[0, 1], self.x_mod[0, 2], self.x_mod[0, 3]
            r_in = _rms_norm(reference) * rs
            rqkv = self.x_qkv(r_in).reshape(-1, self.heads, 3, self.head_dim)
            rq = apply_rotary_mlx(_rms_norm(rqkv[:, :, 0, :], self.q_ln), ref_rope)
            rk = apply_rotary_mlx(_rms_norm(rqkv[:, :, 1, :], self.k_ln), ref_rope)
            rv = rqkv[:, :, 2, :]
            if self.r_embed is not None and reference_ids is not None:
                ident = self.r_embed[reference_ids][:, None, :]
                rq = rq + ident
                rk = rk + ident
            ref_kv = KVMLX(rk, rv)
            reference_out = self.x_proj(self._sdpa_nhd(rq, rk, rv))

        if self.c_fc1 is not None and self.c_fc2 is not None and caption_out is not None:
            caption = _rms_res_compiled(caption, caption_out, cg)
            caption = _rms_res_compiled(caption, self._swiglu(self.c_fc1, self.c_fc2, mx.fast.rms_norm(caption, cms, 1e-6)), cmg)

        audio = _rms_res_compiled(audio, audio_out, ag)
        audio = _rms_res_compiled(audio, self._swiglu(self.a_fc1, self.a_fc2, mx.fast.rms_norm(audio, ams, 1e-6)), amg)

        if reference is not None and reference_out is not None:
            rs, rg, rms, rmg = self.x_mod[0, 0], self.x_mod[0, 1], self.x_mod[0, 2], self.x_mod[0, 3]
            reference = _rms_res_compiled(reference, reference_out, rg)
            reference = _rms_res_compiled(reference, self._swiglu(self.x_fc1, self.x_fc2, mx.fast.rms_norm(reference, rms, 1e-6)), rmg)

        return caption, audio, reference, ConditionsMLX(ref_kv, audio_kv, KVMLX(ck, cv)), raw_audio

    def forward_video(
        self,
        video: mx.array,
        step: int,
        cond: ConditionsMLX,
        video_history: list[KVMLX],
        video_rope: RotaryPhasesMLX,
        history_rope: RotaryPhasesMLX,
    ) -> tuple[mx.array, KVMLX]:
        scale, gate, mlp_scale, mlp_gate = self.x_mod[step, 0], self.x_mod[step, 1], self.x_mod[step, 2], self.x_mod[step, 3]
        v_in = mx.fast.rms_norm(video, scale, 1e-6)
        qkv = self.x_qkv(v_in).reshape(-1, self.heads, 3, self.head_dim)
        q = _rms_norm(qkv[:, :, 0, :], self.q_ln)
        k = _rms_norm(qkv[:, :, 1, :], self.k_ln)
        v = qkv[:, :, 2, :]
        current = KVMLX(k, v)

        q = apply_rotary_mlx(q, video_rope)
        k = apply_rotary_mlx(k, video_rope)
        ident = self.r_embed[0] if self.r_embed is not None else None
        if ident is not None:
            q = q + ident
            k = k + ident

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        if cond.reference is not None:
            k_parts.append(cond.reference.key)
            v_parts.append(cond.reference.value)
        if video_history:
            hk = mx.concatenate([item.key for item in video_history], axis=0)
            hv = mx.concatenate([item.value for item in video_history], axis=0)
            hk = apply_rotary_mlx(hk, history_rope)
            if ident is not None:
                hk = hk + ident
            k_parts.append(hk)
            v_parts.append(hv)
        k_parts.extend((k, cond.audio.key, cond.caption.key))
        v_parts.extend((v, cond.audio.value, cond.caption.value))

        attn_out = self.x_proj(self._sdpa_nhd(q, mx.concatenate(k_parts, axis=0), mx.concatenate(v_parts, axis=0)))
        video = _rms_res_compiled(video, attn_out, gate)
        video = _rms_res_compiled(video, self._swiglu(self.x_fc1, self.x_fc2, mx.fast.rms_norm(video, mlp_scale, 1e-6)), mlp_gate)
        return video, current


@dataclass
class BackboneRequestMLX:
    prompt: mx.array | None            # [1, L, 3584] bf16
    audio_ref: mx.array                # [1, 64, T_a]
    speech_cond: mx.array              # [1, 768, T_a]
    resolution: tuple[int, int]        # (backbone_H, backbone_W)
    duration: float
    seed: int = 42
    cond_video_latent: mx.array | None = None  # [1, 48, 1, H/16, W/16]
    mode: str = "prefill"              # "prefill" or "decode"


class ViduS3BackboneMLX:
    """Pure-MLX Vidu-S3 Avatar Mini Backbone with AdaLN folding & GPU KV cache."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.root = Path(checkpoint_dir)
        cfg_path = self.root / "config.json" if self.root.is_dir() else self.root.with_suffix(".json")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.hidden_size = int(self.cfg["hidden_size"])
        self.video_channels = int(self.cfg["video_channels"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.num_layers = int(self.cfg["num_layers"])
        self.dac_channels = int(self.cfg["dac_channels"])
        self.speech_channels = int(self.cfg["speech_channels"])
        self.rope_interp = float(self.cfg["rope_interpolate_factor"])
        qcfg = self.cfg.get("quantization", {})
        self.bits = int(qcfg.get("bits", 8))
        self.group_size = int(qcfg.get("group_size", 64))

        self.timesteps = (0.0, 0.75, 0.953125, 1.0)
        self.sink_chunks = 2     # sink_frame_num=4 -> 1 head + 1 body chunk (3 frames)
        self.window_chunks = 5   # kv_cache_max_frames=19 -> 5 rolling body chunks (15 frames)
        self.sink_clean = True

        with CheckpointStore(self.root) as store:
            self.patch_embed_lin = load_linear_from_store(store, "patch_embed.0", default_bits=self.bits, default_group_size=self.group_size)
            self.patch_embed_ln = store.get_mlx("patch_embed.1.weight", dtype=mx.float32)
            self.a_embed_lin = load_linear_from_store(store, "a_embed.0", default_bits=self.bits, default_group_size=self.group_size)
            self.a_embed_ln = store.get_mlx("a_embed.1.weight", dtype=mx.float32)
            self.c_y_proj = load_linear_from_store(store, "c_embed.y_proj", default_bits=self.bits, default_group_size=self.group_size)
            self.final_lin = load_linear_from_store(store, "final_layer.linear", default_bits=self.bits, default_group_size=self.group_size)

            t_embs = None
            if "final_layer.scale" in store:
                self.final_scale = store.get_mlx("final_layer.scale", dtype=mx.bfloat16)
            else:
                tl1 = load_linear_from_store(store, "timestep_embed.linear1", default_bits=self.bits, default_group_size=self.group_size)
                tl2 = load_linear_from_store(store, "timestep_embed.linear2", default_bits=self.bits, default_group_size=self.group_size)
                t_embs = [_timestep_embedding(t, tl1, tl2, fp32_silu=True) for t in self.timesteps]
                mx.eval(*t_embs)
                del tl1, tl2
                fl_mod = load_linear_from_store(store, "final_layer.adaln_modulation.1", default_bits=self.bits, default_group_size=self.group_size)
                self.final_scale = mx.concatenate(
                    [1.0 + fl_mod(nn.silu(e.astype(mx.float32)).astype(mx.bfloat16)) for e in t_embs],
                    axis=0,
                )
                mx.eval(self.final_scale)
                del fl_mod

            self.blocks = [
                _BackboneBlock(
                    store, i, self.num_heads, self.head_dim,
                    last=(i == self.num_layers - 1),
                    t_embs=t_embs, bits=self.bits, group_size=self.group_size,
                )
                for i in range(self.num_layers)
            ]

        mx.clear_cache()
        self.reset()

    def reset(self) -> None:
        self.cache: tuple[ChunkKVMLX, ...] = ()
        self.chunk_index = 0
        self.grid: tuple[int, int] | None = None
        self.cached_caption: mx.array | None = None
        self._rng: np.random.Generator | None = None

    def _prepare_audio_slice(self, audio_ref: mx.array, speech_cond: mx.array, chunk: int) -> tuple[mx.array, mx.array]:
        start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        dac = mx.transpose(audio_ref[0, :, start : start + count], (1, 0)).astype(mx.bfloat16)
        sp = mx.transpose(speech_cond[0, :, start : start + count], (1, 0)).astype(mx.bfloat16)
        return dac, mx.concatenate([dac, sp], axis=-1)

    def _forward_video(
        self,
        video_tokens: mx.array,
        step: int,
        conditions: list[ConditionsMLX],
        cache: tuple[ChunkKVMLX, ...],
        video_rope: RotaryPhasesMLX,
        history_rope: RotaryPhasesMLX,
        write: bool,
    ) -> tuple[mx.array | None, list[KVMLX] | None]:
        h = _rms_norm(self.patch_embed_lin(video_tokens), self.patch_embed_ln)
        new_video = [] if write else None
        for i, block in enumerate(self.blocks):
            hist_i = [part.video[i] for part in cache]
            h, kv = block.forward_video(h, step, conditions[i], hist_i, video_rope, history_rope)
            if write and new_video is not None:
                new_video.append(kv)
        if step == 0:
            if new_video is not None:
                mx.eval(*(t for kv in new_video for t in (kv.key, kv.value)))
            return None, new_video
        vel = self.final_lin(_rms_norm(h) * self.final_scale[step]).astype(mx.float32)
        if new_video is not None:
            mx.eval(vel, *(t for kv in new_video for t in (kv.key, kv.value)))
        else:
            mx.eval(vel)
        return vel, new_video

    def infer(self, req: BackboneRequestMLX) -> mx.array:
        """Run one prefill or 3-latent-frame decode chunk. Returns `[1, 48, F, h, w]` float32."""
        prefill = req.mode == "prefill"
        if prefill:
            assert req.cond_video_latent is not None
            head = req.cond_video_latent
            grid = (req.resolution[0] // 16, req.resolution[1] // 16)
            if head.shape != (1, self.video_channels, 1, grid[0], grid[1]):
                raise ValueError(f"Expected head latent {(1, self.video_channels, 1, grid[0], grid[1])}, got {head.shape}")
            self._rng = np.random.default_rng(req.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            assert self.grid is not None and self._rng is not None
            grid = self.grid
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache

        caption = req.prompt[0].astype(mx.bfloat16) if req.prompt is not None else self.cached_caption
        assert caption is not None
        dac, audio = self._prepare_audio_slice(req.audio_ref, req.speech_cond, chunk)

        lh, lw = grid
        history_frames = sum(part.video[0].key.shape[0] for part in cache) // (lh * lw)
        history_audio = sum(part.audio[0].key.shape[0] for part in cache)

        history_rope = video_rotary_mlx([(history_frames, lh, lw)], 0, self.head_dim, mode="exp2")
        video_rope = video_rotary_mlx([(frames, lh, lw)], history_frames, self.head_dim, mode="exp2")
        audio_rope = temporal_rotary_mlx(history_audio, dac.shape[0], self.head_dim // 4, mode="exp2", interpolation=self.rope_interp)
        audio_history_rope = temporal_rotary_mlx(0, history_audio, self.head_dim // 4, mode="exp2", interpolation=self.rope_interp)

        caption_tokens = self.c_y_proj(caption)
        audio_tokens = _rms_norm(self.a_embed_lin(audio), self.a_embed_ln)
        conditions: list[ConditionsMLX] = []
        new_audio: list[KVMLX] = []
        for i, block in enumerate(self.blocks):
            hist_a = [part.audio[i] for part in cache]
            caption_tokens, audio_tokens, _, cond, raw_a = block.prepare_conditions(
                caption_tokens, audio_tokens, None, hist_a, audio_rope, audio_history_rope, None, None
            )
            conditions.append(cond)
            new_audio.append(raw_a)
        mx.eval(*(t for kv in new_audio for t in (kv.key, kv.value)))

        if prefill:
            # [1, 48, 1, lh, lw] -> [lh*lw, 48]
            head_tok = mx.transpose(head[0, :, 0].reshape(self.video_channels, -1), (1, 0)).astype(mx.bfloat16)
            _, new_video = self._forward_video(head_tok, 0, conditions, cache, video_rope, history_rope, write=True)
            video_out = head_tok.astype(mx.float32)
        else:
            noise = self._rng.standard_normal((frames * lh * lw, self.video_channels), dtype=np.float32)
            video = mx.array(noise, dtype=mx.float32)
            clean_sink = self.sink_clean and chunk < self.sink_chunks
            new_video = None
            for step in range(len(self.timesteps) - 1, 0, -1):
                s_t, t_t = self.timesteps[step - 1], self.timesteps[step]
                vel, maybe_kv = self._forward_video(
                    video.astype(mx.bfloat16), step, conditions, cache, video_rope, history_rope,
                    write=(not clean_sink and step == 1),
                )
                assert vel is not None
                video = video + vel * (s_t - t_t)
                if maybe_kv is not None:
                    new_video = maybe_kv
            if clean_sink:
                _, new_video = self._forward_video(
                    video.astype(mx.bfloat16), 0, conditions, cache, video_rope, history_rope, write=True
                )
            video_out = video

        assert new_video is not None
        cache = (*cache, ChunkKVMLX(new_video, new_audio))
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.cache = cache
        self.chunk_index = chunk + 1
        self.grid = grid
        self.cached_caption = caption

        out = video_out.reshape(frames, lh, lw, self.video_channels)
        out = mx.transpose(out, (3, 0, 1, 2))[None]  # [1, 48, F, lh, lw]
        mx.eval(out)
        return out
