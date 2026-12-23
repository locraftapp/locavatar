"""Pure-MLX WearAct-480p Causal DiT (Wan2.2-TI2V-5B based).

100% algorithmic parity with `engines/nvidia/wearact/native/src/wearact_dit.cpp`:
- `dim=3072`, `ffn_dim=14336`, `num_heads=24`, `head_dim=128`, `num_layers=30`
- `in_dim=48`, `out_dim=48`, `freq_dim=256`, `text_dim=4096`, `text_len=512`
- `local_attn_size=4`, `num_frame_per_block=2`, `timestep_shift=5.0`, `pin_first_chunk=True`
- Supports pre-quantized MLX affine Q4/Q8 (`g64`) checkpoints as well as direct FP8 E4M3
  (optionally on-the-fly MLX quantized) safetensors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.fp8_utils import MLXLinearLayer, load_linear_from_store
from ..common.safetensors_io import CheckpointStore


@dataclass
class WearActDiTConfig:
    dim: int = 3072
    ffn_dim: int = 14336
    num_heads: int = 24
    head_dim: int = 128
    num_layers: int = 30
    in_dim: int = 48
    out_dim: int = 48
    freq_dim: int = 256
    text_dim: int = 4096
    text_len: int = 512
    local_attn_size: int = 4
    num_frame_per_block: int = 2
    timestep_shift: float = 5.0
    pin_first_chunk: bool = True


def _layer_norm_no_affine(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) * (xf - mean), axis=-1, keepdims=True)
    return ((xf - mean) * mx.rsqrt(var + eps)).astype(x.dtype)


def _layer_norm_affine(x: mx.array, w: mx.array, b: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) * (xf - mean), axis=-1, keepdims=True)
    xn = (xf - mean) * mx.rsqrt(var + eps)
    return (xn * w.astype(mx.float32) + b.astype(mx.float32)).astype(x.dtype)


def _rms_norm_full(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * rms * w.astype(mx.float32)).astype(x.dtype)


def _apply_rope_interleaved(x_shd: mx.array, cos_s64: mx.array, sin_s64: mx.array) -> mx.array:
    """Apply complex RoPE on interleaved `(even, odd)` pairs of `[S, H, 128]`."""
    s, h, d = x_shd.shape
    xf = x_shd.astype(mx.float32).reshape(s, h, d // 2, 2)
    x0 = xf[..., 0]
    x1 = xf[..., 1]
    cs = cos_s64[:, None, :]  # [S, 1, 64]
    sn = sin_s64[:, None, :]
    o0 = x0 * cs - x1 * sn
    o1 = x0 * sn + x1 * cs
    return mx.stack([o0, o1], axis=-1).reshape(s, h, d).astype(x_shd.dtype)


def _patchify_1x2x2_fchw(lat_fchw: mx.array) -> mx.array:
    """`[F, C, H_lat, W_lat]` -> `[F * H_p * W_p, C * 4]` with inner layout `c*4 + q*2 + r`."""
    f, c, h, w = lat_fchw.shape
    hp, wp = h // 2, w // 2
    x = lat_fchw.reshape(f, c, hp, 2, wp, 2)
    x = x.transpose(0, 2, 4, 1, 3, 5)  # [F, hp, wp, C, 2, 2]
    return x.reshape(f * hp * wp, c * 4)


def _unpatchify_1x2x2_fchw(head_out: mx.array, f: int, c: int, lat_h: int, lat_w: int) -> mx.array:
    """`[F * H_p * W_p, 4 * C]` (inner layout `(q*2 + r)*C + c`) -> `[F, C, H_lat, W_lat]`."""
    hp, wp = lat_h // 2, lat_w // 2
    x = head_out.reshape(f, hp, wp, 2, 2, c)
    x = x.transpose(0, 5, 1, 3, 2, 4)  # [F, C, hp, 2, wp, 2]
    return x.reshape(f, c, lat_h, lat_w)


class _WearActBlock:
    __slots__ = (
        "modulation",
        "norm3_w",
        "norm3_b",
        "sa_norm_q",
        "sa_norm_k",
        "ca_norm_q",
        "ca_norm_k",
        "sa_qkv",
        "sa_o",
        "ca_q",
        "ca_k",
        "ca_v",
        "ca_o",
        "ffn_0",
        "ffn_2",
    )

    def __init__(self, store: CheckpointStore, idx: int, dtype: mx.Dtype, quant_fp8_bits: int | None) -> None:
        p = f"model.blocks.{idx}"
        self.modulation = store.get_mlx(f"{p}.modulation", dtype=dtype).reshape(6, -1)
        self.norm3_w = store.get_mlx(f"{p}.norm3.weight", dtype=dtype).reshape(-1)
        self.norm3_b = store.get_mlx(f"{p}.norm3.bias", dtype=dtype).reshape(-1)
        self.sa_norm_q = store.get_mlx(f"{p}.self_attn.norm_q.weight", dtype=dtype).reshape(-1)
        self.sa_norm_k = store.get_mlx(f"{p}.self_attn.norm_k.weight", dtype=dtype).reshape(-1)
        self.ca_norm_q = store.get_mlx(f"{p}.cross_attn.norm_q.weight", dtype=dtype).reshape(-1)
        self.ca_norm_k = store.get_mlx(f"{p}.cross_attn.norm_k.weight", dtype=dtype).reshape(-1)

        self.sa_qkv = load_linear_from_store(store, f"{p}.self_attn.qkv", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.sa_o = load_linear_from_store(store, f"{p}.self_attn.o", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ca_q = load_linear_from_store(store, f"{p}.cross_attn.q", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ca_k = load_linear_from_store(store, f"{p}.cross_attn.k", dtype=dtype, quantize_fp8_on_load_bits=None)
        self.ca_v = load_linear_from_store(store, f"{p}.cross_attn.v", dtype=dtype, quantize_fp8_on_load_bits=None)
        self.ca_o = load_linear_from_store(store, f"{p}.cross_attn.o", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ffn_0 = load_linear_from_store(store, f"{p}.ffn.0", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ffn_2 = load_linear_from_store(store, f"{p}.ffn.2", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)


class WearActDiTMLX:
    """Pure-MLX WearAct-480p streaming DiT."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        cfg: WearActDiTConfig | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        quant_fp8_bits: int | None = 4,
    ) -> None:
        self.cfg = cfg or WearActDiTConfig()
        self.dtype = dtype
        self.ckpt_path = Path(ckpt_path)
        self._build_scheduler_tables()

        with CheckpointStore(self.ckpt_path) as store:
            self.patch_embed = load_linear_from_store(store, "model.patch_embedding", dtype=dtype)
            self.text_emb_0 = load_linear_from_store(store, "model.text_embedding.0", dtype=dtype)
            self.text_emb_2 = load_linear_from_store(store, "model.text_embedding.2", dtype=dtype)
            self.time_emb_0 = load_linear_from_store(store, "model.time_embedding.0", dtype=dtype)
            self.time_emb_2 = load_linear_from_store(store, "model.time_embedding.2", dtype=dtype)
            self.time_proj = load_linear_from_store(store, "model.time_projection.1", dtype=dtype)
            self.head_linear = load_linear_from_store(store, "model.head.head", dtype=dtype)
            self.head_mod = store.get_mlx("model.head.modulation", dtype=dtype).reshape(2, -1)

            self.blocks: list[_WearActBlock] = []
            for i in range(self.cfg.num_layers):
                blk = _WearActBlock(store, i, dtype=dtype, quant_fp8_bits=quant_fp8_bits)
                self.blocks.append(blk)

        self._precompute_time_embeddings()
        mx.eval(self.head_mod)

        # Resolution-dependent caches
        self.lat_h = 0
        self.lat_w = 0
        self.h_p = 0
        self.w_p = 0
        self.frame_seqlen = 0
        self.num_ref = 0
        self.sink_tokens = 0
        self.physical_cache_frames = 0
        self.physical_cache_tokens = 0
        self.local_end_tokens = 0
        self.global_end_tokens = 0

        self.rope_cos: mx.array | None = None
        self.rope_sin: mx.array | None = None
        self.kv_k: list[mx.array | None] = []
        self.kv_v: list[mx.array | None] = []
        self.kv_k_roped_cache: list[mx.array | None] = []
        self.ca_k_cache: list[mx.array] = []
        self.ca_v_cache: list[mx.array] = []

    def _build_scheduler_tables(self) -> None:
        n = 1000
        shift = float(self.cfg.timestep_shift)
        self.sched_sigmas: list[float] = []
        self.sched_timesteps: list[float] = []
        for i in range(n):
            s = 1.0 - float(i) / float(n)
            shifted = (shift * s) / (1.0 + (shift - 1.0) * s)
            self.sched_sigmas.append(shifted)
            self.sched_timesteps.append(shifted * 1000.0)

    def sigma_for_timestep(self, timestep: int) -> float:
        target = float(timestep)
        best_idx = 0
        best_dist = abs(self.sched_timesteps[0] - target)
        for i in range(1, len(self.sched_timesteps)):
            d = abs(self.sched_timesteps[i] - target)
            if d < best_dist:
                best_dist = d
                best_idx = i
        return float(self.sched_sigmas[best_idx])

    def schedule(self, first_chunk: bool) -> list[int]:
        raw = [1000, 750, 500, 250] if first_chunk else [1000, 500]
        warped: list[int] = []
        for t in raw:
            idx = 1000 - t
            val = self.sched_timesteps[idx] if 0 <= idx < len(self.sched_timesteps) else 0.0
            warped.append(int(val))
        return warped

    def _precompute_time_embeddings(self) -> None:
        ts_list = [0, 250, 500, 750, 1000]
        for t in self.schedule(True) + self.schedule(False):
            if t not in ts_list:
                ts_list.append(t)

        half = self.cfg.freq_dim // 2
        i_idx = np.arange(half, dtype=np.float64)
        inv = np.power(10000.0, -i_idx / float(half))
        sin_rows = []
        for t in ts_list:
            ang = float(t) * inv
            row = np.concatenate([np.cos(ang), np.sin(ang)]).astype(np.float32)
            sin_rows.append(row)
        t_sin = mx.array(np.stack(sin_rows, axis=0)).astype(self.dtype)
        h1 = nn.silu(self.time_emb_0(t_sin))
        emb = self.time_emb_2(h1)  # [NT, C]
        proj = self.time_proj(nn.silu(emb)).reshape(len(ts_list), 6, self.cfg.dim)  # [NT, 6, C]
        mx.eval(emb, proj)

        self.time_cache: dict[int, tuple[mx.array, mx.array]] = {}
        for idx, t in enumerate(ts_list):
            self.time_cache[t] = (emb[idx], proj[idx])  # (e_head [C], e_proj [6, C])

    def _build_rope_table(self, max_f: int) -> None:
        c_t, c_h, c_w = 22, 21, 21
        d_t, d_h, d_w = 44, 42, 42
        ft = 1.0 / np.power(10000.0, (2.0 * np.arange(c_t, dtype=np.float64)) / d_t)
        fh = 1.0 / np.power(10000.0, (2.0 * np.arange(c_h, dtype=np.float64)) / d_h)
        fw = 1.0 / np.power(10000.0, (2.0 * np.arange(c_w, dtype=np.float64)) / d_w)

        f_pos = (np.arange(max_f, dtype=np.float64) - float(self.num_ref))[:, None, None, None]
        y_pos = np.arange(self.h_p, dtype=np.float64)[None, :, None, None]
        x_pos = np.arange(self.w_p, dtype=np.float64)[None, None, :, None]

        ang_t = np.broadcast_to(f_pos * ft[None, None, None, :], (max_f, self.h_p, self.w_p, c_t))
        ang_h = np.broadcast_to(y_pos * fh[None, None, None, :], (max_f, self.h_p, self.w_p, c_h))
        ang_w = np.broadcast_to(x_pos * fw[None, None, None, :], (max_f, self.h_p, self.w_p, c_w))
        ang = np.concatenate([ang_t, ang_h, ang_w], axis=-1).reshape(max_f * self.frame_seqlen, 64)

        self.rope_cos = mx.array(np.cos(ang).astype(np.float32))
        self.rope_sin = mx.array(np.sin(ang).astype(np.float32))
        mx.eval(self.rope_cos, self.rope_sin)

    def prepare(self, lat_h: int, lat_w: int, num_ref_frames: int = 1) -> None:
        if self.lat_h == lat_h and self.lat_w == lat_w and self.num_ref == num_ref_frames and self.rope_cos is not None:
            self.reset_kv_cache()
            return
        self.lat_h = lat_h
        self.lat_w = lat_w
        self.h_p = lat_h // 2
        self.w_p = lat_w // 2
        self.frame_seqlen = self.h_p * self.w_p
        self.num_ref = num_ref_frames

        pin = self.cfg.num_frame_per_block if self.cfg.pin_first_chunk else 0
        self.sink_tokens = (self.num_ref + pin) * self.frame_seqlen
        self.physical_cache_frames = self.num_ref + pin + self.cfg.local_attn_size
        self.physical_cache_tokens = self.physical_cache_frames * self.frame_seqlen

        self._build_rope_table(self.physical_cache_frames + 2 * self.cfg.num_frame_per_block + 4)
        self.reset_kv_cache()

    def reset_kv_cache(self) -> None:
        self.local_end_tokens = 0
        self.global_end_tokens = 0
        self.kv_k = [None] * self.cfg.num_layers
        self.kv_v = [None] * self.cfg.num_layers
        self.kv_k_roped_cache = [None] * self.cfg.num_layers

    def set_prompt_embeds(self, prompt_embeds: mx.array) -> None:
        """Encode `[512, 4096]` prompt_embeds -> per-layer cross-attention K/V cache `[1, H, 512, 128]`."""
        x = prompt_embeds.astype(self.dtype)
        if x.ndim == 3:
            x = x[0]
        h = nn.gelu_approx(self.text_emb_0(x))
        ctx = self.text_emb_2(h)  # [T, C]
        t_len = int(ctx.shape[0])
        nh, hd = self.cfg.num_heads, self.cfg.head_dim

        self.ca_k_cache = []
        self.ca_v_cache = []
        for blk in self.blocks:
            k = _rms_norm_full(blk.ca_k(ctx), blk.ca_norm_k).reshape(1, t_len, nh, hd).transpose(0, 2, 1, 3)
            v = blk.ca_v(ctx).reshape(1, t_len, nh, hd).transpose(0, 2, 1, 3)
            self.ca_k_cache.append(k)
            self.ca_v_cache.append(v)
        mx.eval(*self.ca_k_cache, *self.ca_v_cache)

    def _run_block(
        self,
        li: int,
        x: mx.array,
        e_frame: mx.array,
        cos_q: mx.array,
        sin_q: mx.array,
        *,
        is_commit: bool,
        step_idx: int,
        roll_cache: bool,
        write_offset: int,
        num_evicted: int,
    ) -> mx.array:
        b = self.blocks[li]
        c = self.cfg.dim
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        fl = self.frame_seqlen
        s = int(x.shape[0])
        num_f = s // fl
        scale_attn = hd ** -0.5

        # e_frame: [num_f, 6, C], b.modulation: [6, C]
        mod = e_frame + b.modulation[None, :, :]  # [num_f, 6, C]
        # Reshape x to [num_f, fl, C] for per-frame AdaLN
        xf = x.reshape(num_f, fl, c)
        h1 = _layer_norm_no_affine(xf)
        h1 = (h1 * (1.0 + mod[:, 1:2, :]) + mod[:, 0:1, :]).reshape(s, c)

        qkv = b.sa_qkv(h1)  # [S, 3*C]
        q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
        q_n = _rms_norm_full(q_raw, b.sa_norm_q).reshape(s, nh, hd)
        k_n = _rms_norm_full(k_raw, b.sa_norm_k).reshape(s, nh, hd)
        v_shd = v_raw.reshape(s, nh, hd)

        q_roped = _apply_rope_interleaved(q_n, cos_q, sin_q)
        k_cur_roped = _apply_rope_interleaved(k_n, cos_q, sin_q)

        if is_commit:
            # Update persistent raw K / V cache with sink pinning + rolling window
            if self.kv_k[li] is None:
                self.kv_k[li] = k_n
                self.kv_v[li] = v_shd
            elif roll_cache:
                sink_k = self.kv_k[li][: self.sink_tokens]
                sink_v = self.kv_v[li][: self.sink_tokens]
                keep_start = self.sink_tokens + num_evicted
                tail_k = self.kv_k[li][keep_start : self.local_end_tokens]
                tail_v = self.kv_v[li][keep_start : self.local_end_tokens]
                self.kv_k[li] = mx.concatenate([sink_k, tail_k, k_n], axis=0)
                self.kv_v[li] = mx.concatenate([sink_v, tail_v, v_shd], axis=0)
            else:
                self.kv_k[li] = mx.concatenate([self.kv_k[li], k_n], axis=0)
                self.kv_v[li] = mx.concatenate([self.kv_v[li], v_shd], axis=0)
            self.kv_k_roped_cache[li] = None

            if li == self.cfg.num_layers - 1:
                return x

            q_bhsd = q_roped[None, ...].transpose(0, 2, 1, 3)
            k_bhsd = k_cur_roped[None, ...].transpose(0, 2, 1, 3)
            v_bhsd = v_shd[None, ...].transpose(0, 2, 1, 3)
        else:
            # Denoise: attend to [cached_tokens, current S]
            cached_tok = self.local_end_tokens
            if cached_tok > 0 and self.kv_k[li] is not None:
                if step_idx == 0 or self.kv_k_roped_cache[li] is None:
                    assert self.rope_cos is not None and self.rope_sin is not None
                    self.kv_k_roped_cache[li] = _apply_rope_interleaved(
                        self.kv_k[li], self.rope_cos[:cached_tok], self.rope_sin[:cached_tok]
                    )
                k_all = mx.concatenate([self.kv_k_roped_cache[li], k_cur_roped], axis=0)
                v_all = mx.concatenate([self.kv_v[li], v_shd], axis=0)
            else:
                k_all = k_cur_roped
                v_all = v_shd
            q_bhsd = q_roped[None, ...].transpose(0, 2, 1, 3)
            k_bhsd = k_all[None, ...].transpose(0, 2, 1, 3)
            v_bhsd = v_all[None, ...].transpose(0, 2, 1, 3)

        sa_out = mx.fast.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, scale=scale_attn)
        sa_out = sa_out.transpose(0, 2, 1, 3).reshape(s, c)
        sa_proj = b.sa_o(sa_out).reshape(num_f, fl, c)

        # x += sa_proj * gate2
        xf = xf + sa_proj * mod[:, 2:3, :]

        # Cross-attention
        x_ln3 = _layer_norm_affine(xf.reshape(s, c), b.norm3_w, b.norm3_b)
        ca_q = _rms_norm_full(b.ca_q(x_ln3), b.ca_norm_q).reshape(1, s, nh, hd).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(
            ca_q, self.ca_k_cache[li], self.ca_v_cache[li], scale=scale_attn
        )
        ca_out = ca_out.transpose(0, 2, 1, 3).reshape(s, c)
        ca_proj = b.ca_o(ca_out).reshape(num_f, fl, c)
        xf = xf + ca_proj

        # FFN
        h2 = _layer_norm_no_affine(xf)
        h2 = (h2 * (1.0 + mod[:, 4:5, :]) + mod[:, 3:4, :]).reshape(s, c)
        ffn_h = nn.gelu_approx(b.ffn_0(h2))
        ffn_out = b.ffn_2(ffn_h).reshape(num_f, fl, c)
        xf = xf + ffn_out * mod[:, 5:6, :]
        return xf.reshape(s, c)

    def commit_reference(self, ref_latent_fchw: mx.array) -> None:
        self._commit_frames(ref_latent_fchw, roll_cache=False)
        s = self.num_ref * self.frame_seqlen
        self.local_end_tokens += s
        self.global_end_tokens += s

    def commit_chunk(self, clean_x_fchw: mx.array, start_frame: int) -> None:
        s = self.cfg.num_frame_per_block * self.frame_seqlen
        roll = (self.local_end_tokens + s) > self.physical_cache_tokens
        self._commit_frames(clean_x_fchw, roll_cache=roll)
        self.global_end_tokens = (start_frame + self.cfg.num_frame_per_block) * self.frame_seqlen
        self.local_end_tokens = self.physical_cache_tokens if roll else (self.local_end_tokens + s)

    def _commit_frames(self, clean_x_fchw: mx.array, *, roll_cache: bool) -> None:
        num_frames = int(clean_x_fchw.shape[0])
        s = num_frames * self.frame_seqlen
        patches = _patchify_1x2x2_fchw(clean_x_fchw.astype(self.dtype))
        x = self.patch_embed(patches)

        _, e_zero_proj = self.time_cache[0]
        e_frame = mx.broadcast_to(e_zero_proj[None, :, :], (num_frames, 6, self.cfg.dim))
        assert self.rope_cos is not None and self.rope_sin is not None
        cos_q = self.rope_cos[:s]
        sin_q = self.rope_sin[:s]

        write_offset = (self.physical_cache_tokens - s) if roll_cache else self.local_end_tokens
        num_evicted = (self.local_end_tokens + s - self.physical_cache_tokens) if roll_cache else 0

        for li in range(self.cfg.num_layers):
            x = self._run_block(
                li,
                x,
                e_frame,
                cos_q,
                sin_q,
                is_commit=True,
                step_idx=0,
                roll_cache=roll_cache,
                write_offset=write_offset,
                num_evicted=num_evicted,
            )
        mx.eval(*[k for k in self.kv_k if k is not None], *[v for v in self.kv_v if v is not None])

    def denoise_step(
        self,
        noisy_x_fchw: mx.array,
        src_y_fchw: mx.array,
        timestep: int,
        step_idx: int,
    ) -> mx.array:
        blk = self.cfg.num_frame_per_block
        fl = self.frame_seqlen
        blk_tok = blk * fl

        p_noisy = _patchify_1x2x2_fchw(noisy_x_fchw.astype(self.dtype))
        p_src = _patchify_1x2x2_fchw(src_y_fchw.astype(self.dtype))
        x = self.patch_embed(mx.concatenate([p_noisy, p_src], axis=0))  # [2*blk_tok, C]

        e_noisy_head, e_noisy_proj = self.time_cache[timestep]
        _, e_zero_proj = self.time_cache[0]
        e_frame = mx.concatenate(
            [
                mx.broadcast_to(e_noisy_proj[None, :, :], (blk, 6, self.cfg.dim)),
                mx.broadcast_to(e_zero_proj[None, :, :], (blk, 6, self.cfg.dim)),
            ],
            axis=0,
        )

        cached_frames = self.local_end_tokens // fl
        assert self.rope_cos is not None and self.rope_sin is not None
        off = cached_frames * fl
        c_seg = self.rope_cos[off : off + blk_tok]
        s_seg = self.rope_sin[off : off + blk_tok]
        cos_cur = mx.concatenate([c_seg, c_seg], axis=0)
        sin_cur = mx.concatenate([s_seg, s_seg], axis=0)

        for li in range(self.cfg.num_layers):
            x = self._run_block(
                li,
                x,
                e_frame,
                cos_cur,
                sin_cur,
                is_commit=False,
                step_idx=step_idx,
                roll_cache=False,
                write_offset=0,
                num_evicted=0,
            )

        # CausalHead on noisy span [0..blk_tok-1]
        x_noisy = x[:blk_tok].reshape(blk, fl, self.cfg.dim)
        xn = _layer_norm_no_affine(x_noisy)
        e0 = self.head_mod[0] + e_noisy_head
        e1 = self.head_mod[1] + e_noisy_head
        h_in = (xn * (1.0 + e1[None, None, :]) + e0[None, None, :]).reshape(blk_tok, self.cfg.dim)
        head_out = self.head_linear(h_in)
        flow = _unpatchify_1x2x2_fchw(head_out, blk, self.cfg.out_dim, self.lat_h, self.lat_w)
        sigma_t = self.sigma_for_timestep(timestep)
        x0 = (noisy_x_fchw.astype(mx.float32) - sigma_t * flow.astype(mx.float32)).astype(self.dtype)
        mx.eval(x0)
        return x0
