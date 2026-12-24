"""Pure-MLX Loxi-Edit Dual-Expert Causal DiT (Wan2.1 1.3B High + Low Noise).

100% algorithmic parity with `engines/nvidia/loxi-edit/native/src/loxi_dit.cpp`:
- `dim=1536`, `ffn_dim=8960`, `num_heads=12`, `head_dim=128`, `num_layers=30`
- `in_dim=16`, `out_dim=16`, `freq_dim=256`, `text_len=512`
- 4-step schedule: `kTimesteps = [1000.0, 937.5, 833.3333, 625.0, 0.0]`
  (High expert for steps 0, 1; Low expert for steps 2, 3)
- Exact Visual-ID 3D RoPE (`vid_id=2` ref, `vid_id=0` generated, `vid_id=1` cond)
- Exact lossless compressed Cross-Attention (collapsing trailing identical text padding
  tokens into 1 token with `+ln(512 - u)` attention bias)
- Exact Stage-Local shared KV cache (`sink_even`, `sink_odd`, rolling 6-frame history)
"""
from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.fp8_utils import MLXLinearLayer, load_linear_from_store
from ..common.safetensors_io import CheckpointStore
from ..wearact.dit_mlx import (
    _apply_rope_interleaved,
    _layer_norm_affine,
    _layer_norm_no_affine,
    _rms_norm_full,
)


K_DIM = 1536
K_FFN_DIM = 8960
K_NUM_HEADS = 12
K_HEAD_DIM = 128
K_NUM_LAYERS = 30
K_IN_DIM = 16
K_OUT_DIM = 16
K_FREQ_DIM = 256
K_TEXT_LEN = 512
K_TIMESTEPS = (1000.0, 937.5, 833.3333, 625.0, 0.0)


def _patchify_1x2x2_cfhw(lat_cfhw: mx.array) -> mx.array:
    """`[C, F, H_lat, W_lat]` -> `[F * H_p * W_p, C * 4]` (inner layout `c*4 + q*2 + r`)."""
    c, f, h, w = lat_cfhw.shape
    hp, wp = h // 2, w // 2
    x = lat_cfhw.reshape(c, f, hp, 2, wp, 2)
    x = x.transpose(1, 2, 4, 0, 3, 5)  # [F, hp, wp, C, 2, 2]
    return x.reshape(f * hp * wp, c * 4)


def _unpatchify_1x2x2_cfhw(head_out: mx.array, c: int, f: int, lat_h: int, lat_w: int) -> mx.array:
    """`[F * H_p * W_p, 4 * C]` (inner layout `(q*2 + r)*C + c`) -> `[C, F, H_lat, W_lat]`."""
    hp, wp = lat_h // 2, lat_w // 2
    x = head_out.reshape(f, hp, wp, 2, 2, c)
    x = x.transpose(5, 0, 1, 3, 2, 4)  # [C, F, hp, 2, wp, 2]
    return x.reshape(c, f, lat_h, lat_w)


class _LoxiBlock:
    __slots__ = (
        "sa_qkv",
        "sa_o",
        "sa_norm_q",
        "sa_norm_k",
        "ca_q",
        "ca_o",
        "ca_norm_q",
        "ca_k_bhsd",
        "ca_v_bhsd",
        "ca_mask",
        "norm3_w",
        "norm3_b",
        "ffn_0",
        "ffn_2",
        "modulation",
    )

    def __init__(self, store: CheckpointStore, idx: int, dtype: mx.Dtype, quant_fp8_bits: int | None) -> None:
        p = f"blocks.{idx}"
        self.sa_qkv = load_linear_from_store(store, f"{p}.self_attn.qkv", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.sa_o = load_linear_from_store(store, f"{p}.self_attn.o", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.sa_norm_q = store.get_mlx(f"{p}.self_attn.norm_q.weight", dtype=dtype).reshape(-1)
        self.sa_norm_k = store.get_mlx(f"{p}.self_attn.norm_k.weight", dtype=dtype).reshape(-1)

        self.ca_q = load_linear_from_store(store, f"{p}.cross_attn.q", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ca_o = load_linear_from_store(store, f"{p}.cross_attn.o", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ca_norm_q = store.get_mlx(f"{p}.cross_attn.norm_q.weight", dtype=dtype).reshape(-1)

        # Lossless compression of trailing identical cross-attn text padding tokens
        k_np = store.get_numpy(f"{p}.cross_attn.k_cache")
        v_np = store.get_numpy(f"{p}.cross_attn.v_cache")
        k_full = store.get_mlx(f"{p}.cross_attn.k_cache", dtype=dtype)
        v_full = store.get_mlx(f"{p}.cross_attn.v_cache", dtype=dtype)

        self.ca_mask: mx.array | None = None
        if k_np.ndim == 2 and k_np.shape[0] == K_TEXT_LEN and k_np.shape[1] == K_DIM:
            u = K_TEXT_LEN - 1
            k_last = k_np[K_TEXT_LEN - 1]
            v_last = v_np[K_TEXT_LEN - 1]
            while u > 0 and np.array_equal(k_np[u - 1], k_last) and np.array_equal(v_np[u - 1], v_last):
                u -= 1
            n_unique = u + 1
            if n_unique <= 64:
                pad_logw = math.log(float(K_TEXT_LEN - u))
                k_sub = k_full[:n_unique]
                v_sub = v_full[:n_unique]
                self.ca_k_bhsd = k_sub.reshape(1, n_unique, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
                self.ca_v_bhsd = v_sub.reshape(1, n_unique, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
                mask_np = np.zeros((1, 1, 1, n_unique), dtype=np.float32)
                mask_np[0, 0, 0, n_unique - 1] = pad_logw
                self.ca_mask = mx.array(mask_np).astype(dtype)
            else:
                self.ca_k_bhsd = k_full.reshape(1, K_TEXT_LEN, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
                self.ca_v_bhsd = v_full.reshape(1, K_TEXT_LEN, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
        else:
            t_len = int(k_full.shape[0])
            self.ca_k_bhsd = k_full.reshape(1, t_len, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
            self.ca_v_bhsd = v_full.reshape(1, t_len, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)

        self.norm3_w = store.get_mlx(f"{p}.norm3.weight", dtype=dtype).reshape(-1)
        self.norm3_b = store.get_mlx(f"{p}.norm3.bias", dtype=dtype).reshape(-1)
        self.ffn_0 = load_linear_from_store(store, f"{p}.ffn.0", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.ffn_2 = load_linear_from_store(store, f"{p}.ffn.2", dtype=dtype, quantize_fp8_on_load_bits=quant_fp8_bits)
        self.modulation = store.get_mlx(f"{p}.modulation", dtype=dtype).reshape(6, K_DIM)


class _StageModel:
    def __init__(
        self,
        path: Path,
        timesteps: tuple[float, float],
        dtype: mx.Dtype,
        quant_fp8_bits: int | None,
    ) -> None:
        with CheckpointStore(path) as store:
            self.patch_embed = load_linear_from_store(store, "patch_embedding", dtype=dtype)
            self.time_emb_0 = load_linear_from_store(store, "time_embedding.0", dtype=dtype)
            self.time_emb_2 = load_linear_from_store(store, "time_embedding.2", dtype=dtype)
            self.time_proj = load_linear_from_store(store, "time_projection.1", dtype=dtype)
            self.head_linear = load_linear_from_store(store, "head.head", dtype=dtype)
            self.head_mod = store.get_mlx("head.modulation", dtype=dtype).reshape(2, K_DIM)
            self.blocks = [_LoxiBlock(store, i, dtype, quant_fp8_bits) for i in range(K_NUM_LAYERS)]

        # Precompute the 2 timestep embeddings for this stage
        half = K_FREQ_DIM // 2
        inv = np.power(10000.0, -np.arange(half, dtype=np.float64) / float(half))
        rows = []
        for t in timesteps:
            ang = float(t) * inv
            rows.append(np.concatenate([np.cos(ang), np.sin(ang)]).astype(np.float32))
        t_sin = mx.array(np.stack(rows, axis=0)).astype(dtype)
        h1 = nn.silu(self.time_emb_0(t_sin))
        emb = self.time_emb_2(h1)  # [2, K_DIM]
        proj = self.time_proj(nn.silu(emb)).reshape(2, 6, K_DIM)
        mx.eval(emb, proj, self.head_mod)
        self.e_head = (emb[0], emb[1])
        self.e_proj = (proj[0], proj[1])


class LoxiDiTMLX:
    """Pure-MLX Loxi-Edit Dual-Expert Causal DiT."""

    def __init__(
        self,
        high_path: str | Path,
        low_path: str | Path,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        quant_fp8_bits: int | None = 8,
    ) -> None:
        self.dtype = dtype
        self.high = _StageModel(Path(high_path), (K_TIMESTEPS[0], K_TIMESTEPS[1]), dtype, quant_fp8_bits)
        self.low = _StageModel(Path(low_path), (K_TIMESTEPS[2], K_TIMESTEPS[3]), dtype, quant_fp8_bits)

        self.lat_h = 0
        self.lat_w = 0
        self.h_p = 0
        self.w_p = 0
        self.frame_len = 0
        self.rope_tbl: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []

        # Per-stage (0=high, 1=low) per-layer KV caches
        self.shared_k: list[list[mx.array | None]] = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.shared_v: list[list[mx.array | None]] = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_even_k: list[list[mx.array | None]] = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_even_v: list[list[mx.array | None]] = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_odd_v: list[list[mx.array | None]] = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]

    def _build_rope_tables(self) -> None:
        c_t, c_h, c_w, c_tot = 22, 21, 21, 64
        d_t, d_h, d_w, d_full = 44, 42, 42, 128
        ft = 1.0 / np.power(10000.0, 2.0 * np.arange(c_t, dtype=np.float64) / d_t)
        fh = 1.0 / np.power(10000.0, 2.0 * np.arange(c_h, dtype=np.float64) / d_h)
        fw = 1.0 / np.power(10000.0, 2.0 * np.arange(c_w, dtype=np.float64) / d_w)
        fid = 1.0 / np.power(10000.0, 2.0 * np.arange(c_tot, dtype=np.float64) / d_full)

        yy = np.arange(self.h_p, dtype=np.float64)[:, None, None]
        xx = np.arange(self.w_p, dtype=np.float64)[None, :, None]

        def make_frame(t_idx: int, vid_id: int) -> tuple[np.ndarray, np.ndarray]:
            at = np.broadcast_to(
                (float(t_idx) * ft + float(vid_id) * fid[:c_t])[None, None, :],
                (self.h_p, self.w_p, c_t),
            )
            ah = np.broadcast_to(
                yy * fh[None, None, :] + float(vid_id) * fid[None, None, c_t : c_t + c_h],
                (self.h_p, self.w_p, c_h),
            )
            aw = np.broadcast_to(
                xx * fw[None, None, :] + float(vid_id) * fid[None, None, c_t + c_h :],
                (self.h_p, self.w_p, c_w),
            )
            ang = np.concatenate([at, ah, aw], axis=-1).reshape(self.frame_len, c_tot)
            return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

        def pack_frames(specs: list[tuple[int, int]]) -> tuple[mx.array, mx.array]:
            cs, ss = zip(*(make_frame(t, vid) for t, vid in specs))
            c_arr = mx.array(np.concatenate(cs, axis=0))
            s_arr = mx.array(np.concatenate(ss, axis=0))
            mx.eval(c_arr, s_arr)
            return c_arr, s_arr

        self.rope_tbl = []
        # start_idx == 0: [ref(0,2), gen(0,0), gen(1,0), cond(0,1), cond(1,1)]
        c0, s0 = pack_frames([(0, 2), (0, 0), (1, 0), (0, 1), (1, 1)])
        self.rope_tbl.append((c0, s0, c0, s0))

        # start_idx in 1..5
        for ri in range(1, 6):
            cq, sq = pack_frames([(ri, 0), (ri, 1)])
            k_specs = [(0, 2)] + [(t, 0) for t in range(ri + 1)] + [(ri, 1)]
            ck, sk = pack_frames(k_specs)
            self.rope_tbl.append((cq, sq, ck, sk))
        # start_idx == 6 reuses 5
        self.rope_tbl.append(self.rope_tbl[5])

    def prepare(self, lat_h: int, lat_w: int) -> None:
        if self.lat_h == lat_h and self.lat_w == lat_w and self.rope_tbl:
            self.reset_kv_cache()
            return
        self.lat_h = lat_h
        self.lat_w = lat_w
        self.h_p = lat_h // 2
        self.w_p = lat_w // 2
        self.frame_len = self.h_p * self.w_p
        self._build_rope_tables()
        self.reset_kv_cache()

    def reset_kv_cache(self) -> None:
        self.shared_k = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.shared_v = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_even_k = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_even_v = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]
        self.sink_odd_v = [[None] * K_NUM_LAYERS, [None] * K_NUM_LAYERS]

    def _forward_step(self, step_idx: int, start_idx: int, f_total: int, input_cfhw: mx.array) -> mx.array:
        mdl = self.high if step_idx < 2 else self.low
        sub_ti = step_idx & 1
        stage = step_idx >> 1
        is_even = sub_ti == 0

        e_head = mdl.e_head[sub_ti]
        e6 = mdl.e_proj[sub_ti]  # [6, K_DIM]
        fl = self.frame_len
        sink_tok = 2 * fl
        s_q = f_total * fl
        cos_q, sin_q, cos_k, sin_k = self.rope_tbl[min(start_idx, 6)]
        scale_attn = K_HEAD_DIM ** -0.5

        x = mdl.patch_embed(_patchify_1x2x2_cfhw(input_cfhw.astype(self.dtype)))  # [S_q, K_DIM]

        for li in range(K_NUM_LAYERS):
            b = mdl.blocks[li]
            mod = e6 + b.modulation  # [6, K_DIM]

            h1 = _layer_norm_no_affine(x)
            h1 = h1 * (1.0 + mod[1:2]) + mod[0:1]

            qkv = b.sa_qkv(h1)
            q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)
            q_n = _rms_norm_full(q_raw, b.sa_norm_q).reshape(s_q, K_NUM_HEADS, K_HEAD_DIM)
            k_n = _rms_norm_full(k_raw, b.sa_norm_k).reshape(s_q, K_NUM_HEADS, K_HEAD_DIM)
            v_n = v_raw.reshape(s_q, K_NUM_HEADS, K_HEAD_DIM)

            q_roped = _apply_rope_interleaved(q_n, cos_q, sin_q)

            if start_idx == 0:
                k_roped = _apply_rope_interleaved(k_n, cos_k, sin_k)
                if is_even:
                    self.sink_even_k[stage][li] = k_roped[:sink_tok]
                    self.sink_even_v[stage][li] = v_n[:sink_tok]
                else:
                    # shared_k holds [odd_sink_roped (2*FL), raw_frame2 (1*FL)]
                    self.shared_k[stage][li] = mx.concatenate([k_roped[:sink_tok], k_n[sink_tok : 3 * fl]], axis=0)
                    self.sink_odd_v[stage][li] = v_n[:sink_tok]
                    self.shared_v[stage][li] = mx.concatenate([v_n[:sink_tok], v_n[sink_tok : 3 * fl]], axis=0)
                v_attn = v_n
            elif start_idx >= 6:
                sk = self.shared_k[stage][li]
                sv = self.shared_v[stage][li]
                assert sk is not None and sv is not None
                if is_even:
                    # Shift history frames [3..6] -> [2..5] and append new 2 frames at [6..7]
                    hist_k = sk[3 * fl : 7 * fl]
                    hist_v = sv[3 * fl : 7 * fl]
                    sk_new = mx.concatenate([sk[:sink_tok], hist_k, k_n], axis=0)
                    sv_new = mx.concatenate([sv[:sink_tok], hist_v, v_n], axis=0)
                    self.shared_k[stage][li] = sk_new
                    self.shared_v[stage][li] = sv_new
                    sink_k = self.sink_even_k[stage][li]
                    sink_v = self.sink_even_v[stage][li]
                else:
                    # Keep [2..5], overwrite [6..7] with new 2 frames
                    sk_new = mx.concatenate([sk[: 6 * fl], k_n], axis=0)
                    sv_new = mx.concatenate([sv[: 6 * fl], v_n], axis=0)
                    self.shared_k[stage][li] = sk_new
                    self.shared_v[stage][li] = sv_new
                    sink_k = sk_new[:sink_tok]
                    sink_v = self.sink_odd_v[stage][li]
                assert sink_k is not None and sink_v is not None
                tail_k_roped = _apply_rope_interleaved(sk_new[sink_tok:], cos_k[sink_tok:], sin_k[sink_tok:])
                k_roped = mx.concatenate([sink_k, tail_k_roped], axis=0)
                v_attn = mx.concatenate([sink_v, sv_new[sink_tok:]], axis=0)
            else:
                sk = self.shared_k[stage][li]
                sv = self.shared_v[stage][li]
                assert sk is not None and sv is not None
                prefix_tok = (1 + start_idx) * fl
                sk_new = mx.concatenate([sk[:prefix_tok], k_n], axis=0)
                sv_new = mx.concatenate([sv[:prefix_tok], v_n], axis=0)
                self.shared_k[stage][li] = sk_new
                self.shared_v[stage][li] = sv_new

                sink_k = self.sink_even_k[stage][li] if is_even else sk_new[:sink_tok]
                sink_v = self.sink_even_v[stage][li] if is_even else self.sink_odd_v[stage][li]
                assert sink_k is not None and sink_v is not None
                tail_k_roped = _apply_rope_interleaved(sk_new[sink_tok:], cos_k[sink_tok:], sin_k[sink_tok:])
                k_roped = mx.concatenate([sink_k, tail_k_roped], axis=0)
                v_attn = mx.concatenate([sink_v, sv_new[sink_tok:]], axis=0)

            q_bhsd = q_roped[None, ...].transpose(0, 2, 1, 3)
            k_bhsd = k_roped[None, ...].transpose(0, 2, 1, 3)
            v_bhsd = v_attn[None, ...].transpose(0, 2, 1, 3)
            sa_out = mx.fast.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, scale=scale_attn)
            sa_out = sa_out.transpose(0, 2, 1, 3).reshape(s_q, K_DIM)
            x = x + b.sa_o(sa_out) * mod[2:3]

            # Cross-attention
            x_ln3 = _layer_norm_affine(x, b.norm3_w, b.norm3_b)
            ca_q = _rms_norm_full(b.ca_q(x_ln3), b.ca_norm_q).reshape(1, s_q, K_NUM_HEADS, K_HEAD_DIM).transpose(0, 2, 1, 3)
            ca_out = mx.fast.scaled_dot_product_attention(
                ca_q, b.ca_k_bhsd, b.ca_v_bhsd, scale=scale_attn, mask=b.ca_mask
            )
            ca_out = ca_out.transpose(0, 2, 1, 3).reshape(s_q, K_DIM)
            x = x + b.ca_o(ca_out)

            # FFN
            h2 = _layer_norm_no_affine(x)
            h2 = h2 * (1.0 + mod[4:5]) + mod[3:4]
            x = x + b.ffn_2(nn.gelu_approx(b.ffn_0(h2))) * mod[5:6]

        # Head -> unpatchify [16, f_total, H_lat, W_lat]
        xn = _layer_norm_no_affine(x)
        h_in = xn * (1.0 + (mdl.head_mod[1:2] + e_head[None, :])) + (mdl.head_mod[0:1] + e_head[None, :])
        head_out = mdl.head_linear(h_in)
        npred = _unpatchify_1x2x2_cfhw(head_out, K_OUT_DIM, f_total, self.lat_h, self.lat_w)
        mx.eval(npred)
        return npred

    def run_chunk(
        self,
        cid: int,
        ref_lat: mx.array,
        cond_lat: mx.array,
        noise0: mx.array,
        eps_steps: list[mx.array],
    ) -> mx.array:
        """Run 4 denoising steps for chunk `cid`, returning clean latent `[16, f, H_lat, W_lat]`."""
        start_idx = 0 if cid == 0 else min(cid + 1, 6)
        f = 2 if cid == 0 else 1
        f_total = 5 if cid == 0 else 2
        lat_cur = noise0.astype(self.dtype)

        for i in range(4):
            if cid == 0:
                inp = mx.concatenate([ref_lat, lat_cur, cond_lat], axis=1)  # [16, 5, H, W]
                lat_off = 1
            else:
                inp = mx.concatenate([lat_cur, cond_lat], axis=1)  # [16, 2, H, W]
                lat_off = 0

            npred_full = self._forward_step(i, start_idx, f_total, inp)
            npred = npred_full[:, lat_off : lat_off + f, :, :]

            sigma = K_TIMESTEPS[i] / 1000.0
            sigma_next = K_TIMESTEPS[i + 1] / 1000.0
            x0 = lat_cur.astype(mx.float32) - npred.astype(mx.float32) * sigma
            if sigma_next > 0.0:
                lat_cur = ((1.0 - sigma_next) * x0 + sigma_next * eps_steps[i].astype(mx.float32)).astype(self.dtype)
            else:
                lat_cur = x0.astype(self.dtype)

        mx.eval(lat_cur)
        return lat_cur
