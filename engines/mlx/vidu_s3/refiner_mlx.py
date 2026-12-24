"""Pure-MLX Vidu-S3 Avatar Dense Refiner (2x LatentUpscaler + 24-layer single-step t=0.5 DiT).

Key Apple Silicon optimizations:
1. 100% pure MLX execution (zero PyTorch <-> MLX round-trips).
2. Exact AdaLN folding for `(0.0, 0.5)` at load time: eliminates 6.48 GB of `adamod` weights
   (drops resident footprint from 16.75 GB -> 10.27 GB in Q8, or ~5.2 GB in Q4!).
3. Reads official signed INT8 checkpoints (`refiner/avatar/quantized`) directly OR pre-folded
   MLX affine Q8/Q4 checkpoints.
4. Exact per-frame deterministic SHA256 noise seeding (`astra-windowed-refiner-v1:{seed}:{idx}`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import CheckpointStore
from .backbone_mlx import (
    RotaryPhasesMLX,
    _QLinear,
    _rms_norm,
    _rms_res_compiled,
    _swiglu_act_compiled,
    _timestep_embedding,
    apply_rotary_mlx,
    load_linear_from_store,
    temporal_rotary_mlx,
    video_rotary_mlx,
)


def _group_norm_3d_bthwc(x: mx.array, weight: mx.array, bias: mx.array, num_groups: int = 32, eps: float = 1e-5) -> mx.array:
    # Matches PyTorch GroupNorm(32, C) on [B, C, T, H, W] -> in BTHWC reduce over (T, H, W, C//G)
    b, t, h, w, c = x.shape
    cpg = c // num_groups
    xf = x.astype(mx.float32).reshape(b, t, h, w, num_groups, cpg)
    mean = mx.mean(xf, axis=(1, 2, 3, 5), keepdims=True)
    var = mx.var(xf, axis=(1, 2, 3, 5), keepdims=True)
    y = (xf - mean) * mx.rsqrt(var + eps)
    y = y.reshape(b, t, h, w, c)
    return (y * weight.astype(mx.float32) + bias.astype(mx.float32)).astype(x.dtype)


def _bilinear_2x_bthwc(x: mx.array) -> mx.array:
    b, t, h, w, c = x.shape
    oh, ow = h * 2, w * 2

    def _axis(src: mx.array, in_len: int, out_len: int, axis: int) -> mx.array:
        coords = (mx.arange(out_len, dtype=mx.float32) + 0.5) * (in_len / out_len) - 0.5
        lo = mx.clip(mx.floor(coords).astype(mx.int32), 0, in_len - 1)
        hi = mx.clip(lo + 1, 0, in_len - 1)
        alpha = mx.clip(coords - lo.astype(mx.float32), 0.0, 1.0)
        shape = [1, 1, 1, 1, 1]
        shape[axis] = out_len
        alpha = alpha.reshape(shape)
        v_lo = mx.take(src, lo, axis=axis)
        v_hi = mx.take(src, hi, axis=axis)
        return v_lo + (v_hi - v_lo) * alpha

    y = _axis(x, h, oh, axis=2)
    return _axis(y, w, ow, axis=3)


class _UpscaleBlockMLX:
    def __init__(self, store: CheckpointStore, prefix: str) -> None:
        self.c1_w = mx.transpose(store.get_mlx(f"{prefix}.conv1.weight", dtype=mx.float32), (0, 2, 3, 4, 1))
        self.c1_b = store.get_mlx(f"{prefix}.conv1.bias", dtype=mx.float32)
        self.n1_w = store.get_mlx(f"{prefix}.norm1.weight", dtype=mx.float32)
        self.n1_b = store.get_mlx(f"{prefix}.norm1.bias", dtype=mx.float32)
        self.c2_w = mx.transpose(store.get_mlx(f"{prefix}.conv2.weight", dtype=mx.float32), (0, 2, 3, 4, 1))
        self.c2_b = store.get_mlx(f"{prefix}.conv2.bias", dtype=mx.float32)
        self.n2_w = store.get_mlx(f"{prefix}.norm2.weight", dtype=mx.float32)
        self.n2_b = store.get_mlx(f"{prefix}.norm2.bias", dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.conv3d(x, self.c1_w, padding=(1, 1, 1)) + self.c1_b
        h = nn.silu(_group_norm_3d_bthwc(h, self.n1_w, self.n1_b))
        h = mx.conv3d(h, self.c2_w, padding=(1, 1, 1)) + self.c2_b
        h = _group_norm_3d_bthwc(h, self.n2_w, self.n2_b)
        return nn.silu(x + h)


class _LatentUpscalerMLX:
    """Learned 2x spatial latent upscaler in pure MLX FP32."""

    def __init__(self, store: CheckpointStore, num_blocks: int) -> None:
        p = "upscaler"
        self.init_w = mx.transpose(store.get_mlx(f"{p}.initial_conv.weight", dtype=mx.float32), (0, 2, 3, 4, 1))
        self.init_b = store.get_mlx(f"{p}.initial_conv.bias", dtype=mx.float32)
        self.init_nw = store.get_mlx(f"{p}.initial_norm.weight", dtype=mx.float32)
        self.init_nb = store.get_mlx(f"{p}.initial_norm.bias", dtype=mx.float32)
        self.res_blocks = [_UpscaleBlockMLX(store, f"{p}.res_blocks.{i}") for i in range(num_blocks)]
        self.up_w = mx.transpose(store.get_mlx(f"{p}.upsampler.conv.weight", dtype=mx.float32), (0, 2, 3, 1))
        self.up_b = store.get_mlx(f"{p}.upsampler.conv.bias", dtype=mx.float32)
        self.post_blocks = [_UpscaleBlockMLX(store, f"{p}.post_upsample_res_blocks.{i}") for i in range(num_blocks)]
        self.final_w = mx.transpose(store.get_mlx(f"{p}.final_conv.weight", dtype=mx.float32), (0, 2, 3, 4, 1))
        self.final_b = store.get_mlx(f"{p}.final_conv.bias", dtype=mx.float32)

    def __call__(self, x_bcthw: mx.array) -> mx.array:
        # [B, C, T, H, W] -> [B, T, H, W, C]
        x = mx.transpose(x_bcthw.astype(mx.float32), (0, 2, 3, 4, 1))
        h = mx.conv3d(x, self.init_w, padding=(1, 1, 1)) + self.init_b
        h = nn.silu(_group_norm_3d_bthwc(h, self.init_nw, self.init_nb))
        for blk in self.res_blocks:
            h = blk(h)
        b, t, lh, lw, c = h.shape
        h2 = mx.conv2d(h.reshape(b * t, lh, lw, c), self.up_w, padding=1) + self.up_b
        # PixelShuffle(2): [BT, H, W, C, 2, 2] -> [BT, H, 2, W, 2, C] -> [B, T, 2H, 2W, C]
        h2 = h2.reshape(b * t, lh, lw, c, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(b, t, lh * 2, lw * 2, c)
        for blk in self.post_blocks:
            h2 = blk(h2)
        out = mx.conv3d(h2, self.final_w, padding=(1, 1, 1)) + self.final_b + _bilinear_2x_bthwc(x)
        return mx.transpose(out, (0, 4, 1, 2, 3))  # [B, C, T, 2H, 2W]


def _refiner_mod_split(x: mx.array, m0: mx.array, m1: mx.array, n_ref: int) -> mx.array:
    """Fused split RMSNorm*mod for [ref_frame | noisy_frames] without materializing [Nv, hidden]."""
    return mx.concatenate([
        mx.fast.rms_norm(x[:n_ref], m0, 1e-6),
        mx.fast.rms_norm(x[n_ref:], m1, 1e-6),
    ], axis=0)


def _refiner_res_split(x: mx.array, branch: mx.array, g0: mx.array, g1: mx.array, n_ref: int) -> mx.array:
    """Fused split residual + RMSNorm*gate for [ref_frame | noisy_frames]."""
    delta = mx.concatenate([
        mx.fast.rms_norm(branch[:n_ref], g0, 1e-6),
        mx.fast.rms_norm(branch[n_ref:], g1, 1e-6),
    ], axis=0)
    return x + delta


def _eval_refiner_adamod(t_emb: mx.array, mod_proj: _QLinear) -> mx.array:
    """Matches RefinerBlock.precompute_adaln: BF16 tanh, then +1 to scales in FP32."""
    out = mod_proj(nn.silu(t_emb)).reshape(4, -1)
    s0 = out[0].astype(mx.float32) + 1.0
    g0 = mx.tanh(out[1]).astype(mx.float32)
    s1 = out[2].astype(mx.float32) + 1.0
    g1 = mx.tanh(out[3]).astype(mx.float32)
    return mx.stack([s0, g0, s1, g1], axis=0)


class _RefinerBlockMLX:
    __slots__ = (
        "heads", "head_dim",
        "x_qkv", "x_proj", "a_qkv", "a_proj",
        "q_ln", "k_ln", "a_q_ln", "a_k_ln",
        "x_fc1", "x_fc2", "a_fc1", "a_fc2",
        "x_mod", "a_mod",
    )

    def __init__(
        self,
        store: CheckpointStore,
        idx: int,
        heads: int,
        head_dim: int,
        t_embs: list[mx.array] | None,
        bits: int,
        group_size: int,
    ) -> None:
        self.heads = heads
        self.head_dim = head_dim
        p = f"vidu_blocks.{idx}"

        self.x_qkv = load_linear_from_store(store, f"{p}.self_attention.x_qkv", default_bits=bits, default_group_size=group_size)
        self.x_proj = load_linear_from_store(store, f"{p}.self_attention.x_proj", default_bits=bits, default_group_size=group_size)
        self.a_qkv = load_linear_from_store(store, f"{p}.self_attention.a_qkv", default_bits=bits, default_group_size=group_size)
        self.a_proj = load_linear_from_store(store, f"{p}.self_attention.a_proj", default_bits=bits, default_group_size=group_size)

        self.q_ln = store.get_mlx(f"{p}.self_attention.q_layernorm.weight", dtype=mx.bfloat16)
        self.k_ln = store.get_mlx(f"{p}.self_attention.k_layernorm.weight", dtype=mx.bfloat16)
        self.a_q_ln = store.get_mlx(f"{p}.self_attention.a_q_layernorm.weight", dtype=mx.bfloat16)
        self.a_k_ln = store.get_mlx(f"{p}.self_attention.a_k_layernorm.weight", dtype=mx.bfloat16)

        self.x_fc1 = load_linear_from_store(store, f"{p}.x_mlp.linear_fc1", default_bits=bits, default_group_size=128)
        self.x_fc2 = load_linear_from_store(store, f"{p}.x_mlp.linear_fc2", default_bits=bits, default_group_size=group_size)
        self.a_fc1 = load_linear_from_store(store, f"{p}.a_mlp.linear_fc1", default_bits=bits, default_group_size=128)
        self.a_fc2 = load_linear_from_store(store, f"{p}.a_mlp.linear_fc2", default_bits=bits, default_group_size=group_size)

        if f"{p}.x_modulation" in store:
            self.x_mod = store.get_mlx(f"{p}.x_modulation", dtype=mx.bfloat16)
            self.a_mod = store.get_mlx(f"{p}.a_modulation", dtype=mx.bfloat16)
        else:
            assert t_embs is not None
            xm = load_linear_from_store(store, f"{p}.x_adamod.modulate_proj", default_bits=bits, default_group_size=group_size)
            self.x_mod = mx.stack([_eval_refiner_adamod(e, xm) for e in t_embs], axis=0).astype(mx.bfloat16)
            mx.eval(self.x_mod)
            del xm

            am = load_linear_from_store(store, f"{p}.a_adamod.modulate_proj", default_bits=bits, default_group_size=group_size)
            self.a_mod = _eval_refiner_adamod(t_embs[0], am).astype(mx.bfloat16)
            mx.eval(self.a_mod)
            del am

        mx.eval(
            self.x_qkv.weight, self.x_proj.weight, self.a_qkv.weight, self.a_proj.weight,
            self.x_fc1.weight, self.x_fc2.weight, self.a_fc1.weight, self.a_fc2.weight,
            self.x_mod, self.a_mod,
        )

    @staticmethod
    def _swiglu(fc1: _QLinear, fc2: _QLinear, x: mx.array) -> mx.array:
        return fc2(_swiglu_act_compiled(fc1(x)))

    def __call__(
        self,
        video: mx.array,     # [Nv, H] bf16
        audio: mx.array,     # [Na, H] bf16
        n_ref: int,          # number of leading tokens belonging to ref frame (selector==0)
        video_rope: RotaryPhasesMLX,
        audio_rope: RotaryPhasesMLX,
    ) -> tuple[mx.array, mx.array]:
        v_in = _refiner_mod_split(video, self.x_mod[0, 0], self.x_mod[1, 0], n_ref)
        a_in = mx.fast.rms_norm(audio, self.a_mod[0], 1e-6)

        nv = v_in.shape[0]
        qkv = self.x_qkv(v_in).reshape(nv, self.heads, 3, self.head_dim)
        q = apply_rotary_mlx(mx.fast.rms_norm(qkv[:, :, 0, :], self.q_ln, 1e-6), video_rope)
        k = apply_rotary_mlx(mx.fast.rms_norm(qkv[:, :, 1, :], self.k_ln, 1e-6), video_rope)
        v = qkv[:, :, 2, :]

        na = a_in.shape[0]
        aqkv = self.a_qkv(a_in).reshape(na, self.heads, 3, self.head_dim)
        aq = apply_rotary_mlx(mx.fast.rms_norm(aqkv[:, :, 0, :], self.a_q_ln, 1e-6), audio_rope)
        ak = apply_rotary_mlx(mx.fast.rms_norm(aqkv[:, :, 1, :], self.a_k_ln, 1e-6), audio_rope)
        av = aqkv[:, :, 2, :]

        # Joint attention over [video, audio] -> [1, H, Nv+Na, D]
        q_all = mx.transpose(mx.concatenate([q, aq], axis=0), (1, 0, 2))[None]
        k_all = mx.transpose(mx.concatenate([k, ak], axis=0), (1, 0, 2))[None]
        v_all = mx.transpose(mx.concatenate([v, av], axis=0), (1, 0, 2))[None]
        out = mx.fast.scaled_dot_product_attention(q_all, k_all, v_all, scale=self.head_dim ** -0.5)
        out = mx.transpose(out[0], (1, 0, 2)).reshape(nv + na, -1)

        vx = self.x_proj(out[:nv])
        ax = self.a_proj(out[nv:])

        video = _refiner_res_split(video, vx, self.x_mod[0, 1], self.x_mod[1, 1], n_ref)
        v_mlp_in = _refiner_mod_split(video, self.x_mod[0, 2], self.x_mod[1, 2], n_ref)
        video = _refiner_res_split(video, self._swiglu(self.x_fc1, self.x_fc2, v_mlp_in), self.x_mod[0, 3], self.x_mod[1, 3], n_ref)

        audio = _rms_res_compiled(audio, ax, self.a_mod[1])
        audio = _rms_res_compiled(audio, self._swiglu(self.a_fc1, self.a_fc2, mx.fast.rms_norm(audio, self.a_mod[2], 1e-6)), self.a_mod[3])
        return video, audio


class ViduS3RefinerMLX:
    """Pure-MLX Vidu-S3 Avatar Refiner with AdaLN folding."""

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
        self.rope_interp = float(self.cfg["rope_interpolate_factor"])
        self.upscaler_blocks = int(self.cfg.get("upscaler_blocks", 4))
        qcfg = self.cfg.get("quantization", {})
        self.bits = int(qcfg.get("bits", 8))
        self.group_size = int(qcfg.get("group_size", 64))

        with CheckpointStore(self.root) as store:
            self.patch_embed_lin = load_linear_from_store(store, "patch_embed.0", default_bits=self.bits, default_group_size=self.group_size)
            self.patch_embed_ln = store.get_mlx("patch_embed.1.weight", dtype=mx.float32)
            self.a_embed_lin = load_linear_from_store(store, "a_embed.0", default_bits=self.bits, default_group_size=self.group_size)
            self.a_embed_ln = store.get_mlx("a_embed.1.weight", dtype=mx.float32)
            self.final_lin = load_linear_from_store(store, "final_layer.linear", default_bits=self.bits, default_group_size=self.group_size)
            self.upscaler = _LatentUpscalerMLX(store, self.upscaler_blocks)

            t_embs = None
            if "final_layer.scale" in store:
                self.final_scale = store.get_mlx("final_layer.scale", dtype=mx.float32)
            else:
                tl1 = load_linear_from_store(store, "timestep_embed.linear1", default_bits=self.bits, default_group_size=self.group_size)
                tl2 = load_linear_from_store(store, "timestep_embed.linear2", default_bits=self.bits, default_group_size=self.group_size)
                t_embs = [_timestep_embedding(t, tl1, tl2, fp32_silu=False) for t in (0.0, 0.5)]
                mx.eval(*t_embs)
                del tl1, tl2
                fl_mod = load_linear_from_store(store, "final_layer.adaln_modulation.1", default_bits=self.bits, default_group_size=self.group_size)
                self.final_scale = mx.concatenate(
                    [1.0 + fl_mod(nn.silu(e)).astype(mx.float32) for e in t_embs],
                    axis=0,
                )
                mx.eval(self.final_scale)
                del fl_mod

            self.blocks = [
                _RefinerBlockMLX(store, i, self.num_heads, self.head_dim, t_embs, self.bits, self.group_size)
                for i in range(self.num_layers)
            ]

        mx.clear_cache()
        self.reset()

    def reset(self) -> None:
        self.previous_lr: mx.array | None = None
        self.dac_tail: mx.array | None = None
        self.next_start = 0

    def infer(
        self,
        video_latent: mx.array,      # [1, 48, T, lh, lw]
        audio_ref: mx.array,         # [1, 64, Ta]
        reference_latent: mx.array,  # [1, 48, 1, 2*lh, 2*lw]
        latent_start: int,
        seed: int = 42,
    ) -> mx.array:
        """Refine one backbone window to 2x latent resolution `[1, 48, T_out, 2*lh, 2*lw]`."""
        first = self.previous_lr is None
        if latent_start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {latent_start}")

        video = video_latent.astype(mx.float32)
        frames = video.shape[2]
        dac = audio_ref.astype(mx.bfloat16)
        audio = dac if self.dac_tail is None else mx.concatenate([self.dac_tail, dac], axis=-1)

        window = video if first else mx.concatenate([self.previous_lr, video], axis=2)
        first_new = latent_start + (1 if first else 0)

        state = self.upscaler(window)  # [1, 48, T_win, 2*lh, 2*lw] fp32
        # Replace frame 0 with HR reference latent
        ref_f = reference_latent.astype(mx.float32)
        new_frames = state[:, :, 1:, :, :]

        # Add deterministic per-frame noise at t=0.5
        noisy_parts = []
        for offset in range(new_frames.shape[2]):
            key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
            noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2 ** 63)
            rng = np.random.default_rng(noise_seed)
            frame = new_frames[0, :, offset]
            noise = mx.array(rng.standard_normal(frame.shape, dtype=np.float32))
            noisy_parts.append(0.5 * frame + 0.5 * noise)
        noisy_stack = mx.stack(noisy_parts, axis=1)[None]  # [1, 48, T_new, H, W]
        state_in = mx.concatenate([ref_f, noisy_stack], axis=2)

        _, _, f_tot, h_hr, w_hr = state_in.shape
        video_rope = video_rotary_mlx([(f_tot, h_hr, w_hr)], 0, self.head_dim, mode="exp")
        audio_rope = temporal_rotary_mlx(0, audio.shape[-1], self.head_dim // 4, mode="exp", interpolation=self.rope_interp)
        n_ref = h_hr * w_hr

        # [1, 48, T, H, W] -> [T*H*W, 48]
        v_tok = mx.transpose(state_in[0], (1, 2, 3, 0)).reshape(-1, self.video_channels).astype(mx.bfloat16)
        v_tok = _rms_norm(self.patch_embed_lin(v_tok), self.patch_embed_ln)
        a_tok = mx.transpose(audio[0], (1, 0)).astype(mx.bfloat16)
        a_tok = _rms_norm(self.a_embed_lin(a_tok), self.a_embed_ln)

        for block in self.blocks:
            v_tok, a_tok = block(v_tok, a_tok, n_ref, video_rope, audio_rope)

        fs0 = self.final_scale[0].astype(v_tok.dtype)
        fs1 = self.final_scale[1].astype(v_tok.dtype)
        vel = self.final_lin(_refiner_mod_split(v_tok, fs0, fs1, n_ref))
        vel = mx.transpose(vel.astype(mx.float32).reshape(f_tot, h_hr, w_hr, self.video_channels), (3, 0, 1, 2))[None]

        refined_new = noisy_stack - 0.5 * vel[:, :, 1:, :, :]
        out = mx.concatenate([ref_f, refined_new], axis=2) if first else refined_new

        self.previous_lr = video[:, :, -1:, :, :]
        self.dac_tail = dac[..., -2:]
        self.next_start = latent_start + frames
        mx.eval(out, self.previous_lr, self.dac_tail)
        return out
