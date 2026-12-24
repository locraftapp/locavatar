"""Pure-MLX H3 Audio VAE (32 kHz stereo, 40 Hz latents = 800 samples/latent).

Supports BOTH:
- Encoder (`encode`): `[2, L]` float32 32 kHz stereo PCM -> `[2, T, 32]` whitened latents
  (used for RefA2V driving audio and RefA2VA reference voice audio).
- BigVGAN Decoder (`decode`): `[2, T, 32]` -> `[2, T*800]` float32 32 kHz stereo PCM
  (used for RefA2VA generated audio).
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import AlignedSafetensorsFile


def _extract_audio_stats(sf: AlignedSafetensorsFile) -> tuple[np.ndarray, np.ndarray]:
    if "latents_mean" in sf and "latents_std" in sf:
        return (
            np.asarray(sf.get_mlx("latents_mean", dtype=mx.float32)),
            np.asarray(sf.get_mlx("latents_std", dtype=mx.float32)),
        )
    meta_str = sf.metadata.get("minimax_h3_audio_vae", "")
    if meta_str:
        obj = json.loads(meta_str)
        if "latents_mean" in obj and "latents_std" in obj:
            return np.array(obj["latents_mean"], dtype=np.float32), np.array(obj["latents_std"], dtype=np.float32)
    raise KeyError(f"Could not find audio latents_mean/latents_std in {sf.path}")


class H3AudioVAEMLX:
    """Pure-MLX MiniMax-H3 Audio VAE (encoder + BigVGAN decoder)."""

    def __init__(self, weights_path: str | Path) -> None:
        self.path = Path(weights_path)
        self._sf = AlignedSafetensorsFile(self.path)
        self.mean, self.std = _extract_audio_stats(self._sf)
        self._cache: dict[str, mx.array] = {}

    def close(self) -> None:
        self._cache.clear()
        if getattr(self, "_sf", None) is not None:
            self._sf.close()
            self._sf = None

    def _w(self, name: str) -> mx.array:
        if name not in self._cache:
            assert self._sf is not None
            self._cache[name] = self._sf.get_mlx(name, dtype=mx.float32)
        return self._cache[name]

    def _conv1d(self, x_nlc: mx.array, name: str, stride: int = 1, padding: int = 0, dilation: int = 1) -> mx.array:
        assert self._sf is not None
        w = mx.transpose(self._w(f"{name}.weight"), (0, 2, 1))  # [O, I, K] -> [O, K, I]
        y = mx.conv1d(x_nlc, w, stride=stride, padding=padding, dilation=dilation)
        if f"{name}.bias" in self._sf:
            y = y + self._w(f"{name}.bias")
        return y

    def _conv_transpose1d(self, x_nlc: mx.array, name: str, stride: int, padding: int) -> mx.array:
        assert self._sf is not None
        # PyTorch ConvTranspose1d weight is [I, O, K]; MLX conv_transpose1d expects [O, K, I]
        w = mx.transpose(self._w(f"{name}.weight"), (1, 2, 0))
        y = mx.conv_transpose1d(x_nlc, w, stride=stride, padding=padding)
        if f"{name}.bias" in self._sf:
            y = y + self._w(f"{name}.bias")
        return y

    def _snake1d(self, x_nlc: mx.array, name: str) -> mx.array:
        a = self._w(f"{name}.alpha").reshape(1, 1, -1)
        s = mx.sin(a * x_nlc)
        return x_nlc + (s * s) / (a + 1e-9)

    def _alias_free_snake(self, x_nlc: mx.array, name: str) -> mx.array:
        """Exact match to `up_snake` + `down_filter` in `h3_conv.cu`."""
        b, length, c = x_nlc.shape
        alpha = mx.exp(self._w(f"{name}.act.alpha")).reshape(1, 1, c)
        beta = mx.exp(self._w(f"{name}.act.beta")).reshape(1, 1, c)
        uf = self._w(f"{name}.upsample.filter").reshape(12)  # [12]
        df = self._w(f"{name}.downsample.lowpass.filter").reshape(12)  # [12]

        # 2x polyphase upsample matching:
        # pos in [0..2L-1]: sum_{k=0..11, (pos+15-k)%2==0} x[clip((pos+15-k)/2 - 5, 0, L-1)] * uf[k] * 2
        # Even pos (2*m): k odd (1,3,5,7,9,11), j = m + 7 - (k+1)/2 - 5 = m + 2 - (k+1)/2 -> offsets +1, 0, -1, -2, -3, -4 (wait: let's compute exact!)
        # For pos = 2m: p = 2m + 15 - k even -> k odd: k = 1,3,5,7,9,11 -> p/2 - 5 = m + 2 - (k-1)//2 -> m+2, m+1, m, m-1, m-2, m-3
        # For pos = 2m+1: p = 2m + 16 - k even -> k even: k = 0,2,4,6,8,10 -> p/2 - 5 = m + 3 - k//2 -> m+3, m+2, m+1, m, m-1, m-2
        # Use depthwise conv1d on replicate-padded x!
        # Replicate pad left by 3, right by 3 -> length + 6
        x_pad = mx.concatenate([
            mx.repeat(x_nlc[:, :1, :], 3, axis=1),
            x_nlc,
            mx.repeat(x_nlc[:, -1:, :], 3, axis=1),
        ], axis=1)  # [B, L+6, C]
        # For even output at index m (pad offset = m+3): samples at m-3..m+2 = pad[m : m+6], weights reversed: uf[11,9,7,5,3,1] * 2
        # For odd output at index m (pad offset = m+3): samples at m-2..m+3 = pad[m+1 : m+7], weights reversed: uf[10,8,6,4,2,0] * 2
        w_even = (uf[1::2][::-1] * 2.0).reshape(1, 6, 1)  # [1, 6, 1]
        w_odd = (uf[0::2][::-1] * 2.0).reshape(1, 6, 1)
        # Apply across channels by reshaping [B, L+6, C] -> [B*C, L+6, 1]
        xc = mx.transpose(x_pad, (0, 2, 1)).reshape(b * c, length + 6, 1)
        y_even = mx.conv1d(xc[:, :-1, :], w_even, stride=1, padding=0)  # [B*C, L, 1]
        y_odd = mx.conv1d(xc[:, 1:, :], w_odd, stride=1, padding=0)    # [B*C, L, 1]
        up = mx.stack([y_even, y_odd], axis=2).reshape(b, c, length * 2).transpose(0, 2, 1)  # [B, 2L, C]

        # SnakeBeta
        s = mx.sin(alpha * up)
        up = up + (s * s) / (beta + 1e-9)

        # Downsample lowpass: pos in [0..L-1], sum_{k=0..11} up[clip(2*pos + k - 5, 0, 2L-1)] * df[k]
        up_pad = mx.concatenate([
            mx.repeat(up[:, :1, :], 5, axis=1),
            up,
            mx.repeat(up[:, -1:, :], 6, axis=1),
        ], axis=1)  # [B, 2L+11, C]
        uc = mx.transpose(up_pad, (0, 2, 1)).reshape(b * c, 2 * length + 11, 1)
        w_down = df.reshape(1, 12, 1)
        down = mx.conv1d(uc, w_down, stride=2, padding=0)  # [B*C, L, 1]
        return down.reshape(b, c, length).transpose(0, 2, 1)

    def encode(self, pcm_2l: np.ndarray) -> np.ndarray:
        """Encode `[2, L]` float32 32 kHz stereo PCM -> `[2, ceil(L/800), 32]` float32 latents."""
        assert pcm_2l.ndim == 2 and pcm_2l.shape[0] == 2
        length = pcm_2l.shape[1]
        padded = ((length + 799) // 800) * 800
        if padded > length:
            pcm = np.pad(pcm_2l, ((0, 0), (0, padded - length))).astype(np.float32)
        else:
            pcm = pcm_2l.astype(np.float32)

        # [2, L, 1]
        h = mx.array(pcm[:, :, None], dtype=mx.float32)
        h = self._conv1d(h, "encoder.block.0", stride=1, padding=3)
        rates = (2, 4, 4, 5, 5)
        dilations = (1, 3, 9)
        for stage, rate in enumerate(rates):
            pfx = f"encoder.block.{stage + 1}.block"
            for j, dil in enumerate(dilations):
                name = f"{pfx}.{j}.block"
                y = self._conv1d(self._snake1d(h, f"{name}.0"), f"{name}.1", stride=1, padding=3 * dil, dilation=dil)
                y = self._conv1d(self._snake1d(y, f"{name}.2"), f"{name}.3", stride=1, padding=0)
                h = h + y
            h = self._conv1d(self._snake1d(h, f"{pfx}.3"), f"{pfx}.4", stride=rate, padding=(rate + 1) // 2)
            mx.eval(h)
        h = self._conv1d(self._snake1d(h, "encoder.block.6"), "encoder.block.7", stride=1, padding=1)
        # h is [2, T, 2048]
        t = h.shape[1]
        rows = h.reshape(2 * t, 2048)

        def _ln(x: mx.array, name: str) -> mx.array:
            return mx.fast.layer_norm(x, self._w(f"{name}.weight"), self._w(f"{name}.bias"), 1e-5)

        def _lin(x: mx.array, name: str) -> mx.array:
            assert self._sf is not None
            y = x @ self._w(f"{name}.weight").T
            if f"{name}.bias" in self._sf:
                y = y + self._w(f"{name}.bias")
            return y

        qkv = _lin(_ln(rows, "pre_block.norm1"), "pre_block.attn.qkv")
        qkv_b = mx.concatenate([
            self._w("pre_block.attn.q_bias"),
            self._w("pre_block.attn.zero_k_bias"),
            self._w("pre_block.attn.v_bias"),
        ], axis=0)
        qkv = (qkv + qkv_b).reshape(2, t, 6144)

        # audio_posterior_attention: [2, T, 6144] -> Q/K/V [2, 8, T, 256] -> causal SDPA -> pool [2*T, 32]
        q = qkv[:, :, :2048].reshape(2, t, 8, 256).transpose(0, 2, 1, 3)
        k = qkv[:, :, 2048:4096].reshape(2, t, 8, 256).transpose(0, 2, 1, 3)
        v = qkv[:, :, 4096:].reshape(2, t, 8, 256).transpose(0, 2, 1, 3)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=256.0 ** -0.5, mask="causal")
        # [2, 8, T, 256] -> [2, T, 8, 32, 8] -> mean over (2, 4) -> [2*T, 32]
        pooled = mx.mean(att.transpose(0, 2, 1, 3).reshape(2, t, 8, 32, 8), axis=(2, 4)).reshape(2 * t, 32)
        attn_out = _lin(pooled, "pre_block.attn.proj")

        z = _lin(_ln(rows, "pre_block.norm3"), "pre_block.proj") + attn_out
        m = _ln(_ln(z, "pre_block.norm2"), "pre_block.mlp.norm")
        prod = nn.gelu_approx(_lin(m, "pre_block.mlp.w0")) * _lin(m, "pre_block.mlp.w1")
        z = (z + _lin(prod, "pre_block.mlp.w2")).reshape(2, t, 32)

        post = self._conv1d(z, "mean_proj", stride=1, padding=0)  # [2, T, 32]
        mx.eval(post)
        arr = np.asarray(post, dtype=np.float32)
        return (arr - self.mean) / self.std

    def decode(self, latents_2tc: np.ndarray) -> np.ndarray:
        """Decode `[2, T, 32]` whitened latents -> `[2, T*800]` float32 32 kHz stereo PCM."""
        assert latents_2tc.ndim == 3 and latents_2tc.shape[0] == 2 and latents_2tc.shape[2] == 32
        x = mx.array(latents_2tc * self.std + self.mean, dtype=mx.float32)  # [2, T, 32]
        h = self._conv1d(x, "dec_in_proj", stride=1, padding=0)
        h = self._conv1d(h, "decoder.conv_pre", stride=1, padding=3)

        rates = (5, 5, 2, 2, 2, 2, 2)
        kernels = (9, 9, 4, 4, 4, 4, 4)
        reskernels = (3, 7, 11)
        dilations = (1, 3, 5)
        for stage, (r, k) in enumerate(zip(rates, kernels)):
            h = self._conv_transpose1d(h, f"decoder.ups.{stage}.0", stride=r, padding=(k - r) // 2)
            acc = None
            for branch, rk in enumerate(reskernels):
                bx = h
                pfx = f"decoder.resblocks.{stage * 3 + branch}"
                for j, dil in enumerate(dilations):
                    y = self._alias_free_snake(bx, f"{pfx}.activations.{j * 2}")
                    y = self._conv1d(y, f"{pfx}.convs1.{j}", stride=1, padding=(rk * dil - dil) // 2, dilation=dil)
                    y = self._alias_free_snake(y, f"{pfx}.activations.{j * 2 + 1}")
                    y = self._conv1d(y, f"{pfx}.convs2.{j}", stride=1, padding=rk // 2)
                    bx = bx + y
                acc = bx if acc is None else (acc + bx)
            h = acc * (1.0 / 3.0)  # type: ignore[operator]
            mx.eval(h)
        h = self._conv1d(self._alias_free_snake(h, "decoder.activation_post"), "decoder.conv_post", stride=1, padding=3)
        h = mx.clip(h[:, :, 0], -1.0, 1.0)
        mx.eval(h)
        return np.asarray(h, dtype=np.float32)
