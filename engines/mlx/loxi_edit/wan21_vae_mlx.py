"""Pure-MLX Wan2.1 Causal 3D VAE (full 96-ch & LightVAE 24-ch) for Loxi-Edit.

Matches `engines/nvidia/loxi-edit/native/src/wan21_vae.cpp` with exact `CACHE_T=2`
causal Conv3d state and hybrid encoder/decoder support (`lightvaew2_1_bf16.safetensors`
and/or `wan21_vae_bf16.safetensors`).
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import CheckpointStore
from ..vidu_s3.video_vae_mlx import (
    CACHE_T,
    _AttnBlock,
    _CausalConv3d,
    _Conv2dBTHWC,
    _ResBlock,
    _cache_conv3d,
    _nearest_2x_bthwc,
    _rms_norm_channel,
)


WAN21_MEAN = [
    -0.7571, -0.7089, -0.9113,  0.1075, -0.1745,  0.9653, -0.1517,  1.5508,
     0.4134, -0.0715,  0.5517, -0.3632, -0.1922, -0.9497,  0.2503, -0.2921,
]
WAN21_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]


class _Wan21Downsample:
    def __init__(self, get_w, prefix: str, temporal: bool) -> None:
        self.temporal = temporal
        self.resample = _Conv2dBTHWC(
            get_w(f"{prefix}.resample.1.weight"),
            get_w(f"{prefix}.resample.1.bias"),
            stride=(2, 2),
            pad_mode="asym",
        )
        self.time_conv = (
            _CausalConv3d(
                get_w(f"{prefix}.time_conv.weight"),
                get_w(f"{prefix}.time_conv.bias"),
                stride=(2, 1, 1),
                padding=(0, 0, 0),
            )
            if temporal
            else None
        )

    def __call__(self, x: mx.array, feat_cache: list, feat_idx: list[int]) -> mx.array:
        y = self.resample(x)
        if not self.temporal or self.time_conv is None:
            return y
        idx = feat_idx[0]
        feat_idx[0] += 1
        prev = feat_cache[idx]
        if prev is None:
            feat_cache[idx] = y[:, -1:, :, :, :]
            return y
        y_cat = mx.concatenate([prev[:, -1:, :, :, :], y], axis=1)
        feat_cache[idx] = y[:, -1:, :, :, :]
        return self.time_conv(y_cat)


class _Wan21Upsample:
    def __init__(self, get_w, prefix: str, temporal: bool) -> None:
        self.temporal = temporal
        self.resample = _Conv2dBTHWC(
            get_w(f"{prefix}.resample.1.weight"),
            get_w(f"{prefix}.resample.1.bias"),
            stride=(1, 1),
            pad_mode="same",
        )
        self.time_conv = (
            _CausalConv3d(
                get_w(f"{prefix}.time_conv.weight"),
                get_w(f"{prefix}.time_conv.bias"),
                stride=(1, 1, 1),
                padding=(1, 0, 0),
            )
            if temporal
            else None
        )

    def __call__(self, x: mx.array, feat_cache: list, feat_idx: list[int]) -> mx.array:
        cur = x
        if self.temporal and self.time_conv is not None:
            idx = feat_idx[0]
            feat_idx[0] += 1
            slot = feat_cache[idx]
            if slot is None:
                feat_cache[idx] = "Rep"
            else:
                t_in = int(cur.shape[1])
                if t_in < 2:
                    if slot == "Rep":
                        new_c = mx.concatenate([mx.zeros_like(cur), cur], axis=1)
                    else:
                        new_c = mx.concatenate([slot[:, -1:, :, :, :], cur], axis=1)
                else:
                    new_c = cur[:, -CACHE_T:, :, :, :]
                if slot == "Rep":
                    tc_out = self.time_conv(cur, None)
                else:
                    tc_out = self.time_conv(cur, slot)
                feat_cache[idx] = new_c
                b, t, h, w, c2 = tc_out.shape
                c = c2 // 2
                cur = tc_out.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        up = _nearest_2x_bthwc(cur)
        return self.resample(up)


class Wan21StreamingVAEMLX:
    """Pure-MLX causal Wan2.1 VAE supporting full (96-ch) & LightVAE (24-ch) hybrid setups."""

    def __init__(
        self,
        enc_path: str | Path,
        dec_path: str | Path | None = None,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.dtype = dtype
        enc_p = Path(enc_path)
        dec_p = Path(dec_path) if dec_path is not None else enc_p

        self.mean = mx.array(WAN21_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, 16)
        self.std = mx.array(WAN21_STD, dtype=mx.float32).reshape(1, 1, 1, 1, 16)
        self.inv_std = 1.0 / self.std

        enc_sd: dict[str, mx.array] = {}
        dec_sd: dict[str, mx.array] = {}
        with CheckpointStore(enc_p) as sf_enc:
            for k in sf_enc.keys():
                if k.startswith("encoder.") or k.startswith("conv1."):
                    enc_sd[k] = sf_enc.get_mlx(k, dtype=dtype)
                if dec_p == enc_p and (k.startswith("decoder.") or k.startswith("conv2.")):
                    dec_sd[k] = sf_enc.get_mlx(k, dtype=dtype)
        if dec_p != enc_p:
            with CheckpointStore(dec_p) as sf_dec:
                for k in sf_dec.keys():
                    if k.startswith("decoder.") or k.startswith("conv2."):
                        dec_sd[k] = sf_dec.get_mlx(k, dtype=dtype)

        def get_e(k: str) -> mx.array:
            return enc_sd[k]

        def get_d(k: str) -> mx.array:
            return dec_sd[k]

        self.enc_dim = int(enc_sd["encoder.conv1.weight"].shape[0])
        self.dec_dim = int(dec_sd["decoder.head.2.weight"].shape[1])

        # --- Encoder ---
        self.enc_conv1 = _CausalConv3d(get_e("encoder.conv1.weight"), get_e("encoder.conv1.bias"), padding=(1, 1, 1))
        self.enc_layers: list = []
        for i in range(11):
            pfx = f"encoder.downsamples.{i}"
            if i == 2:
                self.enc_layers.append(("down", _Wan21Downsample(get_e, pfx, temporal=False)))
            elif i in (5, 8):
                self.enc_layers.append(("down", _Wan21Downsample(get_e, pfx, temporal=True)))
            else:
                has_sc = f"{pfx}.shortcut.weight" in enc_sd
                self.enc_layers.append(("res", _ResBlock(get_e, pfx, has_shortcut=has_sc)))
        self.enc_mid0 = _ResBlock(get_e, "encoder.middle.0", has_shortcut=False)
        self.enc_mid1 = _AttnBlock(get_e, "encoder.middle.1")
        self.enc_mid2 = _ResBlock(get_e, "encoder.middle.2", has_shortcut=False)
        self.enc_head_g = get_e("encoder.head.0.gamma").reshape(-1)
        self.enc_head_conv = _CausalConv3d(get_e("encoder.head.2.weight"), get_e("encoder.head.2.bias"), padding=(1, 1, 1))
        self.conv1 = _CausalConv3d(get_e("conv1.weight"), get_e("conv1.bias"), padding=(0, 0, 0))

        # --- Decoder ---
        self.conv2 = _CausalConv3d(get_d("conv2.weight"), get_d("conv2.bias"), padding=(0, 0, 0))
        self.dec_conv1 = _CausalConv3d(get_d("decoder.conv1.weight"), get_d("decoder.conv1.bias"), padding=(1, 1, 1))
        self.dec_mid0 = _ResBlock(get_d, "decoder.middle.0", has_shortcut=False)
        self.dec_mid1 = _AttnBlock(get_d, "decoder.middle.1")
        self.dec_mid2 = _ResBlock(get_d, "decoder.middle.2", has_shortcut=False)
        self.dec_layers: list = []
        for i in range(15):
            pfx = f"decoder.upsamples.{i}"
            if i in (3, 7):
                self.dec_layers.append(("up", _Wan21Upsample(get_d, pfx, temporal=True)))
            elif i == 11:
                self.dec_layers.append(("up", _Wan21Upsample(get_d, pfx, temporal=False)))
            else:
                has_sc = f"{pfx}.shortcut.weight" in dec_sd
                self.dec_layers.append(("res", _ResBlock(get_d, pfx, has_shortcut=has_sc)))
        self.dec_head_g = get_d("decoder.head.0.gamma").reshape(-1)
        self.dec_head_conv = _CausalConv3d(get_d("decoder.head.2.weight"), get_d("decoder.head.2.bias"), padding=(1, 1, 1))

        mx.eval(*enc_sd.values(), *dec_sd.values())
        self.clear_all_caches()

    def clear_encode_cache(self) -> None:
        self._enc_cache: list = [None] * 40

    def clear_decode_cache(self) -> None:
        self._dec_cache: list = [None] * 40

    def clear_all_caches(self) -> None:
        self.clear_encode_cache()
        self.clear_decode_cache()

    def encode_u8_to_latent(self, rgb_u8: np.ndarray) -> mx.array:
        """Encode `[T_pix, H, W, 3]` uint8 -> `[16, T_lat, H//8, W//8]` bfloat16 (CFHW)."""
        x = (mx.array(rgb_u8, dtype=mx.float32) * (2.0 / 255.0) - 1.0).astype(self.dtype)[None, ...]
        idx = [0]
        fc = self._enc_cache

        x = _cache_conv3d(self.enc_conv1, x, fc, idx)
        for kind, layer in self.enc_layers:
            x = layer(x, fc, idx)
        x = self.enc_mid0(x, fc, idx)
        x = self.enc_mid1(x)
        x = self.enc_mid2(x, fc, idx)
        h = nn.silu(_rms_norm_channel(x, self.enc_head_g))
        h = _cache_conv3d(self.enc_head_conv, h, fc, idx)
        c1 = self.conv1(h)
        mu = c1[:, :, :, :, :16].astype(mx.float32)
        normed = (mu - self.mean) * self.inv_std  # [1, T_lat, H_lat, W_lat, 16]
        out = mx.transpose(normed[0], (3, 0, 1, 2)).astype(self.dtype)  # [16, T_lat, H_lat, W_lat]
        mx.eval(out)
        return out

    def decode_latent_to_u8(self, lat_cfhw: mx.array) -> np.ndarray:
        """Decode `[16, F_lat, H_lat, W_lat]` -> `[T_pix, H, W, 3]` uint8."""
        # [16, F_lat, H_lat, W_lat] -> [1, F_lat, H_lat, W_lat, 16]
        z = mx.transpose(lat_cfhw.astype(mx.float32), (1, 2, 3, 0))[None, ...]
        z = (z * self.std + self.mean).astype(self.dtype)
        z_c2 = self.conv2(z)

        f_lat = int(lat_cfhw.shape[1])
        out_frames: list[np.ndarray] = []
        fc = self._dec_cache
        for fi in range(f_lat):
            idx = [0]
            x = z_c2[:, fi : fi + 1, :, :, :]
            x = _cache_conv3d(self.dec_conv1, x, fc, idx)
            x = self.dec_mid0(x, fc, idx)
            x = self.dec_mid1(x)
            x = self.dec_mid2(x, fc, idx)
            for kind, layer in self.dec_layers:
                x = layer(x, fc, idx)
            h = nn.silu(_rms_norm_channel(x, self.dec_head_g))
            h = _cache_conv3d(self.dec_head_conv, h, fc, idx)  # [1, T_out, H, W, 3]
            u8 = mx.clip(mx.round((h[0].astype(mx.float32) + 1.0) * 127.5), 0.0, 255.0).astype(mx.uint8)
            mx.eval(u8)
            out_frames.append(np.asarray(u8, dtype=np.uint8))
        return np.concatenate(out_frames, axis=0)
