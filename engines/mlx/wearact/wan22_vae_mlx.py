"""Pure-MLX streaming Wan2.2 Causal 3D VAE Encoder + LightVAE 64-ch Decoder for WearAct-480p.

Matches `engines/nvidia/wearact/native/src/wan22_vae.cpp`:
- Encoder: `wan22_vae_encoder_bf16.safetensors` (`dim=160`, `z_dim=48`, 16x spatial / 4x temporal)
  with exact `CACHE_T=2` causal Conv3d state + 1-frame `time_conv` cache across chunks
  (single-frame reference `T=1`, first video chunk `T=5 -> 2 lat`, steady chunks `T=8 -> 2 lat`).
- Decoder: `lightvae_wan22_64ch_decoder.safetensors` (64-ch causal LightVAE decoder,
  reusing `LightVAEDecoderMLX` from `engines/mlx/vidu_s3/video_vae_mlx.py`).
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..vidu_s3.video_vae_mlx import (
    LightVAEDecoderMLX,
    Wan22EncoderMLX,
    _avg_down3d,
    _cache_conv3d,
    _patchify_2x_bthwc,
    _rms_norm_channel,
)


class Wan22StreamingVAEMLX:
    """Streaming Wan2.2 Causal VAE Encoder + LightVAE 64-ch Decoder."""

    def __init__(
        self,
        encoder_path: str | Path,
        decoder_path: str | Path,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.dtype = dtype
        self.encoder = Wan22EncoderMLX(encoder_path, dtype=dtype)
        self.decoder = LightVAEDecoderMLX(decoder_path, dtype=dtype)
        # Encoder causal conv cache slots:
        # 1 (conv1) + sum(2*2 per level = 4*4=16) + 4 (mid0, mid2) + 1 (head) = 22 conv slots
        self._num_enc_conv_slots = 1 + 4 * 4 + 4 + 1
        self._enc_feat_cache: list = [None] * self._num_enc_conv_slots
        self._enc_time_cache: list[mx.array | None] = [None] * len(self.encoder.downs)

    def clear_encoder_cache(self) -> None:
        self._enc_feat_cache = [None] * self._num_enc_conv_slots
        self._enc_time_cache = [None] * len(self.encoder.downs)

    def clear_decoder_cache(self) -> None:
        self.decoder.reset_stream()

    def clear_all_caches(self) -> None:
        self.clear_encoder_cache()
        self.clear_decoder_cache()

    def _run_encoder_slice(
        self,
        slice_bthwc: mx.array,
        use_cache: bool,
    ) -> mx.array:
        enc = self.encoder
        fc = self._enc_feat_cache if use_cache else None
        feat_idx = [0]

        h = _cache_conv3d(enc.conv1_in, slice_bthwc, fc, feat_idx)
        for lvl, (out_d, t_flag, s_flag, blocks, r_conv, r_time) in enumerate(enc.downs):
            level_in = h
            for blk in blocks:
                h = blk(h, fc, feat_idx)
            if s_flag and r_conv is not None:
                h = r_conv(h)
                if t_flag and r_time is not None:
                    if not use_cache:
                        if h.shape[1] > 1:
                            h = r_time(h)
                    else:
                        prev = self._enc_time_cache[lvl]
                        if prev is None:
                            # First call (T=1): cache 1 frame, skip time_conv
                            self._enc_time_cache[lvl] = h[:, -1:, :, :, :]
                        else:
                            h_cat = mx.concatenate([prev, h], axis=1)
                            self._enc_time_cache[lvl] = h[:, -1:, :, :, :]
                            h = r_time(h_cat)
            shortcut = _avg_down3d(
                level_in,
                out_d,
                factor_t=2 if t_flag else 1,
                factor_s=2 if s_flag else 1,
            )
            h = h + shortcut

        h = enc.mid0(h, fc, feat_idx)
        h = enc.mid_attn(h)
        h = enc.mid2(h, fc, feat_idx)
        h = nn.silu(_rms_norm_channel(h, enc.head_g))
        h = _cache_conv3d(enc.head_conv, h, fc, feat_idx)
        return h

    def encode_u8_to_latent(
        self,
        rgb_u8: np.ndarray,
        *,
        first_chunk: bool,
        use_cache: bool,
    ) -> mx.array:
        """Encode `[T, H, W, 3]` uint8 -> `[T_lat, 48, H//16, W//16]` bfloat16.

        Matches `Wan22Vae::encode_u8_to_latent` (FCHW layout for WearActDiT):
        - Reference image: `T=1`, `first_chunk=True`, `use_cache=False` -> `[1, 48, lat_h, lat_w]`
        - Chunk 0: `T=5`, `first_chunk=True`, `use_cache=True` -> `[2, 48, lat_h, lat_w]`
        - Chunk k>0: `T=8`, `first_chunk=False`, `use_cache=True` -> `[2, 48, lat_h, lat_w]`
        """
        if not use_cache:
            self.clear_encoder_cache()

        x = (mx.array(rgb_u8, dtype=mx.float32) * (2.0 / 255.0) - 1.0).astype(self.dtype)
        x = x[None, ...]  # [1, T, H, W, 3]
        patched = _patchify_2x_bthwc(x)  # [1, T, H//2, W//2, 12]

        t_total = int(rgb_u8.shape[0])
        iters = (1 + (t_total - 1) // 4) if first_chunk else (t_total // 4)
        slices_out: list[mx.array] = []
        for i in range(iters):
            t0 = (0 if i == 0 else 1 + 4 * (i - 1)) if first_chunk else (4 * i)
            dt = 1 if (first_chunk and i == 0) else 4
            sl = patched[:, t0 : t0 + dt, :, :, :]
            out_sl = self._run_encoder_slice(sl, use_cache=use_cache)
            slices_out.append(out_sl)

        all_lat96 = mx.concatenate(slices_out, axis=1)  # [1, iters, H/16, W/16, 96]
        conv1_out = self.encoder.quant_conv(all_lat96)
        mu = conv1_out[:, :, :, :, :48].astype(mx.float32)
        normed = (mu - self.encoder.mean) * self.encoder.inv_std  # [1, iters, H/16, W/16, 48]
        # Return [F, C, H_lat, W_lat] bfloat16
        out = mx.transpose(normed[0], (0, 3, 1, 2)).astype(self.dtype)
        mx.eval(out)
        if not use_cache:
            self.clear_encoder_cache()
        return out

    def decode_latent_to_u8(self, latent_fchw: mx.array) -> np.ndarray:
        """Decode `[F_lat, 48, H_lat, W_lat]` -> `[T_pix, H, W, 3]` uint8."""
        f_lat = int(latent_fchw.shape[0])
        frames: list[np.ndarray] = []
        for i in range(f_lat):
            # LightVAEDecoderMLX expects [1, 48, 1, H_lat, W_lat]
            z = latent_fchw[i : i + 1].transpose(1, 0, 2, 3)[None, ...]
            dec_f32 = self.decoder.decode_streaming_chunk(z)  # [T_out, H, W, 3] float32 in [-1, 1]
            u8 = mx.clip(mx.round((dec_f32 + 1.0) * 127.5), 0.0, 255.0).astype(mx.uint8)
            mx.eval(u8)
            frames.append(np.asarray(u8, dtype=np.uint8))
        return np.concatenate(frames, axis=0)
