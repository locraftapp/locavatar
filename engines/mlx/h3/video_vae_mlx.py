"""Pure-MLX H3 Video VAE: 3D Causal Condition Encoder + FAST8 / 36L ViT Streaming Decoder.

Supports:
- Condition Encoder from `minimax_h3_video_vae_fp16.safetensors` (6-level causal 3D CNN
  with reflect spatial padding + temporal zero causal padding + frame-isolated GroupNorm).
- FAST8 ViT Decoder from `minimax_h3_video_vae_fast8_bf16.safetensors` (locraft-app format,
  8 blocks, fused per-head `to_qkv`, gate-first `ff.w1`, 1.09 GB) AND ComfyUI `fast-8L/decoder.safetensors`
  (split `to_q/to_k/to_v`, value-first `ff.net.0.proj`) AND 36-layer full ViT decoder.
- Exact 7-latent-frame streaming window decode with 5-frame linear overlap blending and
  spatial tile stitching (`tile_size=32`, overlap 8).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import AlignedSafetensorsFile


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _reflect_pad_spatial_causal_temporal(x_bthwc: mx.array, front: int, left: int, right: int) -> mx.array:
    """Match `causal_pad3d` in `h3_conv.cu`: zero-pad temporal front, reflect-pad H/W."""
    y = x_bthwc
    if front > 0:
        y = mx.pad(y, [(0, 0), (front, 0), (0, 0), (0, 0), (0, 0)])
    if left > 0 or right > 0:
        h, w = y.shape[2], y.shape[3]
        # Reflect indices matching: if x<0: x=-x; if x>=w: x=2*w-2-x
        iy = np.arange(-left, h + right, dtype=np.int32)
        iy = np.where(iy < 0, -iy, iy)
        iy = np.where(iy >= h, 2 * h - 2 - iy, iy)
        iy = np.clip(iy, 0, max(h - 1, 0))
        ix = np.arange(-left, w + right, dtype=np.int32)
        ix = np.where(ix < 0, -ix, ix)
        ix = np.where(ix >= w, 2 * w - 2 - ix, ix)
        ix = np.clip(ix, 0, max(w - 1, 0))
        y = mx.take(y, mx.array(iy), axis=2)
        y = mx.take(y, mx.array(ix), axis=3)
    return y


def _frame_groupnorm_silu_bthwc(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Frame-isolated GroupNorm(32) + SiLU on `[B, T, H, W, C]`."""
    b, t, h, w, c = x.shape
    cpg = c // 32
    xf = x.astype(mx.float32).reshape(b, t, h, w, 32, cpg)
    mean = mx.mean(xf, axis=(2, 3, 5), keepdims=True)
    var = mx.var(xf, axis=(2, 3, 5), keepdims=True)
    y = (xf - mean) * mx.rsqrt(var + 1e-6)
    y = y.reshape(b, t, h, w, c)
    y = y * weight.astype(mx.float32) + bias.astype(mx.float32)
    return nn.silu(y).astype(x.dtype)


def _extract_latent_stats(sf: AlignedSafetensorsFile) -> tuple[np.ndarray, np.ndarray]:
    if "latents_mean" in sf and "latents_std" in sf:
        m = np.asarray(sf.get_mlx("latents_mean", dtype=mx.float32))
        s = np.asarray(sf.get_mlx("latents_std", dtype=mx.float32))
        return m, s
    meta_str = sf.metadata.get("minimax_h3_video_vae", "")
    if meta_str:
        obj = json.loads(meta_str)
        if "latents_mean" in obj and "latents_std" in obj:
            return np.array(obj["latents_mean"], dtype=np.float32), np.array(obj["latents_std"], dtype=np.float32)
    raise KeyError(f"Could not find latents_mean / latents_std in {sf.path}")


class H3VideoVAEEncoderMLX:
    """Pure-MLX H3 3D Causal Condition Image Encoder (`[H, W, 3] -> [1, H/16, W/16, 24]`)."""

    def __init__(self, weights_path: str | Path) -> None:
        self.path = Path(weights_path)
        self._sf = AlignedSafetensorsFile(self.path)
        self.mean, self.std = _extract_latent_stats(self._sf)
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

    def _conv3d(self, x: mx.array, prefix: str, st: int = 1, ss: int = 1, left: int = 1, right: int = 1) -> mx.array:
        w = self._w(f"{prefix}.weight")  # [O, I, kT, kH, kW]
        b = self._w(f"{prefix}.bias")
        kt = int(w.shape[2])
        front = kt - 1 if kt > 1 else 0
        xp = _reflect_pad_spatial_causal_temporal(x, front=front, left=left, right=right)
        w_ohwi = mx.transpose(w, (0, 2, 3, 4, 1))
        y = mx.conv3d(xp, w_ohwi, stride=(st, ss, ss), padding=(0, 0, 0)) + b
        return y

    def _act(self, x: mx.array, prefix: str) -> mx.array:
        return _frame_groupnorm_silu_bthwc(x, self._w(f"{prefix}.weight"), self._w(f"{prefix}.bias"))

    def _encode_tile(self, tile_1thwc: mx.array) -> np.ndarray:
        assert self._sf is not None
        h = self._conv3d(tile_1thwc, "encoder.conv_in", 1, 1, 1, 1)
        for level in range(6):
            for blk in range(2):
                p = f"encoder.down.{level}.block.{blk}"
                br = self._conv3d(self._act(h, f"{p}.norm1"), f"{p}.conv1")
                br = self._conv3d(self._act(br, f"{p}.norm2"), f"{p}.conv2")
                if f"{p}.nin_shortcut.weight" in self._sf:
                    h = self._conv3d(h, f"{p}.nin_shortcut", 1, 1, 0, 0)
                h = h + br
                mx.eval(h)
            if level < 4:
                st = 2 if level in (1, 2) else 1
                h = self._conv3d(h, f"encoder.down.{level}.downsample.conv", st, 2, 0, 1)
                mx.eval(h)
        h = self._conv3d(self._act(h, "encoder.norm_out"), "encoder.conv_out")
        h = self._conv3d(h, "quant_conv", 1, 1, 0, 0)  # [1, 1, lh, lw, 48]
        mu = h[0, :, :, :, :24]
        mx.eval(mu)
        arr = np.asarray(mu, dtype=np.float32)
        return (arr - self.mean) / self.std

    def encode_image(self, rgb_hwc_unit: np.ndarray) -> np.ndarray:
        """Encode `[H, W, 3]` float32 in `[0, 1]` -> `[1, H//16, W//16, 24]` float32 whitened latent."""
        h, w, c = rgb_hwc_unit.shape
        assert c == 3 and h % 16 == 0 and w % 16 == 0

        def split_axis(length: int) -> tuple[list[int], list[int]]:
            if length <= 256:
                return [0], []
            n = (length + 255) // 256
            while n * 256 - 64 * (n - 1) < length:
                n += 1
            overlaps = [64] * (n - 1)
            slack = (n * 256 - 64 * (n - 1) - length) // 16
            for i in range(slack):
                overlaps[i % (n - 1)] += 16
            starts = [0]
            for i in range(n - 1):
                starts.append(starts[-1] + 256 - overlaps[i])
            return starts, overlaps

        th, tw = min(h, 256), min(w, 256)
        lh, lw = th // 16, tw // 16
        ys, y_ov = split_axis(h)
        xs, x_ov = split_axis(w)

        norm_img = (rgb_hwc_unit - IMAGENET_MEAN) / IMAGENET_STD
        tiles: list[np.ndarray] = []
        for y in ys:
            for x in xs:
                tile = norm_img[y : y + th, x : x + tw, :][None, None]  # [1, 1, th, tw, 3]
                tiles.append(self._encode_tile(mx.array(tile, dtype=mx.float32))[0])  # [lh, lw, 24]

        out = np.zeros((1, h // 16, w // 16, 24), dtype=np.float32)
        for iy, y0 in enumerate(ys):
            for ix, x0 in enumerate(xs):
                cur = tiles[iy * len(xs) + ix].copy()
                if iy > 0:
                    e = y_ov[iy - 1] // 16
                    prev = tiles[(iy - 1) * len(xs) + ix]
                    alpha = (np.arange(e, dtype=np.float32) / e)[:, None, None]
                    cur[:e] = prev[lh - e :] * (1.0 - alpha) + cur[:e] * alpha
                if ix > 0:
                    e = x_ov[ix - 1] // 16
                    prev = tiles[iy * len(xs) + ix - 1]
                    alpha = (np.arange(e, dtype=np.float32) / e)[None, :, None]
                    cur[:, :e] = prev[:, lw - e :] * (1.0 - alpha) + cur[:, :e] * alpha
                take_h = lh - y_ov[iy] // 16 if iy + 1 < len(ys) else lh
                take_w = lw - x_ov[ix] // 16 if ix + 1 < len(xs) else lw
                out[0, y0 // 16 : y0 // 16 + take_h, x0 // 16 : x0 // 16 + take_w, :] = cur[:take_h, :take_w, :]
        return out


class H3VideoVAEDecoderMLX:
    """Pure-MLX H3 FAST8 (8-layer) or Full (36-layer) ViT Video Decoder."""

    def __init__(self, weights_path: str | Path, tile_size: int = 16) -> None:
        self.path = Path(weights_path)
        self.tile_size = tile_size
        self.dtype = mx.bfloat16

        with AlignedSafetensorsFile(self.path) as sf:
            mean, std = _extract_latent_stats(sf)
            self.latents_mean = mx.array(mean, dtype=mx.float32)
            self.latents_std = mx.array(std, dtype=mx.float32)

            # Detect format: ComfyUI fast-8L split-QKV (`decoder.proj_in.weight`) vs
            # Locraft/canonical fused-QKV (`decoder.x_embedder.weight`)
            self.is_split_fast8 = "decoder.proj_in.weight" in sf
            if "decoder.transformer_blocks.8.norm1.weight" in sf:
                self.num_blocks = 36
            else:
                self.num_blocks = 8

            def get_m(k: str, dt=self.dtype) -> mx.array:
                return sf.get_mlx(k, dtype=dt)

            self.pqc_w = get_m("post_quant_conv.weight").reshape(24, 24)
            self.pqc_b = get_m("post_quant_conv.bias")

            x_emb_key = "decoder.proj_in" if self.is_split_fast8 else "decoder.x_embedder"
            self.x_emb_w = get_m(f"{x_emb_key}.weight")
            self.x_emb_b = get_m(f"{x_emb_key}.bias")
            self.registers = get_m("decoder.register_tokens").reshape(-1, 2048)  # [4, 2048]
            self.norm_out_w = get_m("decoder.norm_out.weight", dt=mx.float32)
            self.norm_out_b = get_m("decoder.norm_out.bias", dt=mx.float32)
            self.proj_out_w = get_m("decoder.proj_out.weight")
            self.proj_out_b = get_m("decoder.proj_out.bias")

            self.blocks = []
            for i in range(self.num_blocks):
                p = f"decoder.transformer_blocks.{i}"
                n1 = get_m(f"{p}.norm1.weight", dt=mx.float32)
                n2 = get_m(f"{p}.norm2.weight", dt=mx.float32)
                s1 = get_m(f"{p}.scale1", dt=self.dtype)
                s2 = get_m(f"{p}.scale2", dt=self.dtype)
                if self.is_split_fast8:
                    qkv_w = mx.concatenate([get_m(f"{p}.attn.to_q.weight"), get_m(f"{p}.attn.to_k.weight"), get_m(f"{p}.attn.to_v.weight")], axis=0)
                    qkv_b = mx.concatenate([get_m(f"{p}.attn.to_q.bias"), get_m(f"{p}.attn.to_k.bias"), get_m(f"{p}.attn.to_v.bias")], axis=0)
                    out_w = get_m(f"{p}.attn.to_out.0.weight")
                    out_b = get_m(f"{p}.attn.to_out.0.bias")
                    w1 = get_m(f"{p}.ff.net.0.proj.weight")
                    b1 = get_m(f"{p}.ff.net.0.proj.bias")
                    w2 = get_m(f"{p}.ff.net.2.weight")
                    b2 = get_m(f"{p}.ff.net.2.bias")
                else:
                    qkv_w = get_m(f"{p}.attn.to_qkv.weight")
                    qkv_b = get_m(f"{p}.attn.to_qkv.bias")
                    out_w = get_m(f"{p}.attn.to_out.weight")
                    out_b = get_m(f"{p}.attn.to_out.bias")
                    w1 = get_m(f"{p}.ff.w1.weight")
                    b1 = get_m(f"{p}.ff.w1.bias")
                    w2 = get_m(f"{p}.ff.w2.weight")
                    b2 = get_m(f"{p}.ff.w2.bias")
                self.blocks.append((n1, qkv_w, qkv_b, out_w, out_b, s1, n2, w1, b1, w2, b2, s2))

        self._rope_inv = (100.0 ** (-np.arange(8, dtype=np.float32) / 8.0))  # [8]
        self._rope_cache: dict[tuple[int, int, int], tuple[mx.array, mx.array]] = {}

        # Materialize all weights
        eval_items = [self.pqc_w, self.x_emb_w, self.registers, self.proj_out_w]
        for blk in self.blocks:
            eval_items.extend((blk[1], blk[3], blk[7], blk[9]))
        mx.eval(*eval_items)

    def _get_rope(self, t: int, h: int, w: int) -> tuple[mx.array, mx.array]:
        key = (t, h, w)
        if key in self._rope_cache:
            return self._rope_cache[key]
        count = t * h * w
        n_reg = self.registers.shape[0]
        # Note: canonical H3 ViT decoder appends 5 zero-pos tokens (4 registers + 1 mask/pad? Wait: check!)
        # From h3_video_vae.cpp: `Tensor hidden = zeros({count + 5, 2048}); copy registers (4) at count;`
        # Let's match exact `count + 5` rows (registers at count..count+3, zero row at count+4).
        two_pi = 2.0 * math.pi
        pos = np.zeros((count + 5, 3), dtype=np.float32)
        ft = (2.0 * ((np.arange(t, dtype=np.float32) + 0.5) / t) - 1.0) * two_pi
        fy = (2.0 * ((np.arange(h, dtype=np.float32) + 0.5) / h) - 1.0) * two_pi
        fx = (2.0 * ((np.arange(w, dtype=np.float32) + 0.5) / w) - 1.0) * two_pi
        gt, gy, gx = np.meshgrid(ft, fy, fx, indexing="ij")
        pos[:count, 0] = gt.reshape(-1)
        pos[:count, 1] = gy.reshape(-1)
        pos[:count, 2] = gx.reshape(-1)

        # 3 axes x 8 freqs = 24 half-dims (48 rotated dims out of 64 head_dim, 16 pass-through!)
        ang = np.concatenate([
            pos[:, 0:1] * self._rope_inv[None, :],
            pos[:, 1:2] * self._rope_inv[None, :],
            pos[:, 2:3] * self._rope_inv[None, :],
        ], axis=-1)  # [count+5, 24]
        cos_a = mx.array(np.cos(ang), dtype=mx.float32)[None, None, :, :]
        sin_a = mx.array(np.sin(ang), dtype=mx.float32)[None, None, :, :]
        mx.eval(cos_a, sin_a)
        self._rope_cache[key] = (cos_a, sin_a)
        return cos_a, sin_a

    def _decode_chunk(self, latents_thwc: mx.array) -> mx.array:
        """Decode `[T, lh, lw, 24]` -> raw unclipped `[T*4, lh*16, lw*16, 3]` float32."""
        t, h, w, _ = latents_thwc.shape
        count = t * h * w
        rows = latents_thwc.reshape(count, 24).astype(mx.float32)
        rows = (rows * self.latents_std + self.latents_mean).astype(self.dtype)
        rows = rows @ self.pqc_w.T + self.pqc_b
        rows = rows @ self.x_emb_w.T + self.x_emb_b

        # Append 4 register tokens + 1 zero token (matches h3_video_vae.cpp `count + 5`)
        extra_zero = mx.zeros((5 - self.registers.shape[0], 2048), dtype=self.dtype)
        hidden = mx.concatenate([rows, self.registers, extra_zero], axis=0)
        n_tot = count + 5
        cos_a, sin_a = self._get_rope(t, h, w)
        scale = 64.0 ** -0.5

        for n1, qkv_w, qkv_b, out_w, out_b, s1, n2, w1, b1, w2, b2, s2 in self.blocks:
            h_n = mx.fast.rms_norm(hidden.astype(mx.float32), n1, 1e-6).astype(self.dtype)
            qkv = h_n @ qkv_w.T + qkv_b  # [N, 6144]
            if self.is_split_fast8:
                # Contiguous [Q-all, K-all, V-all]
                q = qkv[:, :2048].reshape(1, n_tot, 32, 64).transpose(0, 2, 1, 3)
                k = qkv[:, 2048:4096].reshape(1, n_tot, 32, 64).transpose(0, 2, 1, 3)
                v = qkv[:, 4096:].reshape(1, n_tot, 32, 64).transpose(0, 2, 1, 3)
            else:
                # Per-head interleaved [N, 32, 3, 64]
                qkv_h = qkv.reshape(1, n_tot, 32, 3, 64)
                q = qkv_h[:, :, :, 0, :].transpose(0, 2, 1, 3)
                k = qkv_h[:, :, :, 1, :].transpose(0, 2, 1, 3)
                v = qkv_h[:, :, :, 2, :].transpose(0, 2, 1, 3)

            # Per-head RMSNorm (unweighted, eps=1e-5) + 3D RoPE on first 48 of 64 dims
            qf = mx.fast.rms_norm(q.astype(mx.float32), None, 1e-5)
            kf = mx.fast.rms_norm(k.astype(mx.float32), None, 1e-5)
            q_rot = mx.concatenate([
                qf[..., :24] * cos_a - qf[..., 24:48] * sin_a,
                qf[..., 24:48] * cos_a + qf[..., :24] * sin_a,
                qf[..., 48:],
            ], axis=-1).astype(self.dtype)
            k_rot = mx.concatenate([
                kf[..., :24] * cos_a - kf[..., 24:48] * sin_a,
                kf[..., 24:48] * cos_a + kf[..., :24] * sin_a,
                kf[..., 48:],
            ], axis=-1).astype(self.dtype)

            attn = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v, scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(n_tot, 2048)
            hidden = hidden + (attn @ out_w.T + out_b) * s1

            h2 = mx.fast.rms_norm(hidden.astype(mx.float32), n2, 1e-6).astype(self.dtype)
            ff = h2 @ w1.T + b1  # [N, 16384]
            if self.is_split_fast8:
                # value_first = True: [up, gate]
                up = ff[:, :8192].astype(mx.float32)
                gate = ff[:, 8192:].astype(mx.float32)
            else:
                # gate_first: [gate, up]
                gate = ff[:, :8192].astype(mx.float32)
                up = ff[:, 8192:].astype(mx.float32)
            act = (nn.silu(gate) * up).astype(self.dtype)
            hidden = hidden + (act @ w2.T + b2) * s2

        h_out = mx.fast.layer_norm(hidden[:count].astype(mx.float32), self.norm_out_w, self.norm_out_b, 1e-5).astype(self.dtype)
        patches = (h_out @ self.proj_out_w.T + self.proj_out_b).astype(mx.float32)  # [T*H*W, 3072]
        # Unpatchify matching pixel_kernel: feature = c*1024 + (t%4)*256 + (h%16)*16 + (w%16)
        pixels = patches.reshape(t, h, w, 3, 4, 16, 16)
        pixels = pixels.transpose(0, 4, 1, 5, 2, 6, 3).reshape(t * 4, h * 16, w * 16, 3)
        mx.eval(pixels)
        return pixels

    def decode_tiled_chunk(self, latents_thwc: np.ndarray) -> np.ndarray:
        """Spatially tiled decode matching `H3VideoVAE::decode_tiled_chunk`."""
        t, h, w, _ = latents_thwc.shape
        ts = self.tile_size
        ov = ts // 4

        def split_axis(length: int) -> tuple[list[int], list[int], list[int]]:
            if length <= ts:
                return [0], [length], []
            cnt = (length + ts - 1) // ts
            while cnt * ts - ov * (cnt - 1) < length:
                cnt += 1
            overlaps = [ov] * (cnt - 1)
            slack = cnt * ts - ov * (cnt - 1) - length
            for i in range(slack):
                overlaps[i % (cnt - 1)] += 1
            starts = [0]
            for i in range(cnt - 1):
                starts.append(starts[-1] + ts - overlaps[i])
            return starts, [ts] * cnt, overlaps

        if h <= ts and w <= ts:
            return np.asarray(self._decode_chunk(mx.array(latents_thwc, dtype=mx.float32)), dtype=np.float32)

        ys, y_lens, y_ovs = split_axis(h)
        xs, x_lens, x_ovs = split_axis(w)
        ot, oh, ow = t * 4, h * 16, w * 16
        out = np.zeros((ot, oh, ow, 3), dtype=np.float32)
        strip = None
        strip_h = 0

        for iy, (y0, th) in enumerate(zip(ys, y_lens)):
            ph = th * 16
            next_h = y_ovs[iy] * 16 if iy + 1 < len(ys) else 0
            next_strip = np.zeros((ot, next_h, ow, 3), dtype=np.float32) if next_h else None
            left_tail = None
            left_w = 0
            for ix, (x0, tw) in enumerate(zip(xs, x_lens)):
                pw = tw * 16
                ox = x0 * 16
                tile = latents_thwc[:, y0 : y0 + th, x0 : x0 + tw, :]
                vals = np.asarray(self._decode_chunk(mx.array(tile, dtype=mx.float32)), dtype=np.float32).copy()
                if iy > 0 and strip is not None:
                    alpha = (np.arange(strip_h, dtype=np.float32) / strip_h)[None, :, None, None]
                    vals[:, :strip_h, :, :] = strip[:, :, ox : ox + pw, :] * (1.0 - alpha) + vals[:, :strip_h, :, :] * alpha
                if ix > 0 and left_tail is not None:
                    alpha = (np.arange(left_w, dtype=np.float32) / left_w)[None, None, :, None]
                    vals[:, :, :left_w, :] = left_tail * (1.0 - alpha) + vals[:, :, :left_w, :] * alpha
                new_left_w = x_ovs[ix] * 16 if ix + 1 < len(xs) else 0
                take_w = pw - new_left_w
                take_h = ph - next_h
                left_tail = vals[:, :, take_w:, :].copy() if new_left_w else None
                left_w = new_left_w
                out[:, y0 * 16 : y0 * 16 + take_h, ox : ox + take_w, :] = vals[:, :take_h, :take_w, :]
                if next_h and next_strip is not None:
                    next_strip[:, :, ox : ox + take_w, :] = vals[:, take_h:, :take_w, :]
            strip = next_strip
            strip_h = next_h
        return out

    def decode_streaming_window_rgb24(
        self,
        window_7: np.ndarray,
        overlap: np.ndarray | None,
        is_last: bool,
        max_frames: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Decode one 7-latent window `[7, lh, lw, 24]` -> `(rgb24 [F, H, W, 3], next_overlap)`."""
        vals = self.decode_tiled_chunk(window_7)  # [28, H, W, 3]
        if overlap is not None:
            alpha = (np.arange(5, dtype=np.float32) / 5.0)[:, None, None, None]
            vals[3:8] = overlap * (1.0 - alpha) + vals[3:8] * alpha

        take = min(17, max_frames)
        next_overlap = vals[23:28].copy()
        tail = min(5, max_frames - take) if (is_last and take < max_frames) else 0
        if tail > 0:
            raw = np.concatenate([vals[3 : 3 + take], next_overlap[:tail]], axis=0)
        else:
            raw = vals[3 : 3 + take]

        rgb = np.clip(raw * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)
        rgb_u8 = np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
        return rgb_u8, (None if is_last else next_overlap)
