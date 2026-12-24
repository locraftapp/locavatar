"""Pure-MLX NanoVSR-644k 2x / 4x real-time video super-resolution.

Matches `engines/nvidia/vidu-s3/src/models/nanovsr.cpp`:
- Fuses RepVGG branches (`rbr_dense` + `rbr_1x1` + `rbr_identity` + BatchNorm)
  into single 3x3 convolutions at load time.
- Bidirectional 12-block recurrent temporal propagation in FP16 NHWC.
- Exact `fold_rgb_downsample` for 2x mode (4x PixelShuffle folded into 2x
  2x2-average-pooled RGB output without materializing 4x intermediate planes).
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .safetensors_io import CheckpointStore


def _fold_bn(weights: dict[str, np.ndarray], bn_prefix: str, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gamma = weights[f"{bn_prefix}.weight"]
    beta = weights[f"{bn_prefix}.bias"]
    mean = weights[f"{bn_prefix}.running_mean"]
    var = weights[f"{bn_prefix}.running_var"]
    std = np.sqrt(var + 1e-5)
    scale = gamma / std
    bias = beta - mean * scale
    return kernel * scale[:, None, None, None], bias


def _fuse_repvgg(weights: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    dense_w, dense_b = _fold_bn(weights, f"{prefix}.rbr_dense.1", weights[f"{prefix}.rbr_dense.0.weight"])
    p_w, p_b = _fold_bn(weights, f"{prefix}.rbr_1x1.1", weights[f"{prefix}.rbr_1x1.0.weight"])
    kernel = dense_w + np.pad(p_w, ((0, 0), (0, 0), (1, 1), (1, 1)))
    bias = dense_b + p_b
    id_key = f"{prefix}.rbr_identity.weight"
    if id_key in weights:
        c = dense_w.shape[0]
        basis = np.eye(c, dtype=np.float32).reshape(c, c, 1, 1)
        basis = np.pad(basis, ((0, 0), (0, 0), (1, 1), (1, 1)))
        skip_w, skip_b = _fold_bn(weights, f"{prefix}.rbr_identity", basis)
        kernel = kernel + skip_w
        bias = bias + skip_b
    return kernel.astype(np.float32), bias.astype(np.float32)


def _fold_rgb_downsample(weight_oihw: np.ndarray) -> np.ndarray:
    """Fold 2x2 average pooling after 4x PixelShuffle + 3x3 conv_last into a single 3x3 conv."""
    out_c, in_c, _, _ = weight_oihw.shape
    folded = np.zeros((out_c, in_c, 4, 3, 3), dtype=np.float32)
    for py in range(2):
        for px in range(2):
            for ky in range(3):
                for kx in range(3):
                    y = py + ky + 1
                    x = px + kx + 1
                    phase = (y % 2) * 2 + (x % 2)
                    folded[:, :, phase, y // 2, x // 2] += 0.25 * weight_oihw[:, :, ky, kx]
    return folded.reshape(out_c, in_c * 4, 3, 3)


def _oihw_to_ohwi(w: np.ndarray, dtype=mx.float16) -> mx.array:
    return mx.array(np.ascontiguousarray(w.transpose(0, 2, 3, 1))).astype(dtype)


def _pixel_shuffle_nhwc(x: mx.array, r: int = 2) -> mx.array:
    # PyTorch PixelShuffle maps [N, C*r*r, H, W] -> [N, C, H*r, W*r] with channel order (c, r_h, r_w)
    n, h, w, c_rr = x.shape
    c = c_rr // (r * r)
    x = x.reshape(n, h, w, c, r, r)
    x = x.transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(n, h * r, w * r, c)


_BILINEAR_CACHE: dict[tuple[int, int, int, mx.Dtype], tuple[mx.array, mx.array, mx.array]] = {}


def _get_axis_table(in_len: int, out_len: int, axis: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
    key = (in_len, out_len, axis, dtype)
    hit = _BILINEAR_CACHE.get(key)
    if hit is not None:
        return hit
    coords = (mx.arange(out_len, dtype=mx.float32) + 0.5) * (in_len / out_len) - 0.5
    lo = mx.clip(mx.floor(coords).astype(mx.int32), 0, in_len - 1)
    hi = mx.clip(lo + 1, 0, in_len - 1)
    alpha = mx.clip(coords - lo.astype(mx.float32), 0.0, 1.0).astype(dtype)
    shape = [1, 1, 1, 1]
    shape[axis] = out_len
    alpha = alpha.reshape(shape)
    mx.eval(lo, hi, alpha)
    _BILINEAR_CACHE[key] = (lo, hi, alpha)
    return lo, hi, alpha


@mx.compile
def _lerp_axis(v_lo: mx.array, v_hi: mx.array, alpha: mx.array) -> mx.array:
    return v_lo + (v_hi - v_lo) * alpha


def _bilinear_2x_nhwc(x: mx.array, scale: int) -> mx.array:
    """Exact align_corners=False bilinear upsample matching PyTorch F.interpolate."""
    _, h, w, _ = x.shape
    oh, ow = h * scale, w * scale
    lo_y, hi_y, a_y = _get_axis_table(h, oh, 1, x.dtype)
    y = _lerp_axis(mx.take(x, lo_y, axis=1), mx.take(x, hi_y, axis=1), a_y)
    lo_x, hi_x, a_x = _get_axis_table(w, ow, 2, x.dtype)
    return _lerp_axis(mx.take(y, lo_x, axis=2), mx.take(y, hi_x, axis=2), a_x)


@mx.compile
def _prelu_compiled(x: mx.array, slope: mx.array) -> mx.array:
    return mx.maximum(x, 0) + mx.minimum(x, 0) * slope


@mx.compile
def _conv_lrelu_compiled(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
    return nn.leaky_relu(mx.conv2d(x, w, stride=1, padding=1) + b, negative_slope=0.1)


@mx.compile
def _conv1x1_lrelu_compiled(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
    return nn.leaky_relu(mx.conv2d(x, w, stride=1, padding=0) + b, negative_slope=0.1)


class _Conv2d:
    __slots__ = ("weight", "bias", "pad")

    def __init__(self, w_oihw: np.ndarray, b: np.ndarray, dtype=mx.float16) -> None:
        self.weight = _oihw_to_ohwi(w_oihw, dtype=dtype)
        self.bias = mx.array(b).astype(dtype)
        self.pad = int(w_oihw.shape[2]) // 2

    def __call__(self, x: mx.array) -> mx.array:
        return mx.conv2d(x, self.weight, stride=1, padding=self.pad) + self.bias

    def lrelu(self, x: mx.array, slope: float = 0.1) -> mx.array:
        if slope == 0.1 and self.pad == 1:
            return _conv_lrelu_compiled(x, self.weight, self.bias)
        if slope == 0.1 and self.pad == 0:
            return _conv1x1_lrelu_compiled(x, self.weight, self.bias)
        return nn.leaky_relu(self(x), negative_slope=slope)


class NanoVSRMLX:
    """Pure-MLX NanoVSR-644k 2x/4x video super-resolution."""

    def __init__(self, checkpoint: str | Path, dtype=mx.float16) -> None:
        self.dtype = dtype
        weights: dict[str, np.ndarray] = {}
        with CheckpointStore(checkpoint) as store:
            for k in store.keys():
                weights[k] = np.array(store.get_numpy(k), dtype=np.float32, copy=True)

        w, b = _fuse_repvgg(weights, "feat_extract")
        if w.shape[0] != 48:
            raise ValueError(f"Expected NanoVSR-644k (48 channels), got {w.shape}")
        self.extract = _Conv2d(w, b, dtype=dtype)

        self.forward_blocks = [_Conv2d(*_fuse_repvgg(weights, f"forward_net.{i}"), dtype=dtype) for i in range(12)]
        self.backward_blocks = [_Conv2d(*_fuse_repvgg(weights, f"backward_net.{i}"), dtype=dtype) for i in range(12)]

        self.fusion = _Conv2d(weights["fusion.weight"], weights["fusion.bias"], dtype=dtype)
        self.upsample1 = _Conv2d(weights["upsample1.conv.weight"], weights["upsample1.conv.bias"], dtype=dtype)
        self.upsample2 = _Conv2d(weights["upsample2.conv.weight"], weights["upsample2.conv.bias"], dtype=dtype)
        self.conv_last = _Conv2d(weights["conv_last.weight"], weights["conv_last.bias"], dtype=dtype)
        self.conv_last_2x = _Conv2d(
            _fold_rgb_downsample(weights["conv_last.weight"]),
            weights["conv_last.bias"],
            dtype=dtype,
        )
        self.prelu1 = mx.array(weights["upsample1.prelu.weight"]).astype(dtype)
        self.prelu2 = mx.array(weights["upsample2.prelu.weight"]).astype(dtype)
        if self.prelu2.size > 1:
            self.prelu2_phase = mx.repeat(self.prelu2, 4)
        else:
            self.prelu2_phase = self.prelu2

        # Materialize fused weights on GPU
        eval_list = [
            self.extract.weight, self.extract.bias,
            self.fusion.weight, self.fusion.bias,
            self.upsample1.weight, self.upsample1.bias,
            self.upsample2.weight, self.upsample2.bias,
            self.conv_last.weight, self.conv_last.bias,
            self.conv_last_2x.weight, self.conv_last_2x.bias,
            self.prelu1, self.prelu2, self.prelu2_phase,
        ]
        for blk in self.forward_blocks + self.backward_blocks:
            eval_list.extend((blk.weight, blk.bias))
        mx.eval(*eval_list)

        # Build compiled 12-block recurrent chain closures for fused Metal dispatch
        fwd_pairs = [(b.weight, b.bias) for b in self.forward_blocks]
        bwd_pairs = [(b.weight, b.bias) for b in self.backward_blocks]

        @mx.compile
        def _fwd_chain(h: mx.array) -> mx.array:
            for w_, b_ in fwd_pairs:
                h = nn.leaky_relu(mx.conv2d(h, w_, stride=1, padding=1) + b_, negative_slope=0.1)
            return h

        @mx.compile
        def _bwd_chain(h: mx.array) -> mx.array:
            for w_, b_ in bwd_pairs:
                h = nn.leaky_relu(mx.conv2d(h, w_, stride=1, padding=1) + b_, negative_slope=0.1)
            return h

        self._fwd_chain = _fwd_chain
        self._bwd_chain = _bwd_chain

    @staticmethod
    def _prelu(x: mx.array, slope: mx.array) -> mx.array:
        return _prelu_compiled(x, slope)

    def _run_recurrent(self, features: mx.array, reverse: bool) -> list[mx.array]:
        t = features.shape[0]
        outputs: list[mx.array | None] = [None] * t
        prev = None
        chain = self._bwd_chain if reverse else self._fwd_chain
        indices = range(t - 1, -1, -1) if reverse else range(t)
        for idx in indices:
            h = features[idx : idx + 1]
            if prev is not None:
                h = h + prev
            h = chain(h)
            outputs[idx] = h
            prev = h
        return outputs  # type: ignore[return-value]

    def upscale_unit_range(self, frames_nhwc: mx.array, scale: int = 2) -> mx.array:
        """Upscale `[T, H, W, 3]` float in `[0, 1]` to `[T, H*scale, W*scale, 3]` in `[0, 1]`."""
        if scale not in (2, 4):
            raise ValueError(f"NanoVSR supports scale 2 or 4, got {scale}")
        x = mx.clip(frames_nhwc, 0.0, 1.0).astype(self.dtype)
        t = x.shape[0]

        # Batched feature extraction
        feats = self.extract.lrelu(x, 0.1)
        fwd = self._run_recurrent(feats, reverse=False)
        bwd = self._run_recurrent(feats, reverse=True)
        fwd_all = mx.concatenate(fwd, axis=0)
        bwd_all = mx.concatenate(bwd, axis=0)
        mx.eval(fwd_all, bwd_all)

        merged = self.fusion.lrelu(mx.concatenate([fwd_all, bwd_all], axis=-1), 0.1)
        out_frames: list[mx.array] = []
        # Process frames in small batches to bound peak GPU memory at 480x800->960x1600
        batch_sz = 4 if (x.shape[1] * x.shape[2] >= 384 * 640) else 8
        for start in range(0, t, batch_sz):
            end = min(start + batch_sz, t)
            h = merged[start:end]
            h = self._prelu(_pixel_shuffle_nhwc(self.upsample1(h), 2), self.prelu1)
            base = _bilinear_2x_nhwc(x[start:end], scale)
            if scale == 2:
                h2 = self._prelu(self.upsample2(h), self.prelu2_phase)
                res = self.conv_last_2x(h2)
            else:
                h2 = self._prelu(_pixel_shuffle_nhwc(self.upsample2(h), 2), self.prelu2)
                res = self.conv_last(h2)
            y = mx.clip(base + res, 0.0, 1.0)
            mx.eval(y)
            out_frames.append(y)
        return mx.concatenate(out_frames, axis=0)

    def upscale_rgb24(self, rgb24: np.ndarray, scale: int = 2, window_size: int = 15) -> np.ndarray:
        """Upscale uint8 `[T, H, W, 3]` RGB24 frames in temporal windows."""
        if scale == 1:
            return rgb24
        t = rgb24.shape[0]
        chunks: list[np.ndarray] = []
        for start in range(0, t, window_size):
            end = min(start + window_size, t)
            arr = mx.array(rgb24[start:end]).astype(mx.float32) * (1.0 / 255.0)
            up = self.upscale_unit_range(arr, scale=scale)
            u8 = mx.clip(mx.round(up.astype(mx.float32) * 255.0), 0.0, 255.0).astype(mx.uint8)
            mx.eval(u8)
            chunks.append(np.asarray(u8))
        return np.concatenate(chunks, axis=0)
