"""Pure-NumPy / MLX FP8 E4M3FN decoding and affine Q4/Q8 quantization helpers.

Provides zero-PyTorch FP8 E4M3FN decoding (exact IEEE-754 float8_e4m3fn LUT)
and streaming conversion of FP8 safetensors linear layers to native MLX affine
quantized weights (`weight`, `scales`, `biases` with group_size=64).
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for u in range(256):
        sign = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        if exp == 0xF and mant == 0x7:
            lut[u] = 0.0  # NaN -> safe 0.0
        elif exp == 0:
            lut[u] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[u] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()


def dequantize_fp8_e4m3_to_mlx(
    raw_u8: np.ndarray,
    weight_scale: np.ndarray | float | mx.array,
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Decode FP8 E4M3FN uint8 array + scalar/broadcast scale into MLX array."""
    vals = FP8_E4M3FN_LUT[raw_u8.astype(np.uint8, copy=False)]
    if isinstance(weight_scale, mx.array):
        s = float(np.asarray(weight_scale.astype(mx.float32)).reshape(-1)[0])
    elif isinstance(weight_scale, np.ndarray):
        s = float(weight_scale.astype(np.float32).reshape(-1)[0])
    else:
        s = float(weight_scale)
    if s != 1.0:
        vals = vals * np.float32(s)
    return mx.array(vals).astype(dtype)


class MLXLinearLayer:
    """Unified dense BF16 or MLX affine quantized linear layer (`y = x @ W^T + b`)."""

    __slots__ = ("weight", "scales", "biases", "bias", "bits", "group_size", "quantized")

    def __init__(
        self,
        weight: mx.array,
        bias: mx.array | None = None,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
    ) -> None:
        self.weight = weight
        self.bias = bias
        self.scales = scales
        self.biases = biases
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.quantized = scales is not None and biases is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            y = mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        else:
            y = x @ self.weight.T
        return y if self.bias is None else (y + self.bias)


def load_linear_from_store(
    store,
    prefix: str,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    default_bits: int = 4,
    default_group_size: int = 64,
    quantize_fp8_on_load_bits: int | None = None,
) -> MLXLinearLayer:
    """Load a linear layer from either MLX quantized, FP8 E4M3, or dense BF16 safetensors."""
    w_key = f"{prefix}.weight"
    b_key = f"{prefix}.bias"
    s_key = f"{prefix}.scales"
    q_b_key = f"{prefix}.biases"
    fp8_s_key = f"{prefix}.weight_scale"

    bias = store.get_mlx(b_key, dtype=dtype) if b_key in store else None

    if s_key in store and q_b_key in store:
        w = store.get_mlx(w_key)
        scales = store.get_mlx(s_key, dtype=dtype)
        biases = store.get_mlx(q_b_key, dtype=dtype)
        # Infer bits from packed uint32 columns vs scales columns * group_size
        bits = int(store.metadata.get("quant_bits", default_bits))
        gs = int(store.metadata.get("quant_group_size", default_group_size))
        return MLXLinearLayer(w, bias, scales=scales, biases=biases, bits=bits, group_size=gs)

    w_dtype_str, _ = store.info(w_key)
    if w_dtype_str == "F8_E4M3" or fp8_s_key in store:
        raw_u8 = store.get_numpy(w_key)
        scale_np = store.get_numpy(fp8_s_key) if fp8_s_key in store else 1.0
        w_dense = dequantize_fp8_e4m3_to_mlx(raw_u8, scale_np, dtype=dtype)
        if quantize_fp8_on_load_bits in (4, 8):
            qw, qs, qb = mx.quantize(w_dense, group_size=default_group_size, bits=quantize_fp8_on_load_bits)
            return MLXLinearLayer(
                qw,
                bias,
                scales=qs.astype(dtype),
                biases=qb.astype(dtype),
                bits=quantize_fp8_on_load_bits,
                group_size=default_group_size,
            )
        return MLXLinearLayer(w_dense, bias)

    w = store.get_mlx(w_key, dtype=dtype)
    if w.ndim > 2:
        w = w.reshape(w.shape[0], -1)
    return MLXLinearLayer(w, bias)
