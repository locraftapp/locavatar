# SPDX-License-Identifier: Apache-2.0
"""FP8 W8A8 GEMM for SoulX-FlashHead transformer blocks.

Uses vLLM's FP8 linear op when installed, otherwise falls back to native
PyTorch `torch._scaled_mm` FP8 E4M3 on SM 89+ (RTX 4090 / RTX 5090 / H100),
or keeps BF16 cleanly on older GPUs.
"""
from __future__ import annotations

import logging
import torch
import torch.nn as nn

logger = logging.getLogger("flashhead")
FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


class TorchFP8Linear(nn.Module):
    """Zero-dependency PyTorch native FP8 E4M3 linear wrapper via torch._scaled_mm."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.register_buffer("_fp8_weight_t", None, persistent=False)
        self.register_buffer("_fp8_weight_scale", None, persistent=False)
        if linear.weight.is_cuda:
            self._quantize_weight(linear.weight.device)

    def _quantize_weight(self, device: torch.device) -> None:
        if self._fp8_weight_t is not None and self._fp8_weight_t.device == device:
            return
        w = self.linear.weight.detach().to(device=device, dtype=torch.float32)
        scale = (w.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32)
        wq = (w / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        # torch._scaled_mm expects col-major [K, N] (i.e. transpose of contiguous [N, K])
        self._fp8_weight_t = wq.contiguous().t()
        self._fp8_weight_scale = scale.reshape(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            return self.linear(x)
        in_shape = x.shape
        m = x.numel() // in_shape[-1]
        k = in_shape[-1]
        n = self.linear.weight.shape[0]
        # Only use FP8 when M/K/N satisfy cuBLASLt 16-byte alignment & large enough GEMM
        if m < 256 or (m % 16) != 0 or (k % 16) != 0 or (n % 16) != 0:
            return self.linear(x)
        self._quantize_weight(x.device)
        orig_dtype = x.dtype
        out_dtype = orig_dtype if orig_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        x2d = x.reshape(m, k)
        x_scale = (x2d.detach().abs().amax().to(torch.float32).clamp(min=1e-12) / FP8_E4M3_MAX).reshape(())
        xq = (x2d.to(torch.float32) / x_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        bias = self.linear.bias
        if bias is not None:
            bias = bias.to(device=x.device, dtype=out_dtype)
        out = torch._scaled_mm(
            xq,
            self._fp8_weight_t,
            scale_a=x_scale,
            scale_b=self._fp8_weight_scale,
            bias=bias,
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        return out.reshape(*in_shape[:-1], n).to(orig_dtype)


class VllmFP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
        from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
            Fp8LinearOp,
            maybe_create_device_identity,
        )

        self.linear = linear
        self._ops = ops
        maybe_create_device_identity()
        self._fp8_linear_op = Fp8LinearOp(
            act_quant_static=False,
            act_quant_group_shape=GroupShape.PER_TOKEN,
            pad_output=False,
        )
        self.register_buffer("_fp8_weight", None, persistent=False)
        self.register_buffer("_fp8_weight_scale", None, persistent=False)
        if linear.weight.is_cuda:
            self._quantize_weight(linear.weight.device)

    def _quantize_weight(self, device: torch.device) -> None:
        if self._fp8_weight is not None and self._fp8_weight.device == device:
            return
        weight = self.linear.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        quantized, scale = self._ops.scaled_fp8_quant(weight, scale=None)
        self._fp8_weight = quantized.t()
        self._fp8_weight_scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.numel() // x.shape[-1] < 256:
            return self.linear(x)
        dtype = x.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            x = x.to(torch.bfloat16)
        self._quantize_weight(x.device)
        bias = self.linear.bias
        if bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)
        output = self._fp8_linear_op.apply(
            input=x,
            weight=self._fp8_weight,
            weight_scale=self._fp8_weight_scale,
            out_dtype=x.dtype,
            input_scale=None,
            bias=bias,
        )
        return output.to(dtype)


def _supports_native_fp8() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) >= (8, 9) and hasattr(torch, "_scaled_mm")


def enable_fp8_gemm(model: nn.Module) -> nn.Module:
    """Replace Linear layers inside transformer blocks with FP8 W8A8 wrappers."""
    wrapper_cls = None
    try:
        import vllm  # noqa: F401
        wrapper_cls = VllmFP8Linear
        backend = "vllm"
    except ImportError:
        if _supports_native_fp8():
            wrapper_cls = TorchFP8Linear
            backend = "torch._scaled_mm"
        else:
            logger.info("FP8 GEMM unavailable on this GPU; keeping BF16.")
            return model

    replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and "blocks." in name:
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, wrapper_cls(module))
            replaced += 1
    logger.info("Enabled FP8 GEMM (%s) on %d transformer Linear layers.", backend, replaced)
    return model
