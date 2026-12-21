# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import os
import warnings
import torch

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

# SageAttention: INT8/FP8 quantized attention. Highest priority when available.
# Disable via env var SAGE_ATTENTION_DISABLE=1 (e.g. for精度对比/调试).
try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False

SAGE_ATTENTION_DISABLE = os.getenv("SAGE_ATTENTION_DISABLE", "0") == "1"

# SageAttention head_dim support is limited (commonly 64/96/128).
SAGE_ATTN_SUPPORTED_HEAD_DIMS = (64, 96, 128)

__all__ = ['flash_attention']

def _can_use_sage_attention(q, k, q_lens, k_lens, dropout_p, q_scale):
    """Decide whether SageAttention can serve this call.

    SageAttention's `sageattn` is a dense (non-varlen) batched kernel and does
    not support per-sample sequence lengths, dropout, or an external q_scale.
    It also only supports a limited set of head dimensions. Fall back to flash
    attention whenever any of these constraints is violated.
    """
    if not SAGE_ATTN_AVAILABLE or SAGE_ATTENTION_DISABLE:
        return False
    if q_lens is not None or k_lens is not None:
        return False
    if dropout_p != 0.0 or q_scale is not None:
        return False
    if q.size(-1) not in SAGE_ATTN_SUPPORTED_HEAD_DIMS:
        return False
    # SageAttention requires equal head_dim for q/k and q's head count divisible
    # by k's (GQA/MHA). The wan models use plain MHA so this holds, but guard it.
    if q.size(-1) != k.size(-1):
        return False
    return True


def _pytorch_sdpa_fallback(q, k, v, q_lens, k_lens, dropout_p, softmax_scale, q_scale, causal, window_size, dtype, out_dtype):
    q, k, v = [x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype) for x in (q, k, v)]
    if q_scale is not None:
        q = q * q_scale
    batch, nq, _, _ = q.shape
    nk = k.shape[1]
    window_size = tuple(window_size)
    mask = None
    if q_lens is not None or k_lens is not None or causal or window_size != (-1, -1):
        q_lengths = torch.full((batch,), nq, device=q.device) if q_lens is None else torch.as_tensor(q_lens, device=q.device)
        k_lengths = torch.full((batch,), nk, device=q.device) if k_lens is None else torch.as_tensor(k_lens, device=q.device)
        qi = torch.arange(nq, device=q.device)[None, :, None]
        ki = torch.arange(nk, device=q.device)[None, None, :]
        center = qi + (k_lengths - q_lengths)[:, None, None]
        mask = (qi < q_lengths[:, None, None]) & (ki < k_lengths[:, None, None])
        if causal:
            mask = mask & (ki <= center)
        left, right = window_size
        if left >= 0:
            mask = mask & (ki >= center - left)
        if right >= 0:
            mask = mask & (ki <= center + right)
        mask = mask[:, None]
    if q.shape[2] != k.shape[2]:
        if q.shape[2] % k.shape[2]:
            raise ValueError("query head count must be a multiple of key head count")
        repeats = q.shape[2] // k.shape[2]
        k, v = k.repeat_interleave(repeats, dim=2), v.repeat_interleave(repeats, dim=2)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, dropout_p=dropout_p, is_causal=False, scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous().type(out_dtype)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == 'cuda' and q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # Priority 0: SageAttention (quantized). Only for the dense (non-varlen) case
    # with supported head_dim. q/k/v are [B, L, N, C] == NHD layout, which sageattn
    # consumes directly, so we short-circuit before the varlen flatten below.
    if version is None and _can_use_sage_attention(q, k, q_lens, k_lens, dropout_p, q_scale):
        out = sageattn(
            half(q),
            half(k),
            half(v),
            tensor_layout="NHD",
            is_causal=causal,
            sm_scale=softmax_scale,
        )
        return out.type(out_dtype)

    if not FLASH_ATTN_3_AVAILABLE and not FLASH_ATTN_2_AVAILABLE:
        return _pytorch_sdpa_fallback(
            q, k, v, q_lens, k_lens, dropout_p, softmax_scale, q_scale,
            causal, window_size, dtype, out_dtype,
        )

    # Unpadded batches get their cu_seqlens straight from a device arange: the
    # generic path below builds them on the host and copies them over on every
    # call, which a CUDA graph cannot capture.
    cu_seqlens_q = cu_seqlens_k = None

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        cu_seqlens_q = torch.arange(
            0, (b + 1) * lq, lq, dtype=torch.int32, device=q.device)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        cu_seqlens_k = torch.arange(
            0, (b + 1) * lk, lk, dtype=torch.int32, device=k.device)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if cu_seqlens_q is None:
        cu_seqlens_q = torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
            0, dtype=torch.int32).to(q.device, non_blocking=True)
    if cu_seqlens_k is None:
        cu_seqlens_k = torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
            0, dtype=torch.int32).to(q.device, non_blocking=True)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # Note: dropout_p, window_size are not supported in FA3 now.
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic)
        # FA3 builds disagree on the return convention: some return
        # (out, softmax_lse), others return out directly.
        if isinstance(x, tuple):
            x = x[0]
        x = x.unflatten(0, (b, lq))
    elif FLASH_ATTN_2_AVAILABLE:
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)
