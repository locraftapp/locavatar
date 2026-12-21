# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.nn as nn


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    # arange directly on position's device: a host-side arange would need a
    # host->device copy on every call, which a CUDA graph cannot capture.
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(
            half, device=position.device, dtype=position.dtype).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    """原始函数，只支持非负整数位置"""
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.amp.autocast('cuda', enabled=False)
def rope_params_with_offset(max_seq_len, dim, theta=10000, num_offset=2):
    """
    扩展支持负时间步，通过 offset 将负数映射到正数索引
    
    存储布局 (num_offset=2):
    index:    0       1       2      3      4    ...  max_seq_len+1
    position: -2     -1       0      1      2    ...  max_seq_len-1
    
    即: position = index - num_offset
        index    = position + num_offset
    """
    assert dim % 2 == 0
    
    total_len = max_seq_len + num_offset  # 总存储长度
    
    # 构造包含负数的位置序列
    # [-num_offset, ..., -1, 0, 1, ..., max_seq_len-1]
    positions = torch.arange(total_len).to(torch.float64) - num_offset
    
    inv_freq = 1.0 / torch.pow(
        theta,
        torch.arange(0, dim, 2).to(torch.float64).div(dim)
    )
    
    freqs = torch.outer(positions, inv_freq)
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    
    return freqs
    # freqs shape: [max_seq_len + num_offset, dim//2] 复数
    # 使用时: freqs[position + num_offset] 取对应位置的旋转编码


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
