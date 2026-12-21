"""Row-parallel streaming decode for the Wan2.2 VAE.

Each rank decodes a horizontal band of the latent rows and keeps its own causal
feat cache for that band; the bands are gathered at the end. The result equals
the single-GPU decode, not a blended tiling:

  - every 3x3 convolution (CausalConv3d, the upsamplers' Conv2d) gets its
    missing border rows from the neighbouring bands (a halo exchange) instead of
    zero padding, which only remains at the true image edges;
  - the decoder's one AttentionBlock (spatial self-attention at latent
    resolution) runs on the gathered full frame, each rank keeping its rows;
  - everything else (RMS norm over channels, nearest upsampling, DupUp3D,
    unpatchify, 1x1 and temporal-only convs) only reads its own rows.

The patches only act inside `RowShard.enabled()`, so the same VAE still encodes
and decodes whole frames outside it.
"""

from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class RowShard:
    """Splits tensors along their row axis (dim -2) across a process group."""

    def __init__(self, group=None):
        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.active = False

    @contextmanager
    def enabled(self):
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def split(self, x):
        rows = x.shape[-2]
        if rows % self.world_size:
            raise ValueError(
                f"row-parallel decode needs rows ({rows}) divisible by the "
                f"world size ({self.world_size})")
        local = rows // self.world_size
        return x.narrow(-2, self.rank * local, local)

    def _all_gather(self, x):
        x = x.contiguous()
        out = x.new_empty((self.world_size * x.shape[0], *x.shape[1:]))
        dist.all_gather_into_tensor(out, x, group=self.group)
        return out.view(self.world_size, *x.shape)

    def gather(self, x):
        """Concatenate every rank's rows, in rank order."""
        return torch.cat(list(self._all_gather(x)), dim=-2)

    def halo(self, x, pad):
        """x with `pad` rows of each neighbouring band on either side (zeros at the edges)."""
        if x.shape[-2] < pad:
            raise ValueError(f"band of {x.shape[-2]} rows is thinner than its halo ({pad})")
        borders = self._all_gather(
            torch.cat([x[..., :pad, :], x[..., -pad:, :]], dim=-2))
        edge = x.new_zeros((*x.shape[:-2], pad, x.shape[-1]))
        above = borders[self.rank - 1][..., pad:, :] if self.rank > 0 else edge
        below = (borders[self.rank + 1][..., :pad, :]
                 if self.rank < self.world_size - 1 else edge)
        return torch.cat([above, x, below], dim=-2)


def _patch_causal_conv3d(conv, shard):
    original = conv.forward
    pad_rows = conv._padding[2]

    def forward(x, cache_x=None):
        if not shard.active:
            return original(x, cache_x)
        # CausalConv3d.forward, with the row padding taken from the neighbours.
        padding = list(conv._padding)
        if cache_x is not None and conv._padding[4] > 0:
            x = torch.cat([cache_x.to(x.device), x], dim=2)
            padding[4] -= cache_x.shape[2]
        padding[2] = padding[3] = 0
        x = shard.halo(F.pad(x, padding), pad_rows)
        return nn.Conv3d.forward(conv, x)

    conv.forward = forward


def _patch_conv2d(conv, shard):
    original = conv.forward
    pad_rows, pad_cols = conv.padding

    def forward(x):
        if not shard.active:
            return original(x)
        x = shard.halo(F.pad(x, (pad_cols, pad_cols)), pad_rows)
        return F.conv2d(x, conv.weight, conv.bias, conv.stride, 0,
                        conv.dilation, conv.groups)

    conv.forward = forward


def _patch_attention(block, shard):
    original = block.forward

    def forward(x):
        if not shard.active:
            return original(x)
        return shard.split(original(shard.gather(x)))

    block.forward = forward


def parallelize_vae_decode(vae_model, shard):
    """Make `vae_model.cached_decode` row-parallel while `shard.enabled()`.

    `cached_decode` then takes and returns whole frames, so callers such as
    WanVAEWrapper.decode_to_pixel stay unchanged; inside, each rank decodes its
    band with its own feat cache.
    """
    from ..wan22.modules.vae2_2 import AttentionBlock, CausalConv3d

    for module in vae_model.decoder.modules():
        if isinstance(module, CausalConv3d):
            if module._padding[2] > 0:
                _patch_causal_conv3d(module, shard)
        elif isinstance(module, nn.Conv2d):
            if module.padding[0] > 0:
                if module.padding_mode != "zeros" or module.stride != (1, 1):
                    raise NotImplementedError(f"cannot row-parallelise {module}")
                _patch_conv2d(module, shard)
        elif isinstance(module, AttentionBlock):
            _patch_attention(module, shard)

    original = vae_model.cached_decode

    def cached_decode(z, scale, first_chunk=False):
        if not shard.active:
            return original(z, scale, first_chunk)
        return shard.gather(original(shard.split(z), scale, first_chunk))

    vae_model.cached_decode = cached_decode
