"""Ulysses sequence parallelism for the causal Wan2.2 backbone.

Follows the DeepSpeed-Ulysses scheme used by the official Wan repos
(wan/distributed/) and xDiT: every rank runs the transformer blocks on its own
1/N slice of the token sequence, and each self-attention trades that slice for
the FULL sequence over 1/N of the heads with one all-to-all, attends, and trades
back with a second all-to-all. Everything else in a block (modulation,
cross-attention, FFN) is per token and needs no communication.

Unlike the bidirectional upstream version, the all-to-all here sits BEFORE RoPE:
the causal backbone's KV-cache / sliding-window / window-relative RoPE logic then
runs unchanged on full-sequence positions, and the KV cache itself is
head-sharded (each rank stores num_heads / N heads).

Sequences whose length is not a multiple of N (e.g. an odd number of reference
frames) are zero-padded before sharding; the padding is stripped right after the
first all-to-all, so it never reaches the cache or the attention.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

_GROUP: dist.ProcessGroup | None = None
_WORLD_SIZE = 1
_RANK = 0


def init_sequence_parallel(group: dist.ProcessGroup | None = None) -> None:
    """Enable Ulysses over `group` (default: the whole default process group)."""
    global _GROUP, _WORLD_SIZE, _RANK
    _GROUP = group
    _WORLD_SIZE = dist.get_world_size(group)
    _RANK = dist.get_rank(group)


def get_sp_world_size() -> int:
    return _WORLD_SIZE


def get_sp_rank() -> int:
    return _RANK


def is_sp_enabled() -> bool:
    return _WORLD_SIZE > 1


def _padded_len(seq_len: int) -> int:
    return -(-seq_len // _WORLD_SIZE) * _WORLD_SIZE


def _pad_seq(x: torch.Tensor, padded_len: int) -> torch.Tensor:
    pad = padded_len - x.shape[1]
    if pad == 0:
        return x
    return torch.cat([x, x.new_zeros((x.shape[0], pad, *x.shape[2:]))], dim=1)


def shard_sequence(x: torch.Tensor) -> torch.Tensor:
    """[B, L, ...] -> this rank's [B, ceil(L / N), ...] slice (zero-padded)."""
    x = _pad_seq(x, _padded_len(x.shape[1]))
    return x.chunk(_WORLD_SIZE, dim=1)[_RANK].contiguous()


def gather_sequence(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Inverse of shard_sequence: all-gather the slices and drop the padding."""
    x = x.contiguous()
    out = x.new_empty((_WORLD_SIZE * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x, group=_GROUP)
    # [N * B, s, ...] -> [B, N * s, ...]
    out = out.unflatten(0, (_WORLD_SIZE, x.shape[0]))
    return out.movedim(0, 1).flatten(1, 2)[:, :seq_len]


def seq_to_head_shard(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """All-to-all [B, s, H, D] sequence slice -> [B, seq_len, H / N, D] head slice."""
    b, s, h, d = x.shape
    if h % _WORLD_SIZE:
        raise ValueError(
            f"Ulysses needs num_heads ({h}) divisible by the world size ({_WORLD_SIZE})")
    # Head group j goes to rank j: [B, s, N, H/N, D] -> [N, B, s, H/N, D].
    x = x.reshape(b, s, _WORLD_SIZE, h // _WORLD_SIZE, d).permute(2, 0, 1, 3, 4).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=_GROUP)
    # out[j] is rank j's sequence slice of our head group -> [B, N * s, H/N, D].
    out = out.transpose(0, 1).reshape(b, _WORLD_SIZE * s, h // _WORLD_SIZE, d)
    return out[:, :seq_len]


def head_to_seq_shard(x: torch.Tensor) -> torch.Tensor:
    """Inverse of seq_to_head_shard: [B, seq_len, H / N, D] -> [B, s, H, D]."""
    x = _pad_seq(x, _padded_len(x.shape[1]))
    b, padded_len, h, d = x.shape
    s = padded_len // _WORLD_SIZE
    # Sequence slice j goes back to rank j: [B, N, s, H/N, D] -> [N, B, s, H/N, D].
    x = x.reshape(b, _WORLD_SIZE, s, h, d).transpose(0, 1).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=_GROUP)
    # out[j] is our sequence slice of head group j -> [B, s, N * H/N, D].
    return out.permute(1, 2, 0, 3, 4).reshape(b, s, _WORLD_SIZE * h, d)
