from .attention import flash_attention
from ...distributed.ulysses import (
    gather_sequence,
    head_to_seq_shard,
    is_sp_enabled,
    seq_to_head_shard,
    shard_sequence,
)
from .model import (
    WanRMSNorm,
    WanLayerNorm,
    WanSelfAttention,
    rope_params,
    rope_params_with_offset,
    sinusoidal_embedding_1d
)
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import math
from dataclasses import dataclass

# Named 2x2 matrix over (window_relative_rope, pin_first_chunk). The two booleans
# are the implementation, but toggling them independently makes an ablation hard to
# read: only the four named cells let a win be attributed to renumbering positions
# (window - absolute) versus keeping an early anchor visible
# (absolute_chunk_sink - absolute) instead of to both at once. Shared with
# utils.wan_wrapper so the mapping exists exactly once.
ROPE_MODES = {
    "absolute":            (False, False),
    "absolute_chunk_sink": (False, True),
    "window":              (True,  False),
    "window_chunk_sink":   (True,  True),
}


@dataclass(frozen=True)
class SeqLayout:
    frame_seqlen: int
    segments: tuple[tuple[str, int], ...]

    @property
    def total_frames(self) -> int:
        return sum(frames for _, frames in self.segments)

    @property
    def total_tokens(self) -> int:
        return self.total_frames * self.frame_seqlen

    def has(self, name: str) -> bool:
        return any(segment_name == name for segment_name, _ in self.segments)

    def frames(self, name: str) -> int:
        for segment_name, frames in self.segments:
            if segment_name == name:
                return frames
        raise KeyError(f"segment {name!r} not found")

    def span(self, name: str) -> tuple[int, int]:
        start = 0
        for segment_name, frames in self.segments:
            end = start + frames * self.frame_seqlen
            if segment_name == name:
                return start, end
            start = end
        raise KeyError(f"segment {name!r} not found")

    def spans(self) -> tuple[tuple[str, int, int], ...]:
        spans = []
        start = 0
        for name, frames in self.segments:
            end = start + frames * self.frame_seqlen
            spans.append((name, start, end))
            start = end
        return tuple(spans)


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)


    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # start_frame 是 freqs 时间表的行下标起点。绝对位置模式下它随流式推理无界增长,
        # 而表只有 rope_params_with_offset(1024, ...) 这么长。越界切片不会报错: PyTorch
        # 静默截断 -> 下面的 view(f,1,1,-1) 把剩余元素摊成错误的通道数(仍不报错) ->
        # 直到 x_i * freqs_i 才以 "tensor a (64) vs b (53)" 这种看不出根因的广播错误崩掉。
        if start_frame + f > freqs[0].shape[0]:
            raise ValueError(
                f"RoPE time table overflow: start_frame={start_frame} + f={f} = "
                f"{start_frame + f} > table_len={freqs[0].shape[0]}. "
                f"绝对位置索引超出 rope_params_with_offset 的 1024 位置上限 "
                f"(约 1022 latent 帧)。修法是改用窗口内相对位置重编号 "
                f"(window_relative_rope), 而不是把表加长 —— 加长表治不了 sink<->query "
                f"位置差的外推。"
            )

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)

    return torch.stack(output).type_as(x)


def _cache_index(kv_cache, name):
    """A KV cache's global/local end index as a Python int.

    The streaming server keeps these indices as host ints (see
    wan_sp.reset_causal_caches), so the per-layer bookkeeping never waits on the
    GPU and a whole forward can be replayed from a CUDA graph. Other callers keep
    one-element device tensors.
    """
    value = kv_cache[name]
    return value if isinstance(value, int) else value.item()


def _set_cache_index(kv_cache, name, value):
    if isinstance(kv_cache[name], int):
        kv_cache[name] = value
    else:
        kv_cache[name].fill_(value)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps
        # additional
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        # Runtime flag (NOT register_to_config), toggled by
        # CausalWan22Model.set_dynamic_ref_sink after construction. When True the
        # kv_cache branch reinterprets local_attn_size as the fixed video window W
        # and pins sink = num_ref_frames (passed per forward) instead of sink_size,
        # so the total window is (num_ref + W) frames and varies per batch.
        self.dynamic_ref_sink = False
        # Runtime flag, set by CausalWan22Model.set_window_relative_rope. When True
        # the cache stores BARE keys and RoPE is applied at read time using positions
        # relative to the current window, instead of baking absolute positions in at
        # write time. That bounds the sink<->query position difference (absolute
        # positions make it grow without bound as the clip advances, leaving the
        # range training ever saw) and keeps the RoPE table index constant.
        self.window_relative_rope = False
        # Runtime flag, set by CausalWan22Model.set_pin_first_chunk. When True the
        # first denoised chunk joins the reference frames as sink and is never
        # evicted, giving every later chunk a long-range anchor that does not decay
        # through the autoregressive relay. Orthogonal to window_relative_rope:
        # sink_frames decides who survives eviction, window_relative_rope decides how
        # positions are numbered.
        self.pin_first_chunk = False
        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        num_ref_frames=0,
        num_frame_per_block=1,
        layout=None,
        cache_mode=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        
        # additional
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        # Ulysses sequence parallel: x is this rank's
        # slice of the token sequence. Trade it for the full sequence over
        # num_heads / world_size heads, so the RoPE / KV-cache / window logic below
        # runs unchanged on full-sequence positions and the cache is head-sharded.
        # seq_lens still holds the unsharded token count.
        sequence_parallel = is_sp_enabled()
        if sequence_parallel:
            s = int(seq_lens[0])
            q, k, v = seq_to_head_shard(torch.cat([q, k, v]), s).chunk(3)

        if cache_mode not in ("denoise", "commit"):
            raise ValueError(f"unknown self-attention cache mode {cache_mode!r}")

        if cache_mode == "denoise":
            if layout is None or not layout.has("noisy"):
                raise ValueError("TokenCat denoise requires a noisy segment layout")
            segment_names = tuple(name for name, _ in layout.segments)
            if segment_names not in (("noisy",), ("noisy", "source")):
                raise ValueError(
                    "TokenCat denoise layout must order current tokens as [noisy, source]")
            if layout.total_tokens != s:
                raise ValueError(
                    f"layout covers {layout.total_tokens} tokens but attention received {s}")
            if (layout.has("source") and
                    layout.frames("noisy") != layout.frames("source")):
                raise ValueError("TokenCat denoise requires aligned noisy/source layout")

            frame_seqlen = layout.frame_seqlen
            current_start_frame = current_start // frame_seqlen
            past_first_chunk = current_start >= (
                num_ref_frames + num_frame_per_block) * frame_seqlen
            if self.dynamic_ref_sink:
                pin_frames = (
                    num_frame_per_block
                    if self.pin_first_chunk and past_first_chunk else 0
                )
                sink_frames = num_ref_frames + pin_frames
                history_window_tokens = self.local_attn_size * frame_seqlen
            else:
                sink_frames = self.sink_size
                history_window_tokens = (
                    self.local_attn_size - self.sink_size) * frame_seqlen
            sink_tokens = sink_frames * frame_seqlen
            local_end_index = _cache_index(kv_cache, "local_end_index")

            # Denoising reads the committed reference/history cache, but never writes
            # either cache contents or its logical/physical indices.
            if self.local_attn_size == -1:
                cached_k = kv_cache["k"][:, :local_end_index]
                cached_v = kv_cache["v"][:, :local_end_index]
            else:
                history_start = max(
                    sink_tokens, local_end_index - history_window_tokens)
                if history_start <= sink_tokens:
                    cached_k = kv_cache["k"][:, :local_end_index]
                    cached_v = kv_cache["v"][:, :local_end_index]
                else:
                    cached_k = torch.cat([
                        kv_cache["k"][:, :sink_tokens],
                        kv_cache["k"][:, history_start:local_end_index],
                    ], dim=1)
                    cached_v = torch.cat([
                        kv_cache["v"][:, :sink_tokens],
                        kv_cache["v"][:, history_start:local_end_index],
                    ], dim=1)

            use_relative_rope = (
                self.window_relative_rope and self.local_attn_size != -1)
            if use_relative_rope and cached_k.shape[1] > 0:
                cached_parts = []
                if sink_tokens > 0:
                    sink_grid = grid_sizes.clone()
                    sink_grid[:, 0] = sink_frames
                    cached_parts.append(causal_rope_apply(
                        cached_k[:, :sink_tokens], sink_grid, freqs,
                        start_frame=0))
                history_tokens = cached_k.shape[1] - sink_tokens
                if history_tokens > 0:
                    history_grid = grid_sizes.clone()
                    history_grid[:, 0] = history_tokens // frame_seqlen
                    cached_parts.append(causal_rope_apply(
                        cached_k[:, sink_tokens:], history_grid, freqs,
                        start_frame=sink_frames))
                cached_k = torch.cat(cached_parts, dim=1).type_as(v)

            current_start_position = (
                sink_frames + (cached_k.shape[1] - sink_tokens) // frame_seqlen
                if use_relative_rope else current_start_frame)
            roped_query_parts = []
            roped_key_parts = []
            for _, start, end in layout.spans():
                segment_grid = grid_sizes.clone()
                segment_grid[:, 0] = (end - start) // frame_seqlen
                roped_query_parts.append(causal_rope_apply(
                    q[:, start:end], segment_grid, freqs,
                    start_frame=current_start_position).type_as(v))
                roped_key_parts.append(causal_rope_apply(
                    k[:, start:end], segment_grid, freqs,
                    start_frame=current_start_position).type_as(v))
            roped_query = torch.cat(roped_query_parts, dim=1)
            current_key = torch.cat(roped_key_parts, dim=1)
            attended_k = torch.cat([cached_k, current_key], dim=1)
            attended_v = torch.cat([cached_v, v], dim=1)
            x = flash_attention(roped_query, attended_k, attended_v)
        else:
            # Commit: write the clean reference/history tokens into the cache.
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen
            num_new_tokens = q.shape[1]
            current_end = current_start + num_new_tokens

            if self.dynamic_ref_sink:
                # Gate on current_start (the chunk being generated), NOT on
                # global_end_index: the latter already advanced past chunk0.
                past_first_chunk = current_start >= (
                    num_ref_frames + num_frame_per_block) * frame_seqlen
                pin_frames = (
                    num_frame_per_block
                    if (self.pin_first_chunk and past_first_chunk) else 0
                )
                sink_frames = num_ref_frames + pin_frames
            else:
                sink_frames = self.sink_size
            sink_tokens = sink_frames * frame_seqlen

            # Window-relative RoPE only makes sense when there IS a window; global
            # attention keeps absolute positions.
            use_relative_rope = self.window_relative_rope and self.local_attn_size != -1

            if use_relative_rope:
                # A key's window-relative position changes as the window slides, so
                # store the BARE key; denoise assigns positions after the gather.
                key_to_cache = k
                roped_query = causal_rope_apply(
                    q, grid_sizes, freqs, start_frame=0).type_as(v)
                current_key = causal_rope_apply(
                    k, grid_sizes, freqs, start_frame=0).type_as(v)
            else:
                roped_query = causal_rope_apply(
                    q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
                key_to_cache = current_key = causal_rope_apply(
                    k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
            physical_cache_size = kv_cache["k"].shape[1]
            # local_end_index advances by (current_end - global_end_index), which is
            # only meaningful when this commit rewrites the chunk at the head of the
            # cache (advance 0) or appends exactly one chunk after it. Anything else
            # would leave a zero-filled hole that later reads treat as data.
            global_end_index = _cache_index(kv_cache, "global_end_index")
            cached_end_index = _cache_index(kv_cache, "local_end_index")
            logical_advance = current_end - global_end_index
            if logical_advance not in (0, num_new_tokens):
                raise RuntimeError(
                    f"KV cache logical gap: current_end({current_end}) - "
                    f"global_end_index({global_end_index}) = "
                    f"{logical_advance}, expected 0 (rewriting the current chunk) or "
                    f"{num_new_tokens} (appending one chunk). `current_start` must "
                    f"continue from the cache's global_end_index."
                )
            # Roll only when the physical buffer would overflow; denoise caps reads
            # to the logical window, so the attended context is identical.
            if self.local_attn_size != -1 and (current_end > global_end_index) and (
                    num_new_tokens + cached_end_index > physical_cache_size):
                # Shift existing cache content left to discard the oldest video
                # tokens (the pinned sink stays put). Clone to avoid overlap.
                num_evicted_tokens = num_new_tokens + cached_end_index - physical_cache_size
                num_rolled_tokens = cached_end_index - num_evicted_tokens - sink_tokens
                if num_rolled_tokens < 0:
                    raise RuntimeError(
                        f"KV cache sink does not fit: physical({physical_cache_size}) "
                        f"- num_new({num_new_tokens}) - sink({sink_tokens}) = "
                        f"{num_rolled_tokens} < 0. Raise the cache size or lower "
                        f"sink_size / num_frame_per_block."
                    )
                kv_cache["k"].data[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"].data[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"].data[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"].data[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                local_end_index = cached_end_index + current_end - global_end_index - num_evicted_tokens
            else:
                local_end_index = cached_end_index + current_end - global_end_index
            local_start_index = local_end_index - num_new_tokens
            kv_cache["k"].data[:, local_start_index:local_end_index] = key_to_cache
            kv_cache["v"].data[:, local_start_index:local_end_index] = v
            # The committed tokens attend only to themselves in this pass.
            x = flash_attention(roped_query, current_key, v)
            _set_cache_index(kv_cache, "global_end_index", current_end)
            _set_cache_index(kv_cache, "local_end_index", local_end_index)

        # output
        if sequence_parallel:
            x = head_to_seq_shard(x)
        x = x.flatten(2)
        x = self.o(x)
        return x

class CausalWanCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                cached_k, cached_v = crossattn_cache["k"], crossattn_cache["v"]
                if (cached_k.shape == k.shape and cached_k.dtype == k.dtype
                        and cached_k.device == k.device):
                    # Fill the preallocated buffers instead of rebinding them, so
                    # the cache keeps its addresses across prompts; a captured CUDA
                    # graph reads it by address.
                    cached_k.copy_(k)
                    cached_v.copy_(v)
                else:
                    crossattn_cache["k"] = k
                    crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class CausalWanAttentionBlock(nn.Module):
    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = CausalWanCrossAttention(dim,
                                                num_heads,
                                                (-1, -1),
                                                qk_norm,
                                                eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        num_ref_frames=0,
        num_frame_per_block=1,
        layout=None,
        cache_mode=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        # self-attention
        y = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, kv_cache, current_start, cache_start, num_ref_frames,
            num_frame_per_block, layout, cache_mode)

        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)
        return x


class CausalHead(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWan22Model(ModelMixin, ConfigMixin):
    r"""
    Causal Wan2.2 backbone for streaming TokenCat inference with a KV cache.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 rope_time_offset=0,
                 enable_tokencat=False,
                 tokencat_y_timestep_zero=False):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v', 'ti2v', 'v2v']
        self.model_type = model_type
        self.rope_time_offset = rope_time_offset
        self.enable_tokencat = enable_tokencat
        self.tokencat_y_timestep_zero = tokencat_y_timestep_zero
        # Runtime flag propagated to each block's self_attn by set_dynamic_ref_sink.
        self.dynamic_ref_sink = False
        # Runtime RoPE position layout / pinning, propagated by
        # set_window_relative_rope and set_pin_first_chunk (see ROPE_MODES for the
        # named 2x2 façade over the pair).
        self.window_relative_rope = False
        self.pin_first_chunk = False

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        # RoPE time-axis freqs are built from rope_time_offset (see set_rope_time_offset).
        self.freqs = self._build_rope_freqs(d, rope_time_offset)

        # initialize weights
        self.init_weights()

        self.num_frame_per_block = 1

    @staticmethod
    def _build_rope_freqs(d, rope_time_offset):
        """Build the 3D RoPE freqs table with a given time-axis offset."""
        return torch.cat([
            rope_params_with_offset(1024, d - 4 * (d // 6), num_offset=rope_time_offset),
            rope_params(1024 + rope_time_offset, 2 * (d // 6)),
            rope_params(1024 + rope_time_offset, 2 * (d // 6))
        ], dim=1)

    def set_rope_time_offset(self, rope_time_offset):
        """Rebuild the RoPE freqs for a new time-axis offset.

        Needed because `from_pretrained` constructs the model from config.json
        (defaulting rope_time_offset=0); call this afterwards to switch to the
        desired layout.
        """
        if rope_time_offset == self.rope_time_offset:
            return
        current = getattr(self, "freqs", None)
        # Keep every table built so far: switching back to an offset reuses the
        # same tensor, which CUDA graphs captured for that offset read by address.
        tables = self.__dict__.setdefault("_rope_freqs_by_offset", {})
        if current is not None:
            tables[self.rope_time_offset] = current
        new_freqs = tables.get(rope_time_offset)
        if new_freqs is None or (
                current is not None and new_freqs.device != current.device):
            d = self.dim // self.num_heads
            new_freqs = self._build_rope_freqs(d, rope_time_offset)
            if current is not None:
                new_freqs = new_freqs.to(device=current.device)
        self.freqs = new_freqs
        self.rope_time_offset = rope_time_offset

    def set_dynamic_ref_sink(self, flag: bool):
        """Toggle the per-batch dynamic sink (= num_ref) sliding window.

        Runtime-only (not register_to_config), mirroring num_frame_per_block /
        set_rope_time_offset. When True, local_attn_size is reinterpreted as the
        fixed video window W: each self-attention's kv_cache eviction pins sink =
        num_ref_frames (passed per forward) and uses a logical window of
        (num_ref + W) frames, so the v2v reference images are always attended.
        """
        self.dynamic_ref_sink = flag
        for block in self.blocks:
            block.self_attn.dynamic_ref_sink = flag

    def set_window_relative_rope(self, flag: bool):
        """Toggle window-relative RoPE positions in the kv_cache branch.

        Runtime-only (not register_to_config), mirroring set_dynamic_ref_sink. When
        True the cache stores BARE keys and positions are assigned after the gather,
        relative to the current window: the pinned sink stays at a CONSTANT distance
        from the query instead of drifting apart as the clip grows, and the RoPE
        table index stops growing with the clip length. Requires a window
        (local_attn_size != -1); global attention keeps absolute positions.
        """
        self.window_relative_rope = flag
        for block in self.blocks:
            block.self_attn.window_relative_rope = flag

    def set_pin_first_chunk(self, flag: bool):
        """Also pin the first denoised chunk as sink.

        Runtime-only, orthogonal to set_window_relative_rope: this decides WHO
        survives eviction, that one decides HOW positions are numbered. The pinned
        chunk is num_frame_per_block frames wide (single source of truth), so every
        later chunk keeps a long-range anchor that does not decay through the
        autoregressive relay. Only read inside the dynamic_ref_sink branch.
        """
        self.pin_first_chunk = flag
        for block in self.blocks:
            block.self_attn.pin_first_chunk = flag

    @staticmethod
    def _shard_for_sequence_parallel(hidden_states, modulation):
        """Split the tokens and their per-token modulation across the SP ranks."""
        if modulation.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                "sequence parallel needs per-token modulation, got "
                f"{modulation.shape[1]} modulation rows for "
                f"{hidden_states.shape[1]} tokens")
        return shard_sequence(hidden_states), shard_sequence(modulation)

    def cuda_graph_key(
        self,
        kv_cache,
        crossattn_cache,
        *,
        frame_seqlen,
        current_start,
        cache_start,
        num_ref_frames,
        num_frame_per_block,
        tokencat_phase,
    ):
        """Host-side state a cached TokenCat forward branches on, or None.

        Given equal input shapes, two forwards with equal keys run the same
        kernels with the same launch arguments on the same cache slots: which
        slots the self-attention reads, rolls and writes and which RoPE positions
        it assigns follow from the host-side cache indices, and with
        window-relative RoPE the absolute stream position only enters through its
        offset from the cache's global end. Such forwards can replay one CUDA
        graph. None when that does not hold (absolute RoPE positions, device-side
        cache indices).
        """
        if tokencat_phase not in ("denoise", "commit"):
            return None
        attentions = [block.self_attn for block in self.blocks]
        if any(attn.local_attn_size == -1 or not attn.window_relative_rope
               for attn in attentions):
            return None
        indices = {
            (cache["global_end_index"], cache["local_end_index"])
            for cache in kv_cache
        }
        if len(indices) != 1:
            return None
        global_end_index, local_end_index = indices.pop()
        if not (isinstance(global_end_index, int) and isinstance(local_end_index, int)):
            return None
        crossattn_init = {cache["is_init"] for cache in crossattn_cache}
        flags = {
            (attn.dynamic_ref_sink, attn.pin_first_chunk, attn.local_attn_size,
             attn.sink_size)
            for attn in attentions
        }
        if len(crossattn_init) != 1 or len(flags) != 1:
            return None
        if num_frame_per_block is None:
            num_frame_per_block = self.num_frame_per_block
        past_first_chunk = current_start >= (
            num_ref_frames + num_frame_per_block) * frame_seqlen
        return (
            tokencat_phase, num_ref_frames, num_frame_per_block, frame_seqlen,
            current_start - global_end_index,
            None if cache_start is None else cache_start - current_start,
            local_end_index, past_first_chunk, crossattn_init.pop(),
            self.rope_time_offset, flags.pop(),
        )

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        y,
        kv_cache,
        crossattn_cache,
        current_start,
        cache_start,
        num_ref_frames,
        tokencat_phase,
        num_frame_per_block=None,
    ):
        if num_frame_per_block is None:
            num_frame_per_block = self.num_frame_per_block
        if tokencat_phase not in ("denoise", "commit"):
            raise ValueError(
                f"unknown TokenCat inference phase {tokencat_phase!r}")
        if tokencat_phase == "commit" and y is not None:
            raise ValueError(
                "TokenCat reference/history commit must not include source tokens")

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # TokenCat applies the same 48-channel patch embedding to noisy/clean x
        # and source y independently, then concatenates their token sequences.
        x_patches = [self.patch_embedding(sample.unsqueeze(0)) for sample in x]
        grid_sizes = torch.stack([
            torch.tensor(patch.shape[2:], dtype=torch.long)
            for patch in x_patches
        ])
        x_tokens = torch.cat([
            patch.flatten(2).transpose(1, 2) for patch in x_patches
        ])
        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        layout = None
        if tokencat_phase == "denoise":
            noisy_frames = int(grid_sizes[0, 0].item())
            segments = [("noisy", noisy_frames)]
            packed_parts = [x_tokens]
            if y is not None:
                y_patches = [
                    self.patch_embedding(sample.unsqueeze(0)) for sample in y
                ]
                y_grids = torch.stack([
                    torch.tensor(patch.shape[2:], dtype=torch.long)
                    for patch in y_patches
                ])
                if not torch.equal(grid_sizes, y_grids):
                    raise ValueError(
                        "TokenCat noisy/source inference grids must match")
                y_tokens = torch.cat([
                    patch.flatten(2).transpose(1, 2) for patch in y_patches
                ])
                segments.append(("source", int(y_grids[0, 0].item())))
                packed_parts.append(y_tokens)
            layout = SeqLayout(
                frame_seqlen=frame_seqlen,
                segments=tuple(segments),
            )
            hidden_states = torch.cat(packed_parts, dim=1)
        else:
            hidden_states = x_tokens

        if hidden_states.shape[1] > seq_len:
            raise ValueError(
                f"TokenCat inference length {hidden_states.shape[1]} exceeds "
                f"seq_len {seq_len}")

        embedding = self.time_embedding(
            sinusoidal_embedding_1d(
                self.freq_dim, t.flatten()).type_as(hidden_states))
        modulation = self.time_projection(embedding).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        if tokencat_phase == "denoise" and y is not None:
            source_modulation = modulation
            if self.tokencat_y_timestep_zero:
                source_embedding = self.time_embedding(
                    sinusoidal_embedding_1d(
                        self.freq_dim, torch.zeros_like(t).flatten()
                    ).type_as(hidden_states))
                source_modulation = self.time_projection(
                    source_embedding).unflatten(
                        1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            modulation = torch.cat([modulation, source_modulation], dim=1)

        context_lens = None
        context = self.text_embedding(torch.stack([
            torch.cat([
                sample,
                sample.new_zeros(
                    self.text_len - sample.size(0), sample.size(1)),
            ])
            for sample in context
        ]))
        seq_lens = torch.full(
            (hidden_states.shape[0],), hidden_states.shape[1], dtype=torch.long)
        kwargs = dict(
            e=modulation,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            current_start=current_start,
            cache_start=cache_start,
            num_ref_frames=num_ref_frames,
            num_frame_per_block=num_frame_per_block,
            layout=layout,
            cache_mode=tokencat_phase,
        )
        # Ulysses sequence parallel: run the blocks on this rank's slice of the
        # tokens and re-assemble the full sequence afterwards; self-attention
        # all-to-alls internally (see CausalWanSelfAttention).
        if is_sp_enabled():
            hidden_states, kwargs["e"] = self._shard_for_sequence_parallel(
                hidden_states, modulation)
        for block_index, block in enumerate(self.blocks):
            kwargs["kv_cache"] = kv_cache[block_index]
            kwargs["crossattn_cache"] = crossattn_cache[block_index]
            hidden_states = block(hidden_states, **kwargs)
        if is_sp_enabled():
            hidden_states = gather_sequence(hidden_states, int(seq_lens[0]))

        if layout is not None:
            noisy_start, noisy_end = layout.span("noisy")
            hidden_states = hidden_states[:, noisy_start:noisy_end]
        head_embedding = embedding.unflatten(
            dim=0, sizes=t.shape).unsqueeze(2)
        output = self.head(hidden_states, head_embedding)
        return torch.stack(self.unpatchify(output, grid_sizes))

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
