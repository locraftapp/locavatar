"""Standalone XVAEChunkCausal for JoyAI-Video-Edit-1.1 (zero diffusers dependency)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from safetensors.torch import load_file
from torch import Tensor, nn
import torch.nn.functional as F

CACHE_T = 1


class DiagonalGaussianDistribution:
    def __init__(self, parameters: Tensor, deterministic: bool = False):
        dim = 2 if parameters.ndim == 3 else 1
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=dim)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.zeros_like(self.mean) if deterministic else torch.exp(0.5 * self.logvar)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        if self.deterministic:
            return self.mean
        eps = torch.randn(self.mean.shape, generator=generator, device=self.mean.device, dtype=self.mean.dtype)
        return self.mean + self.std * eps

    def mode(self) -> Tensor:
        return self.mean


@dataclass
class EncoderOutput:
    latent_dist: DiagonalGaussianDistribution


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = False, bias: bool = False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=1 if self.channel_first else -1) * self.scale * self.gamma + self.bias


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.norm = RMSNorm(in_channels, channel_first=True, images=False)
        self.q = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, h, w = x.shape
        h_in = self.norm(x)
        q = rearrange(self.q(h_in), "b c t h w -> (b t) 1 (h w) c")
        k = rearrange(self.k(h_in), "b c t h w -> (b t) 1 (h w) c")
        v = rearrange(self.v(h_in), "b c t h w -> (b t) 1 (h w) c")
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "(b t) 1 (h w) c -> b c t h w", b=b, t=t, h=h, w=w)
        return x + self.proj_out(out)


class ChunkCausalConv3d(nn.Conv3d):
    def __init__(self, chunk_size: int, in_channels: int, out_channels: int,
                 kernel_size: int | tuple[int, int, int],
                 stride: int | tuple[int, int, int] = 1,
                 padding: int | tuple[int, int, int] = 0):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.chunk_size = chunk_size
        self._is_1x1 = (self.padding[0] == 0)
        if not self._is_1x1:
            assert self.padding[0] == 1
            self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 0, 0)
            self.padding = (0, 0, 0)

    def forward(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
        if self._is_1x1:
            return super().forward(x)
        padding_front = cache_x.to(x.device) if cache_x is not None else x
        x = torch.cat([padding_front, x, x[:, :, -1:, :, :]], dim=2)
        x = F.pad(x, list(self._padding))
        return super().forward(x)


class ResidualBlock(nn.Module):
    def __init__(self, chunk_size: int, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = RMSNorm(in_channels, channel_first=True, images=False)
        self.conv1 = ChunkCausalConv3d(chunk_size, in_channels, out_channels, 3, 1, 1)
        self.norm2 = RMSNorm(out_channels, channel_first=True, images=False)
        self.conv2 = ChunkCausalConv3d(chunk_size, out_channels, out_channels, 3, 1, 1)
        if in_channels != out_channels:
            self.nin_shortcut = ChunkCausalConv3d(chunk_size, in_channels, out_channels, 1, 1, 0)

    def forward(self, x: Tensor, feat_cache=None, feat_idx=None) -> Tensor:
        shortcut = x
        x = swish(self.norm1(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv1(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        x = swish(self.norm2(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv2(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv2(x)
        if self.in_channels != self.out_channels:
            shortcut = self.nin_shortcut(shortcut)
        return x + shortcut


class DownsampleBlock(nn.Module):
    def __init__(self, chunk_size: int, in_channels: int, out_channels: int, temporal_downsample: bool):
        super().__init__()
        factor = 8 if temporal_downsample else 4
        self.conv = ChunkCausalConv3d(chunk_size, in_channels, out_channels // factor, 3, 1, 1)
        self.temporal_downsample = temporal_downsample
        self.group_size = factor * in_channels // out_channels

    def forward(self, x: Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> Tensor:
        r1 = 2 if self.temporal_downsample else 1
        shortcut = torch.cat([x[:, :, :1, :, :], x], dim=2) if (self.temporal_downsample and first_chunk) else x
        shortcut = rearrange(shortcut, "b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w", r1=r1, r2=2, r3=2)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv(x)
        if self.temporal_downsample and first_chunk:
            x = torch.cat([x[:, :, :1, :, :], x], dim=2)
        x = rearrange(x, "b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w", r1=r1, r2=2, r3=2)
        B, C, T, H, W = shortcut.shape
        shortcut = shortcut.view(B, x.shape[1], self.group_size, T, H, W).mean(dim=2)
        return x + shortcut


class UpsampleBlock(nn.Module):
    def __init__(self, chunk_size: int, in_channels: int, out_channels: int, temporal_upsample: bool):
        super().__init__()
        factor = 8 if temporal_upsample else 4
        self.conv = ChunkCausalConv3d(chunk_size, in_channels, out_channels * factor, 3, 1, 1)
        self.temporal_upsample = temporal_upsample
        self.repeats = factor * out_channels // in_channels

    def forward(self, x: Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> Tensor:
        r1 = 2 if self.temporal_upsample else 1
        shortcut = x.repeat_interleave(repeats=self.repeats, dim=1)
        shortcut = rearrange(shortcut, "b (r1 r2 r3 c) f h w -> b c (f r1) (h r2) (w r3)", r1=r1, r2=2, r3=2)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv(x)
        x = rearrange(x, "b (r1 r2 r3 c) f h w -> b c (f r1) (h r2) (w r3)", r1=r1, r2=2, r3=2)
        x = x + shortcut
        if self.temporal_upsample and first_chunk:
            x = x[:, :, 1:, :, :]
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels: int, z_channels: int, num_res_blocks: int,
                 block_in_channels: tuple[int, ...], temporal_downsample: tuple[bool, ...], chunk_size: int):
        super().__init__()
        cur_cs = chunk_size
        self.conv_in = ChunkCausalConv3d(cur_cs, in_channels, block_in_channels[0], 3, 1, 1)
        self.down_blocks = nn.ModuleList([])
        for i_level, block_in in enumerate(block_in_channels):
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResidualBlock(cur_cs, block_in, block_in))
            if i_level != len(block_in_channels) - 1:
                block_out = block_in_channels[i_level + 1]
                self.down_blocks.append(DownsampleBlock(cur_cs, block_in, block_out, temporal_downsample[i_level]))
                if temporal_downsample[i_level]:
                    cur_cs //= 2
        self.mid_blocks = nn.ModuleList([
            ResidualBlock(cur_cs, block_in, block_in),
            AttnBlock(block_in),
            ResidualBlock(cur_cs, block_in, block_in),
        ])
        self.norm_out = RMSNorm(block_in, channel_first=True, images=False)
        self.conv_out = ChunkCausalConv3d(cur_cs, block_in, 2 * z_channels, 3, 1, 1)

    def forward(self, x: Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> Tensor:
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv_in(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        for block in self.down_blocks:
            if isinstance(block, DownsampleBlock):
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
            else:
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        for block in self.mid_blocks:
            if isinstance(block, ResidualBlock):
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx)
            else:
                x = block(x)
        x = swish(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv_out(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class Decoder(nn.Module):
    def __init__(self, z_channels: int, out_channels: int, num_res_blocks: int,
                 block_in_channels: tuple[int, ...], temporal_upsample: tuple[bool, ...], chunk_size: int):
        super().__init__()
        cur_cs = chunk_size // (2 ** sum(temporal_upsample))
        block_in = block_in_channels[0]
        self.conv_in = ChunkCausalConv3d(cur_cs, z_channels, block_in, 3, 1, 1)
        self.mid_blocks = nn.ModuleList([
            ResidualBlock(cur_cs, block_in, block_in),
            AttnBlock(block_in),
            ResidualBlock(cur_cs, block_in, block_in),
        ])
        self.up_blocks = nn.ModuleList([])
        for i_level, block_in in enumerate(block_in_channels):
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(ResidualBlock(cur_cs, block_in, block_in))
            if i_level != len(block_in_channels) - 1:
                block_out = block_in_channels[i_level + 1]
                self.up_blocks.append(UpsampleBlock(cur_cs, block_in, block_out, temporal_upsample[i_level]))
                if temporal_upsample[i_level]:
                    cur_cs *= 2
        self.norm_out = RMSNorm(block_in, channel_first=True, images=False)
        self.conv_out = ChunkCausalConv3d(cur_cs, block_in, out_channels, 3, 1, 1)

    def forward(self, x: Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> Tensor:
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv_in(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        for block in self.mid_blocks:
            if isinstance(block, ResidualBlock):
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx)
            else:
                x = block(x)
        for block in self.up_blocks:
            if isinstance(block, UpsampleBlock):
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
            else:
                x = block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = swish(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            x = self.conv_out(x, cache_x=feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class Stem(nn.Module):
    def __init__(self, channels: int, stride: int = 3, group: int = 2):
        super().__init__()
        self.stride = stride
        self.group = group
        self.proj = nn.Conv2d(channels * stride * stride, channels * group * group, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, h, w = x.shape
        if h % self.stride != 0 or w % self.stride != 0:
            return x
        oh, ow = h * self.group // self.stride, w * self.group // self.stride
        z = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        z = F.pixel_unshuffle(z, self.stride)
        z = self.proj(z)
        z = F.pixel_shuffle(z, self.group)
        return z.reshape(b, t, c, oh, ow).permute(0, 2, 1, 3, 4)


class HeadResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pw(self.act(self.dw(x)))


class Head(nn.Module):
    def __init__(self, channels: int, scale: float = 1.5, hidden: int = 32, num_blocks: int = 4, mid_channels: int = 12):
        super().__init__()
        self.scale = float(scale)
        self.conv_in = nn.Conv2d(channels, hidden, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=False)
        self.blocks = nn.Sequential(*[HeadResBlock(hidden) for _ in range(num_blocks)])
        self.reduce = nn.Conv2d(hidden, mid_channels, kernel_size=3, padding=1)
        self.conv_out = nn.Conv2d(mid_channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, h, w = x.shape
        oh, ow = round(h * self.scale), round(w * self.scale)
        z = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        f = self.reduce(self.blocks(self.act(self.conv_in(z))))
        f = F.interpolate(f, size=(oh, ow), mode="bilinear", align_corners=False)
        residual = self.conv_out(f)
        base = F.interpolate(z, size=(oh, ow), mode="bilinear", align_corners=False)
        out = (base + residual).clamp(-1.0, 1.0)
        return out.reshape(b, t, c, oh, ow).permute(0, 2, 1, 3, 4)


class XVAEChunkCausal(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: int,
        latent_channels: int,
        layers_per_block: int,
        block_in_channels: list[int] | tuple[int, ...],
        temporal_downsample: list[bool] | tuple[bool, ...],
        chunk_size: int,
        latents_mean: list[float] | None = None,
        latents_std: list[float] | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.latent_channels = latent_channels
        self.ffactor_spatial = patch_size * (2 ** (len(temporal_downsample) - 1))
        self.ffactor_temporal = 2 ** sum(temporal_downsample)
        self.chunk_size = chunk_size
        self.register_buffer("latents_mean_buf", torch.tensor(latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("latents_std_buf", torch.tensor(latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)

        self.stem = Stem(in_channels)
        self.encoder = Encoder(
            in_channels=in_channels * (patch_size ** 2),
            z_channels=latent_channels,
            num_res_blocks=layers_per_block,
            block_in_channels=tuple(block_in_channels),
            temporal_downsample=tuple(temporal_downsample),
            chunk_size=chunk_size,
        )
        self.decoder = Decoder(
            z_channels=latent_channels,
            out_channels=out_channels * (patch_size ** 2),
            num_res_blocks=layers_per_block,
            block_in_channels=tuple(reversed(block_in_channels)),
            temporal_upsample=tuple(temporal_downsample),
            chunk_size=chunk_size,
        )
        self.head = Head(out_channels)
        self._enc_conv_num = sum(isinstance(m, ChunkCausalConv3d) for m in self.encoder.modules())
        self._dec_conv_num = sum(isinstance(m, ChunkCausalConv3d) for m in self.decoder.modules())

    @classmethod
    def from_pretrained(cls, vae_dir: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> "XVAEChunkCausal":
        vae_dir = Path(vae_dir)
        cfg = json.loads((vae_dir / "config.json").read_text())
        model = cls(
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            patch_size=cfg["patch_size"],
            latent_channels=cfg["latent_channels"],
            layers_per_block=cfg["layers_per_block"],
            block_in_channels=cfg["block_in_channels"],
            temporal_downsample=cfg["temporal_downsample"],
            chunk_size=cfg["chunk_size"],
            latents_mean=cfg["latents_mean"],
            latents_std=cfg["latents_std"],
        )
        sd = load_file(str(vae_dir / "diffusion_pytorch_model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=True)
        model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        for m in model.modules():
            if isinstance(m, nn.Conv3d):
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
        return model

    def normalize(self, z: Tensor) -> Tensor:
        mean = self.latents_mean_buf.to(device=z.device, dtype=z.dtype)
        std = self.latents_std_buf.to(device=z.device, dtype=z.dtype)
        return (z - mean) / std

    def denormalize(self, z: Tensor) -> Tensor:
        mean = self.latents_mean_buf.to(device=z.device, dtype=z.dtype)
        std = self.latents_std_buf.to(device=z.device, dtype=z.dtype)
        return z * std + mean

    @staticmethod
    def patchify(x: Tensor, patch_size: int) -> Tensor:
        if patch_size == 1:
            return x
        return rearrange(x, "b c t (h r1) (w r2) -> b (c r1 r2) t h w", r1=patch_size, r2=patch_size)

    @staticmethod
    def unpatchify(x: Tensor, patch_size: int) -> Tensor:
        if patch_size == 1:
            return x
        return rearrange(x, "b (r1 r2 c) t h w -> b c t (h r1) (w r2)", r1=patch_size, r2=patch_size)

    @torch.no_grad()
    def encode(self, x: Tensor, normalize: bool = True, deterministic: bool = False) -> Tensor:
        x = self.stem(x)
        x = self.patchify(x, self.patch_size)
        enc_feat_map = [None] * self._enc_conv_num
        out = []
        iter_ = 1 + math.ceil((x.shape[2] - 1) / self.chunk_size)
        for i in range(iter_):
            feat_idx = [0]
            if i == 0:
                h = self.encoder(x[:, :, :1], feat_cache=enc_feat_map, feat_idx=feat_idx, first_chunk=True)
            else:
                h = self.encoder(
                    x[:, :, 1 + (i - 1) * self.chunk_size: 1 + i * self.chunk_size],
                    feat_cache=enc_feat_map,
                    feat_idx=feat_idx,
                    first_chunk=False,
                )
            out.append(h)
        h_all = torch.cat(out, dim=2)
        post = DiagonalGaussianDistribution(h_all, deterministic=deterministic)
        z = post.mode() if deterministic else post.sample()
        return self.normalize(z) if normalize else z

    @torch.no_grad()
    def decode(self, z: Tensor, denormalize: bool = True) -> Tensor:
        if denormalize:
            z = self.denormalize(z)
        latent_chunk_size = self.chunk_size // self.ffactor_temporal
        dec_feat_map = [None] * self._dec_conv_num
        decoded = []
        iter_ = 1 + math.ceil((z.shape[2] - 1) / latent_chunk_size)
        for i in range(iter_):
            feat_idx = [0]
            if i == 0:
                h = self.decoder(z[:, :, :1], feat_cache=dec_feat_map, feat_idx=feat_idx, first_chunk=True)
            else:
                h = self.decoder(
                    z[:, :, 1 + (i - 1) * latent_chunk_size: 1 + i * latent_chunk_size],
                    feat_cache=dec_feat_map,
                    feat_idx=feat_idx,
                    first_chunk=False,
                )
            decoded.append(h)
        out = torch.cat(decoded, dim=2)
        out = self.unpatchify(out, self.patch_size)
        return self.head(out)
