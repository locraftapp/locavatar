"""Standalone RTX 4090 (sm_89) JoyAI-Video-Edit-1.1 Causal MMDiT + FlowMatchDiscreteScheduler.

Zero diffusers / joyomni_ops dependency:
- Image stream: Fp8Linear4090 (torch._scaled_mm fast_accum, 7.50 GiB)
- Text stream:  Int4Linear4090 (Triton INT4 g128 -> BF16, 3.75 GiB)
- Attention:    PyTorch SDPA (cuDNN / FlashAttention-2)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from quant_ops import (
    Fp8Linear4090,
    Int4Linear4090,
    apply_rotary_emb,
    fused_add_gate,
    fused_layernorm_modulate,
    fused_qk_norm_rope_3d,
    rmsnorm_qk,
)

SOURCE_ID_TARGET = 0.0
SOURCE_ID_EDIT_CONDITION = 1.0
SOURCE_ID_EXTRA_REF_IMAGE = 2.0
SELF_ATTN_MODE_REF_IMAGE_CACHE = "ref_image_cache"
TIME_FREQ_DIM = 256
NORM_EPS = 1e-6
NUM_MODULATION_CHUNKS = 6
_SDPA_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


def get_1d_rotary_pos_embed(dim: int, pos: torch.Tensor, theta: float = 256.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32)[: dim // 2] / dim))
    angles = torch.outer(pos.float(), freqs)
    return angles.cos().repeat_interleave(2, dim=1), angles.sin().repeat_interleave(2, dim=1)


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int = 256) -> torch.Tensor:
    """Matches diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half_dim = embedding_dim // 2
    exponent = -math.log(10000.0) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
    emb = timesteps.float().unsqueeze(1) * torch.exp(exponent).unsqueeze(0)
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class FlowMatchDiscreteScheduler:
    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.159, reverse: bool = True):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.reverse = reverse
        self.sigmas: torch.Tensor = torch.empty(0)
        self.timesteps: torch.Tensor = torch.empty(0)
        self._step_index: int = 0

    def sd3_time_shift(self, t: torch.Tensor) -> torch.Tensor:
        return (self.shift * t) / (1.0 + (self.shift - 1.0) * t)

    def set_timesteps(self, num_inference_steps: int, device: torch.device) -> None:
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1, dtype=torch.float32)
        sigmas = self.sd3_time_shift(sigmas)
        if not self.reverse:
            sigmas = 1.0 - sigmas
        self.sigmas = sigmas.to(device=device)
        self.timesteps = (self.sigmas[:-1] * self.num_train_timesteps).to(dtype=torch.float32, device=device)
        self._step_index = 0

    def step(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        dt = self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]
        prev = sample.float() + model_output.float() * dt
        self._step_index += 1
        return prev


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm_qk(x, self.weight, self.eps)


class ModulateWan(nn.Module):
    def __init__(self, hidden_size: int, factor: int = 6):
        super().__init__()
        self.factor = factor
        self.modulate_table = nn.Parameter(torch.zeros(1, factor, hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if x.ndim != 3:
            x = x.unsqueeze(1)
        return [o.squeeze(1) for o in (self.modulate_table + x).chunk(self.factor, dim=1)]


class QuantFeedForward(nn.Module):
    """Matches diffusers FeedForward(hidden_size, inner_dim, activation_fn='gelu-approximate') keys."""

    def __init__(self, hidden_size: int, inner_dim: int, linear_cls):
        super().__init__()
        self.proj_in = linear_cls(hidden_size, inner_dim, has_bias=True)
        self.proj_out = linear_cls(inner_dim, hidden_size, has_bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(F.gelu(self.proj_in(x), approximate="tanh"))


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(self, dim: int = 4096, time_freq_dim: int = 256, time_proj_dim: int = 4096 * 6, text_embed_dim: int = 4096):
        super().__init__()
        self.time_freq_dim = time_freq_dim
        self.time_embedder = nn.Module()
        self.time_embedder.linear_1 = nn.Linear(time_freq_dim, dim, dtype=torch.bfloat16)
        self.time_embedder.linear_2 = nn.Linear(dim, dim, dtype=torch.bfloat16)
        self.time_proj = nn.Linear(dim, time_proj_dim, dtype=torch.bfloat16)
        self.text_embedder = nn.Module()
        self.text_embedder.linear_1 = nn.Linear(text_embed_dim, dim, dtype=torch.bfloat16)
        self.text_embedder.linear_2 = nn.Linear(dim, dim, dtype=torch.bfloat16)

    def forward(self, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t_emb = get_timestep_embedding(timestep.flatten(), self.time_freq_dim).to(dtype=torch.bfloat16)
        temb = self.time_embedder.linear_2(F.silu(self.time_embedder.linear_1(t_emb)))
        t_proj = self.time_proj(F.silu(temb))
        txt = self.text_embedder.linear_2(F.gelu(self.text_embedder.linear_1(encoder_hidden_states), approximate="tanh"))
        return t_proj, txt


def _sdpa_nhd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_h = q.transpose(1, 2)
    k_h = k.transpose(1, 2)
    v_h = v.transpose(1, 2)
    with sdpa_kernel(_SDPA_BACKENDS, set_priority=True):
        out = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False)
    return out.transpose(1, 2)


class MMDoubleStreamBlock4090(nn.Module):
    def __init__(self, hidden_size: int = 4096, heads_num: int = 32, mlp_width_ratio: float = 4.0, txt_mode: str = "int4"):
        super().__init__()
        self.heads_num = heads_num
        head_dim = hidden_size // heads_num
        mlp_hidden = int(hidden_size * mlp_width_ratio)
        txt_cls = Int4Linear4090 if txt_mode == "int4" else Fp8Linear4090

        self.img_mod = ModulateWan(hidden_size, NUM_MODULATION_CHUNKS)
        self.img_attn_qkv = Fp8Linear4090(hidden_size, hidden_size * 3, has_bias=True)
        self.img_attn_q_norm = RMSNorm(head_dim, eps=NORM_EPS)
        self.img_attn_k_norm = RMSNorm(head_dim, eps=NORM_EPS)
        self.img_attn_proj = Fp8Linear4090(hidden_size, hidden_size, has_bias=True)
        self.img_mlp = QuantFeedForward(hidden_size, mlp_hidden, Fp8Linear4090)

        self.txt_mod = ModulateWan(hidden_size, NUM_MODULATION_CHUNKS)
        self.txt_attn_qkv = txt_cls(hidden_size, hidden_size * 3, has_bias=True)
        self.txt_attn_q_norm = RMSNorm(head_dim, eps=NORM_EPS)
        self.txt_attn_k_norm = RMSNorm(head_dim, eps=NORM_EPS)
        self.txt_attn_proj = txt_cls(hidden_size, hidden_size, has_bias=True)
        self.txt_mlp = QuantFeedForward(hidden_size, mlp_hidden, txt_cls)

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        vec: torch.Tensor,
        vis_freqs_cis: Tuple[torch.Tensor, torch.Tensor],
        cached_k: Optional[torch.Tensor] = None,
        cached_v: Optional[torch.Tensor] = None,
        skip_text_stream: bool = False,
        kv_cache_pre_rope: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_m1_sh, img_m1_sc, img_m1_g, img_m2_sh, img_m2_sc, img_m2_g = self.img_mod(vec)

        img_mod = fused_layernorm_modulate(img, img_m1_sh, img_m1_sc, eps=NORM_EPS)
        img_qkv = self.img_attn_qkv(img_mod).view(img.shape[0], img.shape[1], 3, self.heads_num, -1)
        img_q, img_k, img_v = img_qkv[:, :, 0], img_qkv[:, :, 1], img_qkv[:, :, 2]

        img_k_for_cache = rmsnorm_qk(img_k, self.img_attn_k_norm.weight, NORM_EPS) if kv_cache_pre_rope else None
        img_q, img_k = fused_qk_norm_rope_3d(
            img_q, img_k, self.img_attn_q_norm.weight, self.img_attn_k_norm.weight, vis_freqs_cis, eps=NORM_EPS
        )
        if not kv_cache_pre_rope:
            img_k_for_cache = img_k

        if skip_text_stream:
            q, k, v = img_q, img_k, img_v
        else:
            txt_m1_sh, txt_m1_sc, txt_m1_g, txt_m2_sh, txt_m2_sc, txt_m2_g = self.txt_mod(vec)
            txt_mod = fused_layernorm_modulate(txt, txt_m1_sh, txt_m1_sc, eps=NORM_EPS)
            txt_qkv = self.txt_attn_qkv(txt_mod).view(txt.shape[0], txt.shape[1], 3, self.heads_num, -1)
            txt_q, txt_k, txt_v = txt_qkv[:, :, 0], txt_qkv[:, :, 1], txt_qkv[:, :, 2]
            txt_q = self.txt_attn_q_norm(txt_q).to(txt_v.dtype)
            txt_k = self.txt_attn_k_norm(txt_k).to(txt_v.dtype)
            q = torch.cat((img_q, txt_q), dim=1)
            k = torch.cat((img_k, txt_k), dim=1)
            v = torch.cat((img_v, txt_v), dim=1)

        if cached_k is not None:
            k = torch.cat([cached_k, k], dim=1)
            v = torch.cat([cached_v, v], dim=1)

        attn = _sdpa_nhd(q, k, v).flatten(2, 3)
        if skip_text_stream:
            img_attn = attn
        else:
            img_attn, txt_attn = attn[:, : img.shape[1]], attn[:, img.shape[1]:]

        img = fused_add_gate(img, self.img_attn_proj(img_attn), img_m1_g)
        img_mod2 = fused_layernorm_modulate(img, img_m2_sh, img_m2_sc, eps=NORM_EPS)
        img = fused_add_gate(img, self.img_mlp(img_mod2), img_m2_g)

        if not skip_text_stream:
            txt = fused_add_gate(txt, self.txt_attn_proj(txt_attn), txt_m1_g)
            txt_mod2 = fused_layernorm_modulate(txt, txt_m2_sh, txt_m2_sc, eps=NORM_EPS)
            txt = fused_add_gate(txt, self.txt_mlp(txt_mod2), txt_m2_g)

        return img, txt, img_k_for_cache, img_v


class JoyAIDiT4090(nn.Module):
    def __init__(
        self,
        hidden_size: int = 4096,
        in_channels: int = 64,
        out_channels: int = 64,
        heads_num: int = 32,
        depth: int = 40,
        text_states_dim: int = 4096,
        rope_dim_list: Tuple[int, int, int] = (16, 56, 56),
        theta: float = 256.0,
        source_id_rope_dim: int = 128,
        source_id_rope_theta: float = 256.0,
        txt_mode: str = "int4",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads_num = heads_num
        self.depth = depth
        self.rope_dim_list = rope_dim_list
        self.theta = theta
        self.source_id_rope_dim = source_id_rope_dim
        self.source_id_rope_theta = source_id_rope_theta

        self.img_in = nn.Conv3d(in_channels, hidden_size, kernel_size=(1, 1, 1), stride=(1, 1, 1), dtype=torch.bfloat16)
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=hidden_size,
            time_freq_dim=TIME_FREQ_DIM,
            time_proj_dim=hidden_size * NUM_MODULATION_CHUNKS,
            text_embed_dim=text_states_dim,
        )
        self.double_blocks = nn.ModuleList([
            MMDoubleStreamBlock4090(hidden_size, heads_num, 4.0, txt_mode=txt_mode)
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=NORM_EPS)
        self.proj_out = nn.Linear(hidden_size, out_channels, dtype=torch.bfloat16)

        self.kv_cache: Dict[int, Dict[int, Dict[str, torch.Tensor | bool]]] = {}

    @classmethod
    def from_quantized_safetensors(cls, path: str | Path, device: torch.device) -> "JoyAIDiT4090":
        path = Path(path)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            txt_mode = "fp8" if meta.get("txt_quant") == "fp8_e4m3_per_channel" else "int4"
            model = cls(txt_mode=txt_mode)
            # Build exact key remapping from official JoyAI state_dict names -> our clean module names
            state = {}
            for k in f.keys():
                nk = k.replace(".img_mlp.net.0.proj.", ".img_mlp.proj_in.")
                nk = nk.replace(".img_mlp.net.2.", ".img_mlp.proj_out.")
                nk = nk.replace(".txt_mlp.net.0.proj.", ".txt_mlp.proj_in.")
                nk = nk.replace(".txt_mlp.net.2.", ".txt_mlp.proj_out.")
                state[nk] = f.get_tensor(k)
        missing, unexpected = model.load_state_dict(state, strict=True)
        assert not missing and not unexpected, f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        del state
        model = model.to(device=device).eval().requires_grad_(False)
        return model

    def reset_kv_cache(self) -> None:
        self.kv_cache.clear()

    def evict_kv_cache(self, keep_ids: set[int]) -> None:
        for cid in list(self.kv_cache.keys()):
            if cid not in keep_ids:
                del self.kv_cache[cid]

    def get_rotary_pos_embed(self, frame_ids: torch.Tensor, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        device = frame_ids.device
        t_pos = frame_ids.float()
        hw = h * w
        n_frames = t_pos.numel() // hw
        hy = torch.arange(h, dtype=torch.float32, device=device)
        wx = torch.arange(w, dtype=torch.float32, device=device)
        hg, wg = torch.meshgrid(hy, wx, indexing="ij")
        h_pos = hg.reshape(-1).repeat(n_frames)
        w_pos = wg.reshape(-1).repeat(n_frames)
        cos_list, sin_list = [], []
        for dim, pos in zip(self.rope_dim_list, (t_pos, h_pos, w_pos)):
            c, s = get_1d_rotary_pos_embed(dim, pos, theta=self.theta)
            cos_list.append(c)
            sin_list.append(s)
        return torch.cat(cos_list, dim=1), torch.cat(sin_list, dim=1)

    def generate_source_id_rope(self, source_id: torch.Tensor, head_dim: int, device: torch.device, dtype: torch.dtype):
        role_dim = max(0, min(self.source_id_rope_dim, head_dim))
        half_head = head_dim // 2
        cos_half = torch.ones(*source_id.shape, half_head, device=device, dtype=torch.float32)
        sin_half = torch.zeros(*source_id.shape, half_head, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (self.source_id_rope_theta ** (torch.arange(0, role_dim, 2, device=device, dtype=torch.float32) / role_dim))
        angles = source_id.unsqueeze(-1) * inv_freq
        cos_half[..., : role_dim // 2] = torch.cos(angles)
        sin_half[..., : role_dim // 2] = torch.sin(angles)
        return cos_half.repeat_interleave(2, dim=-1).to(dtype), sin_half.repeat_interleave(2, dim=-1).to(dtype)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        ref_video_latent: Optional[torch.Tensor] = None,
        current_temporal_ids: Optional[torch.Tensor] = None,
        cached_temporal_ids: Optional[torch.Tensor] = None,
        kv_cache_mode: Optional[str] = None,
        kv_cache_chunk_id: Optional[int] = None,
        kv_cache_selected_chunk_ids: Optional[List[int]] = None,
        kv_cache_pre_rope: bool = False,
        self_attn_input_mode: Optional[str] = None,
        skip_text_stream: bool = False,
    ) -> torch.Tensor:
        B, C, T, H, W = hidden_states.shape
        device = hidden_states.device
        cur_seq_len = T * H * W

        hidden_tokens = self.img_in(hidden_states).flatten(2).transpose(1, 2)
        t_ids = torch.arange(T, device=device, dtype=torch.long) if current_temporal_ids is None else current_temporal_ids[0].to(device)
        cur_frame_ids = t_ids.repeat_interleave(H * W)
        cur_rotary = self.get_rotary_pos_embed(cur_frame_ids, H, W)
        cur_src_val = SOURCE_ID_EXTRA_REF_IMAGE if self_attn_input_mode == SELF_ATTN_MODE_REF_IMAGE_CACHE else SOURCE_ID_TARGET
        cur_src_id = torch.full((cur_seq_len,), cur_src_val, device=device, dtype=torch.float32)

        latent_segs = [hidden_tokens]
        rotary_segs = [cur_rotary]
        src_segs = [cur_src_id]

        if ref_video_latent is not None:
            ref_tokens = self.img_in(ref_video_latent).flatten(2).transpose(1, 2)
            latent_segs.append(ref_tokens)
            rotary_segs.append(self.get_rotary_pos_embed(cur_frame_ids, H, W))
            src_segs.append(torch.full((ref_tokens.shape[1],), SOURCE_ID_EDIT_CONDITION, device=device, dtype=torch.float32))

        img = torch.cat(latent_segs, dim=1)
        vis_src_id = torch.cat(src_segs, dim=0).unsqueeze(0)
        cos_3d = torch.cat([r[0] for r in rotary_segs], dim=0).unsqueeze(0)
        sin_3d = torch.cat([r[1] for r in rotary_segs], dim=0).unsqueeze(0)
        head_dim = self.hidden_size // self.heads_num
        cos_role, sin_role = self.generate_source_id_rope(vis_src_id, head_dim, device, cos_3d.dtype)
        vis_freqs_cis = (cos_3d * cos_role - sin_3d * sin_role, sin_3d * cos_role + cos_3d * sin_role)

        vec, txt = self.condition_embedder(timestep, encoder_hidden_states)
        vec = vec.unflatten(-1, (NUM_MODULATION_CHUNKS, -1))

        cached_freqs_cis = None
        if kv_cache_pre_rope and cached_temporal_ids is not None:
            ct = cached_temporal_ids[0].to(device)
            c_frame_ids = ct.repeat_interleave(H * W)
            cc, cs = self.get_rotary_pos_embed(c_frame_ids, H, W)
            cached_freqs_cis = (cc.unsqueeze(0), cs.unsqueeze(0))

        do_read = kv_cache_mode in ("reuse", "reuse_store") and bool(kv_cache_selected_chunk_ids)
        do_write = kv_cache_mode in ("store", "reuse_store") and kv_cache_chunk_id is not None

        for layer_idx, block in enumerate(self.double_blocks):
            ck = cv = None
            if do_read:
                ks, vs = [], []
                offset = 0
                for cid in kv_cache_selected_chunk_ids:
                    entry = self.kv_cache.get(cid, {}).get(layer_idx)
                    if entry is None:
                        continue
                    ek: torch.Tensor = entry["key"]
                    ev: torch.Tensor = entry["value"]
                    if entry["pre_rope"] and cached_freqs_cis is not None:
                        seg_len = ek.shape[1]
                        c_seg = cached_freqs_cis[0][:, offset: offset + seg_len, :]
                        s_seg = cached_freqs_cis[1][:, offset: offset + seg_len, :]
                        ek = apply_rotary_emb(ek, (c_seg, s_seg))
                        offset += seg_len
                    ks.append(ek)
                    vs.append(ev)
                if ks:
                    ck = torch.cat(ks, dim=1)
                    cv = torch.cat(vs, dim=1)

            img, txt, k_save, v_save = block(
                img, txt, vec, vis_freqs_cis,
                cached_k=ck, cached_v=cv,
                skip_text_stream=skip_text_stream,
                kv_cache_pre_rope=kv_cache_pre_rope,
            )
            if do_write:
                self.kv_cache.setdefault(kv_cache_chunk_id, {})[layer_idx] = {
                    "key": k_save.detach().clone(),
                    "value": v_save.detach().clone(),
                    "pre_rope": bool(kv_cache_pre_rope),
                }

        img = self.proj_out(self.norm_out(img.float()).to(img.dtype))
        img = img[:, :cur_seq_len]
        # patch_size = (1, 1, 1) -> [B, T*H*W, C] -> [B, C, T, H, W]
        return img.reshape(B, T, H, W, self.out_channels).permute(0, 4, 1, 2, 3).contiguous()
