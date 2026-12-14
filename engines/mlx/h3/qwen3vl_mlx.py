"""Pure-MLX Qwen3-VL-32B MLX INT4 vision + 50-layer text encoder for H3 / SenseNova-Realita.

Directly reads `locraft-app`'s aligned `qwen3vl_32b_minimax_h3_mlx_int4.safetensors`
(16.47 GB, 50 layers, MLX affine INT4 g64 + full 27-layer vision tower + 3 DeepStack
mergers + embedded tokenizer JSON) via `AlignedSafetensorsFile`. Streams language layers
from mmap one-by-one so peak GPU memory stays under ~2 GiB!
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import AlignedSafetensorsFile


@dataclass
class VisionResultMLX:
    embeddings: mx.array         # [N_vis, 5120] fp32
    deepstack: list[mx.array]    # 3 x [N_vis, 5120] fp32 (for layers 0, 1, 2)
    grid_h: int
    grid_w: int


@dataclass
class VisualSpanMLX:
    start: int
    embeddings: mx.array
    deepstack: list[mx.array]


class Qwen3VLEncoderMLX:
    """Pure-MLX Qwen3-VL-32B (Vision + 50-layer Text + DeepStack) encoder."""

    def __init__(self, weights_path: str | Path, tokenizer_path: str | Path | None = None) -> None:
        self.path = Path(weights_path)
        self._sf = AlignedSafetensorsFile(self.path)
        meta = self._sf.metadata
        cfg_raw = json.loads(meta.get("locraft_text_encoder", "{}"))
        tc = cfg_raw.get("text_config", {})
        qc = cfg_raw.get("quantization", {})
        self.num_layers = int(tc.get("num_hidden_layers", 50))
        self.hidden_size = int(tc.get("hidden_size", 5120))
        self.num_heads = int(tc.get("num_attention_heads", 64))
        self.num_kv_heads = int(tc.get("num_key_value_heads", 8))
        self.head_dim = int(tc.get("head_dim", 128))
        self.rope_theta = float(tc.get("rope_theta", 5000000.0))
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-6))
        self.bits = int(qc.get("bits", 4))
        self.group_size = int(qc.get("group_size", 64))

        # Load tokenizer from embedded metadata or external tokenizer.json
        from tokenizers import Tokenizer

        if tokenizer_path is not None and Path(tokenizer_path).is_file():
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        elif "tokenizer" in meta:
            self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        else:
            raise FileNotFoundError("Qwen3-VL tokenizer not found in metadata or tokenizer_path")
        # Ensure vision special tokens exist cleanly
        self.vision_start_id = self.tokenizer.token_to_id("<|vision_start|>") or 151652
        self.vision_end_id = self.tokenizer.token_to_id("<|vision_end|>") or 151653
        self.image_pad_id = self.tokenizer.token_to_id("<|image_pad|>") or 151655
        self.video_pad_id = self.tokenizer.token_to_id("<|video_pad|>") or 151656

    def close(self) -> None:
        if getattr(self, "_sf", None) is not None:
            self._sf.close()
            self._sf = None

    def _linear_bf16(self, x: mx.array, prefix: str) -> mx.array:
        sf = self._sf
        assert sf is not None
        if f"{prefix}.scales" in sf:
            w = sf.get_mlx(f"{prefix}.weight")
            s = sf.get_mlx(f"{prefix}.scales")
            b = sf.get_mlx(f"{prefix}.biases")
            y = mx.quantized_matmul(x.astype(s.dtype), w, s, b, transpose=True, group_size=self.group_size, bits=self.bits)
            if f"{prefix}.bias" in sf:
                y = y + sf.get_mlx(f"{prefix}.bias", dtype=y.dtype)
            return y.astype(x.dtype)
        w = sf.get_mlx(f"{prefix}.weight", dtype=x.dtype)
        if w.ndim > 2:
            w = w.reshape(w.shape[0], -1)
        y = x @ w.T
        if f"{prefix}.bias" in sf:
            y = y + sf.get_mlx(f"{prefix}.bias", dtype=x.dtype)
        return y

    def _layer_norm(self, x: mx.array, prefix: str, eps: float = 1e-6) -> mx.array:
        sf = self._sf
        assert sf is not None
        w = sf.get_mlx(f"{prefix}.weight", dtype=mx.float32)
        b = sf.get_mlx(f"{prefix}.bias", dtype=mx.float32)
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, eps).astype(x.dtype)

    def _rms_norm(self, x: mx.array, prefix: str) -> mx.array:
        sf = self._sf
        assert sf is not None
        w = sf.get_mlx(f"{prefix}.weight", dtype=mx.float32)
        return mx.fast.rms_norm(x.astype(mx.float32), w, self.rms_eps).astype(x.dtype)

    def _merge_vision(self, x: mx.array, prefix: str, deepstack: bool) -> mx.array:
        if deepstack:
            merged = self._layer_norm(x.reshape(x.shape[0] // 4, 4608), f"{prefix}.norm")
        else:
            merged = self._layer_norm(x, f"{prefix}.norm").reshape(x.shape[0] // 4, 4608)
        h = nn.gelu(self._linear_bf16(merged, f"{prefix}.linear_fc1"))
        return self._linear_bf16(h, f"{prefix}.linear_fc2").astype(mx.float32)

    def encode_vision(self, rgb_unit: np.ndarray) -> VisionResultMLX:
        """Encode `[H, W, 3]` (or `[2, H, W, 3]`) float32 in `[0, 1]`, H/W divisible by 32."""
        sf = self._sf
        assert sf is not None
        pair = (rgb_unit.ndim == 4)
        if pair:
            assert rgb_unit.shape[0] == 2
            h, w = rgb_unit.shape[1], rgb_unit.shape[2]
            src = rgb_unit
        else:
            h, w = rgb_unit.shape[0], rgb_unit.shape[1]
            src = np.stack([rgb_unit, rgb_unit], axis=0)  # [2, H, W, 3]
        assert h % 32 == 0 and w % 32 == 0
        gh, gw = h // 16, w // 16
        n = gh * gw

        # Build patch sequence ordered by 2x2 merge blocks: (by, bx, dy, dx)
        # Each patch has shape [C=3, T=2, py=16, px=16] = 1536 in [-1, 1]
        img = (src * 2.0 - 1.0).astype(np.float32)  # [2, H, W, 3]
        img = img.transpose(3, 0, 1, 2)  # [3, 2, H, W]
        img = img.reshape(3, 2, gh // 2, 2, 16, gw // 2, 2, 16)
        # -> [gh//2, gw//2, 2(dy), 2(dx), 3, 2, 16, 16]
        patches_np = img.transpose(2, 5, 3, 6, 0, 1, 4, 7).reshape(n, 1536)

        # Build (y, x) coordinates and bilinearly interpolated 48x48 pos_embed
        by = np.arange(gh // 2)
        bx = np.arange(gw // 2)
        dy = np.arange(2)
        dx = np.arange(2)
        g_by, g_bx, g_dy, g_dx = np.meshgrid(by, bx, dy, dx, indexing="ij")
        ys = (g_by * 2 + g_dy).reshape(n).astype(np.float32)
        xs = (g_bx * 2 + g_dx).reshape(n).astype(np.float32)
        pos_np = np.stack([ys, xs], axis=-1)  # [N, 2]

        pe_table = np.asarray(sf.get_mlx("visual.pos_embed.weight", dtype=mx.float32))  # [2304, 1152]
        fy = ys * 47.0 / max(gh - 1, 1)
        fx = xs * 47.0 / max(gw - 1, 1)
        y0 = np.floor(fy).astype(np.int32)
        x0 = np.floor(fx).astype(np.int32)
        y1 = np.minimum(y0 + 1, 47)
        x1 = np.minimum(x0 + 1, 47)
        ay = (fy - y0)[:, None]
        ax = (fx - x0)[:, None]
        pe = (
            (1.0 - ay) * (1.0 - ax) * pe_table[y0 * 48 + x0]
            + (1.0 - ay) * ax * pe_table[y0 * 48 + x1]
            + ay * (1.0 - ax) * pe_table[y1 * 48 + x0]
            + ay * ax * pe_table[y1 * 48 + x1]
        ).astype(np.float32)

        # Precompute 2D vision RoPE cos/sin [N, 36]
        inv_f = (10000.0 ** (-np.arange(18, dtype=np.float32) / 18.0))  # [18]
        ang_y = pos_np[:, 0:1] * inv_f[None, :]
        ang_x = pos_np[:, 1:2] * inv_f[None, :]
        ang = np.concatenate([ang_y, ang_x], axis=-1)  # [N, 36]
        cos_v = mx.array(np.cos(ang), dtype=mx.float32)[None, None, :, :]  # [1, 1, N, 36]
        sin_v = mx.array(np.sin(ang), dtype=mx.float32)[None, None, :, :]

        hidden = self._linear_bf16(mx.array(patches_np, dtype=mx.bfloat16), "visual.patch_embed.proj") + mx.array(pe, dtype=mx.bfloat16)
        mx.eval(hidden)

        deepstack: list[mx.array] = []
        scale = 72.0 ** -0.5
        for i in range(27):
            p = f"visual.blocks.{i}"
            h1 = self._layer_norm(hidden, f"{p}.norm1")
            qkv = self._linear_bf16(h1, f"{p}.attn.qkv")  # [N, 3456] = [Q:1152 | K:1152 | V:1152]
            q = qkv[:, :1152].reshape(1, n, 16, 72).transpose(0, 2, 1, 3).astype(mx.float32)
            k = qkv[:, 1152:2304].reshape(1, n, 16, 72).transpose(0, 2, 1, 3).astype(mx.float32)
            v = qkv[:, 2304:].reshape(1, n, 16, 72).transpose(0, 2, 1, 3)

            # Rotate-half on [1, 16, N, 72]
            q_rot = mx.concatenate([q[..., :36] * cos_v - q[..., 36:] * sin_v, q[..., 36:] * cos_v + q[..., :36] * sin_v], axis=-1).astype(mx.bfloat16)
            k_rot = mx.concatenate([k[..., :36] * cos_v - k[..., 36:] * sin_v, k[..., 36:] * cos_v + k[..., :36] * sin_v], axis=-1).astype(mx.bfloat16)
            attn = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v, scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(n, 1152)
            hidden = hidden + self._linear_bf16(attn, f"{p}.attn.proj")

            h2 = self._layer_norm(hidden, f"{p}.norm2")
            ff = nn.gelu_approx(self._linear_bf16(h2, f"{p}.mlp.linear_fc1"))
            hidden = hidden + self._linear_bf16(ff, f"{p}.mlp.linear_fc2")
            if i in (8, 16, 24):
                ds = self._merge_vision(hidden, f"visual.deepstack_merger_list.{len(deepstack)}", deepstack=True)
                mx.eval(ds)
                deepstack.append(ds)
            mx.eval(hidden)

        emb = self._merge_vision(hidden, "visual.merger", deepstack=False)
        mx.eval(emb)
        return VisionResultMLX(embeddings=emb, deepstack=deepstack, grid_h=gh, grid_w=gw)

    def encode_text(
        self,
        token_ids: list[int],
        visual_spans: list[VisualSpanMLX] | None = None,
        positions_3d: np.ndarray | None = None,
    ) -> mx.array:
        """Run 50-layer Qwen3-VL language stack -> float32 `[N, 5120]`."""
        sf = self._sf
        assert sf is not None
        n = len(token_ids)
        hidden = sf.get_rows_mlx("model.embed_tokens.weight", token_ids, dtype=mx.bfloat16)

        if visual_spans:
            parts = []
            cursor = 0
            for sp in sorted(visual_spans, key=lambda s: s.start):
                if sp.start > cursor:
                    parts.append(hidden[cursor : sp.start])
                parts.append(sp.embeddings.astype(mx.bfloat16))
                cursor = sp.start + sp.embeddings.shape[0]
            if cursor < n:
                parts.append(hidden[cursor:])
            hidden = mx.concatenate(parts, axis=0)
        mx.eval(hidden)

        # Precompute interleaved 3D MRoPE cos/sin [1, 1, N, 64] matching prepare_qwen kernel:
        # axis = 1 if (freq%3==1 and freq<60) else (2 if freq%3==2 and freq<60 else 0)
        freqs = np.arange(64, dtype=np.int32)
        axes = np.where((freqs % 3 == 1) & (freqs < 60), 1, np.where((freqs % 3 == 2) & (freqs < 60), 2, 0))
        inv_f = (self.rope_theta ** (-freqs.astype(np.float32) / 64.0))  # [64]
        if positions_3d is None:
            pos = np.arange(n, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
        else:
            pos = np.asarray(positions_3d, dtype=np.float32)
        pos_per_freq = pos[:, axes]  # [N, 64]
        angles = pos_per_freq * inv_f[None, :]
        cos_q = mx.array(np.cos(angles), dtype=mx.float32)[None, None, :, :]
        sin_q = mx.array(np.sin(angles), dtype=mx.float32)[None, None, :, :]

        scale = self.head_dim ** -0.5
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            h_norm = self._rms_norm(hidden, f"{p}.input_layernorm")
            q = self._linear_bf16(h_norm, f"{p}.self_attn.q_proj").reshape(1, n, self.num_heads, self.head_dim)
            k = self._linear_bf16(h_norm, f"{p}.self_attn.k_proj").reshape(1, n, self.num_kv_heads, self.head_dim)
            v = self._linear_bf16(h_norm, f"{p}.self_attn.v_proj").reshape(1, n, self.num_kv_heads, self.head_dim)

            q = self._rms_norm(q, f"{p}.self_attn.q_norm").transpose(0, 2, 1, 3).astype(mx.float32)
            k = self._rms_norm(k, f"{p}.self_attn.k_norm").transpose(0, 2, 1, 3).astype(mx.float32)
            v = v.transpose(0, 2, 1, 3)

            q_rot = mx.concatenate([q[..., :64] * cos_q - q[..., 64:] * sin_q, q[..., 64:] * cos_q + q[..., :64] * sin_q], axis=-1).astype(mx.bfloat16)
            k_rot = mx.concatenate([k[..., :64] * cos_q - k[..., 64:] * sin_q, k[..., 64:] * cos_q + k[..., :64] * sin_q], axis=-1).astype(mx.bfloat16)

            attn = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v, scale=scale, mask="causal")
            attn = attn.transpose(0, 2, 1, 3).reshape(n, self.num_heads * self.head_dim)
            hidden = hidden + self._linear_bf16(attn, f"{p}.self_attn.o_proj")

            h_ff = self._rms_norm(hidden, f"{p}.post_attention_layernorm")
            gate = nn.silu(self._linear_bf16(h_ff, f"{p}.mlp.gate_proj").astype(mx.float32)).astype(mx.bfloat16)
            up = self._linear_bf16(h_ff, f"{p}.mlp.up_proj")
            hidden = hidden + self._linear_bf16(gate * up, f"{p}.mlp.down_proj")

            # DeepStack injection at layers 0, 1, 2
            if visual_spans and i < 3:
                parts = []
                cursor = 0
                for sp in sorted(visual_spans, key=lambda s: s.start):
                    if i < len(sp.deepstack):
                        if sp.start > cursor:
                            parts.append(hidden[cursor : sp.start])
                        span_len = sp.deepstack[i].shape[0]
                        parts.append(hidden[sp.start : sp.start + span_len] + sp.deepstack[i].astype(mx.bfloat16))
                        cursor = sp.start + span_len
                if cursor < n:
                    parts.append(hidden[cursor:])
                if parts:
                    hidden = mx.concatenate(parts, axis=0)

            mx.eval(hidden)
            if (i + 1) % 10 == 0:
                mx.clear_cache()

        out = hidden.astype(mx.float32)
        mx.eval(out)
        return out

    def build_ref_prompt_inputs(
        self,
        prompt_text: str,
        ref_image_unit: np.ndarray,
        *,
        has_ref_audio: bool = False,
    ) -> tuple[list[int], list[int], list[VisualSpanMLX], np.ndarray]:
        """Prepare Qwen3-VL tokens, text_tags, vision spans, and 3D MRoPE positions for `<Picture 1>`."""
        vis = self.encode_vision(ref_image_unit)
        rows = (vis.grid_h // 2) * (vis.grid_w // 2)

        ids: list[int] = []
        tags: list[int] = []

        def add_text(s: str) -> None:
            t_ids = self.tokenizer.encode(s, add_special_tokens=False).ids
            ids.extend(t_ids)
            tags.extend([1] * len(t_ids))

        add_text("<Picture 1>: ")
        ids.append(self.vision_start_id)
        tags.append(0)
        vis_start = len(ids)
        ids.extend([self.image_pad_id] * rows)
        tags.extend([0] * rows)
        ids.append(self.vision_end_id)
        tags.append(0)
        if has_ref_audio:
            add_text("<Audio 1>: ")
        add_text(prompt_text.strip())

        # Compute 3D MRoPE positions matching h3_references.py
        mh, mw = vis.grid_h // 2, vis.grid_w // 2
        positions: list[list[float]] = []
        cursor = 0
        i = 0
        while i < len(ids):
            if i == vis_start:
                for j in range(rows):
                    positions.append([float(cursor), float(cursor + j // mw), float(cursor + j % mw)])
                cursor += max(mh, mw)
                i += rows
            else:
                positions.append([float(cursor), float(cursor), float(cursor)])
                cursor += 1
                i += 1

        span = VisualSpanMLX(start=vis_start, embeddings=vis.embeddings, deepstack=vis.deepstack)
        return ids, tags, [span], np.asarray(positions, dtype=np.float32)
