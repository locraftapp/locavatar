"""Pure-MLX T5Gemma 9B Q4 text encoder for Vidu-S3 Avatar Mini."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ..common.safetensors_io import CheckpointStore


class T5GemmaEncoderMLX:
    """Loads `t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64` and runs in pure MLX."""

    def __init__(self, model_dir: str | Path) -> None:
        self.root = Path(model_dir)
        raw_cfg = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.cfg = raw_cfg["encoder"] if "encoder" in raw_cfg else raw_cfg
        self.hidden_size = int(self.cfg["hidden_size"])
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.head_dim = int(self.cfg["head_dim"])
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg["rope_theta"])
        self.query_scale = float(self.cfg["query_pre_attn_scalar"]) ** -0.5
        self.sliding_window = int(self.cfg.get("sliding_window", 4096))

        # Load tokenizer via fast `tokenizers` library (no PyTorch needed)
        from tokenizers import Tokenizer

        tok_path = self.root / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing T5Gemma tokenizer.json in {self.root}")
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        # Check quantization parameters from manifest/config if present
        self.bits = 4
        self.group_size = 64
        manifest = self.root / "export_manifest.json"
        if manifest.is_file():
            q = json.loads(manifest.read_text(encoding="utf-8")).get("quantization", {})
            self.bits = int(q.get("bits", 4))
            self.group_size = int(q.get("group_size", 64))

        self._store = CheckpointStore(self.root)
        self.prefix = "model.encoder."
        if (self.prefix + "norm.weight") not in self._store:
            self.prefix = ""

    def close(self) -> None:
        if getattr(self, "_store", None) is not None:
            self._store.close()
            self._store = None

    def tokenize(self, prompt: str, max_length: int = 4096) -> list[int]:
        enc = self.tokenizer.encode(prompt, add_special_tokens=True)
        ids = enc.ids
        # Match HuggingFace Gemma/T5Gemma tokenizer behavior (BOS=2, no trailing EOS unless configured)
        if len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def encode(self, prompt: str, max_length: int = 4096) -> mx.array:
        """Return BF16 hidden states `[1, L, 3584]`."""
        ids = self.tokenize(prompt, max_length=max_length)
        seq_len = len(ids)
        dtype = mx.bfloat16
        store = self._store
        assert store is not None
        p = self.prefix

        def _norm(x: mx.array, name: str) -> mx.array:
            w = 1.0 + store.get_mlx(p + name + ".weight", dtype=mx.float32)
            return mx.fast.rms_norm(x.astype(mx.float32), w, self.rms_eps).astype(dtype)

        def _linear(x: mx.array, name: str) -> mx.array:
            k = p + name
            if (k + ".scales") in store:
                return mx.quantized_matmul(
                    x,
                    store.get_mlx(k + ".weight"),
                    store.get_mlx(k + ".scales"),
                    store.get_mlx(k + ".biases"),
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                )
            w = store.get_mlx(k + ".weight", dtype=dtype)
            return x @ w.T

        emb_key = p + "embed_tokens"
        if (emb_key + ".scales") in store:
            w_rows = store.get_rows_mlx(emb_key + ".weight", ids)
            s_rows = store.get_rows_mlx(emb_key + ".scales", ids)
            b_rows = store.get_rows_mlx(emb_key + ".biases", ids)
            hidden = mx.dequantize(w_rows, s_rows, b_rows, group_size=self.group_size, bits=self.bits)
        else:
            hidden = store.get_rows_mlx(emb_key + ".weight", ids, dtype=dtype)
        hidden = (hidden.astype(dtype) * mx.array(self.hidden_size ** 0.5, dtype=dtype))[None]

        # Build sliding-window mask if sequence exceeds sliding_window
        mask = None
        if seq_len > self.sliding_window:
            idx = mx.arange(seq_len)
            dist = mx.abs(idx[:, None] - idx[None, :])
            mask = mx.where(dist <= self.sliding_window, mx.array(0.0, dtype=dtype), mx.array(-1e9, dtype=dtype))

        for layer_idx in range(self.num_layers):
            layer = f"layers.{layer_idx}."
            h_norm = _norm(hidden, layer + "pre_self_attn_layernorm")
            q = _linear(h_norm, layer + "self_attn.q_proj").reshape(1, seq_len, -1, self.head_dim).transpose(0, 2, 1, 3)
            k = _linear(h_norm, layer + "self_attn.k_proj").reshape(1, seq_len, -1, self.head_dim).transpose(0, 2, 1, 3)
            v = _linear(h_norm, layer + "self_attn.v_proj").reshape(1, seq_len, -1, self.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
            # Layer-wise alternating sliding/full attention when needed
            layer_mask = mask if (mask is not None and (layer_idx % 2 == 0)) else None
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.query_scale, mask=layer_mask)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, -1)
            attn = _linear(attn, layer + "self_attn.o_proj")
            hidden = hidden + _norm(attn, layer + "post_self_attn_layernorm")

            h_ff = _norm(hidden, layer + "pre_feedforward_layernorm")
            gate = nn.gelu_approx(_linear(h_ff, layer + "mlp.gate_proj"))
            up = _linear(h_ff, layer + "mlp.up_proj")
            ff = _linear(gate * up, layer + "mlp.down_proj")
            hidden = hidden + _norm(ff, layer + "post_feedforward_layernorm")
            mx.eval(hidden)

        hidden = _norm(hidden, "norm")
        mx.eval(hidden)
        return hidden
