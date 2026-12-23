"""Pure-MLX DAC Audio VAE encoder and Wav2Vec2-base-960h speech encoder for Vidu-S3."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import CheckpointStore


def _resolve_weight_norm_conv1d(store: CheckpointStore, prefix: str, dim: int = 0) -> tuple[mx.array, mx.array | None]:
    """Reconstruct weight_norm conv1d `[O, I, K]` -> MLX `[O, K, I]`."""
    if f"{prefix}.weight_g" in store:
        wg = store.get_mlx(f"{prefix}.weight_g", dtype=mx.float32)
        wv = store.get_mlx(f"{prefix}.weight_v", dtype=mx.float32)
    elif f"{prefix}.parametrizations.weight.original0" in store:
        wg = store.get_mlx(f"{prefix}.parametrizations.weight.original0", dtype=mx.float32)
        wv = store.get_mlx(f"{prefix}.parametrizations.weight.original1", dtype=mx.float32)
    else:
        w = store.get_mlx(f"{prefix}.weight", dtype=mx.float32)
        b = store.get_mlx(f"{prefix}.bias", dtype=mx.float32) if f"{prefix}.bias" in store else None
        return mx.transpose(w, (0, 2, 1)), b

    axes = tuple(i for i in range(wv.ndim) if i != dim)
    norm = mx.sqrt(mx.sum(wv * wv, axis=axes, keepdims=True) + 1e-12)
    w = wg * (wv / norm)
    b = store.get_mlx(f"{prefix}.bias", dtype=mx.float32) if f"{prefix}.bias" in store else None
    return mx.transpose(w, (0, 2, 1)), b


def _conv1d_nlc(
    x: mx.array,
    w_oki: mx.array,
    b: mx.array | None,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> mx.array:
    y = mx.conv1d(x, w_oki, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return y if b is None else y + b


def _snake1d_nlc(x: mx.array, alpha_c: mx.array) -> mx.array:
    # alpha_c has shape [1, 1, C]
    s = mx.sin(alpha_c * x)
    return x + (s * s) / (alpha_c + 1e-9)


class DacAudioEncoderMLX:
    """Pure-MLX 48 kHz DAC Audio VAE encoder (`[1, 2, L] -> [1, 64, L/960]`)."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if p.is_file():
            cfg_path = p.parent / "config.json"
            weights_path = p
        else:
            cfg_path = p / "config.json"
            weights_path = p / "model.safetensors"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.sample_rate = int(cfg.get("sample_rate", 48000))
        self.downsampling_ratio = int(cfg.get("downsampling_ratio", 960))
        self.io_channels = int(cfg.get("io_channels", 2))
        self.latent_dim = int(cfg.get("latent_dim", 64))
        self.norm_latents = bool(cfg.get("norm_latents", True))
        self.strides = list(cfg["encoder"]["strides"])
        if self.norm_latents:
            self.latents_mean = mx.array(cfg["latents_mean"], dtype=mx.float32).reshape(1, 1, -1)
            self.latents_std = mx.sqrt(mx.array(cfg["latents_var"], dtype=mx.float32)).reshape(1, 1, -1)
        else:
            self.latents_mean = None
            self.latents_std = None

        self.weights: dict[str, tuple[mx.array, mx.array | None] | mx.array] = {}
        with CheckpointStore(weights_path) as store:
            self.w_in = _resolve_weight_norm_conv1d(store, "encoder.encoder.block.0")
            self.stages = []
            for idx, stride in enumerate(self.strides):
                base = f"encoder.encoder.block.{idx + 1}.block"
                res_units = []
                for ru_idx, dil in enumerate((1, 3, 9)):
                    rb = f"{base}.{ru_idx}.block"
                    a0 = store.get_mlx(f"{rb}.0.alpha", dtype=mx.float32).reshape(1, 1, -1)
                    c1 = _resolve_weight_norm_conv1d(store, f"{rb}.1")
                    a2 = store.get_mlx(f"{rb}.2.alpha", dtype=mx.float32).reshape(1, 1, -1)
                    c3 = _resolve_weight_norm_conv1d(store, f"{rb}.3")
                    res_units.append((dil, a0, c1, a2, c3))
                a_down = store.get_mlx(f"{base}.3.alpha", dtype=mx.float32).reshape(1, 1, -1)
                c_down = _resolve_weight_norm_conv1d(store, f"{base}.4")
                self.stages.append((stride, res_units, a_down, c_down))
            final_idx = len(self.strides) + 1
            self.a_final = store.get_mlx(f"encoder.encoder.block.{final_idx}.alpha", dtype=mx.float32).reshape(1, 1, -1)
            self.c_final = _resolve_weight_norm_conv1d(store, f"encoder.encoder.block.{final_idx + 1}")
            self.c_proj = _resolve_weight_norm_conv1d(store, "encoder.proj_out")

    def encode(self, audio_bcl: np.ndarray | mx.array) -> mx.array:
        """Encode `[1, 2, L]` float32 waveform -> `[1, 64, L // 960]` float32 latents."""
        x = mx.array(audio_bcl, dtype=mx.float32) if not isinstance(audio_bcl, mx.array) else audio_bcl.astype(mx.float32)
        if x.ndim == 2:
            x = x[None]
        # [B, C, L] -> [B, L, C]
        h = mx.transpose(x, (0, 2, 1))
        h = _conv1d_nlc(h, self.w_in[0], self.w_in[1], stride=1, padding=3)
        for stride, res_units, a_down, c_down in self.stages:
            for dil, a0, c1, a2, c3 in res_units:
                pad = ((7 - 1) * dil) // 2
                y = _snake1d_nlc(h, a0)
                y = _conv1d_nlc(y, c1[0], c1[1], stride=1, padding=pad, dilation=dil)
                y = _snake1d_nlc(y, a2)
                y = _conv1d_nlc(y, c3[0], c3[1], stride=1, padding=0)
                trim = (h.shape[1] - y.shape[1]) // 2
                if trim > 0:
                    h = h[:, trim:-trim, :]
                h = h + y
            h = _snake1d_nlc(h, a_down)
            h = _conv1d_nlc(h, c_down[0], c_down[1], stride=stride, padding=math.ceil(stride / 2))
        h = _snake1d_nlc(h, self.a_final)
        h = _conv1d_nlc(h, self.c_final[0], self.c_final[1], stride=1, padding=1)
        h = _conv1d_nlc(h, self.c_proj[0], self.c_proj[1], stride=1, padding=0)
        # First 64 channels = mean
        lat = h[:, :, : self.latent_dim]
        if self.norm_latents and self.latents_mean is not None and self.latents_std is not None:
            lat = (lat - self.latents_mean) / self.latents_std
        # [B, T, 64] -> [B, 64, T]
        out = mx.transpose(lat, (0, 2, 1))
        mx.eval(out)
        return out


def sinc_resample_np(waveform: np.ndarray, orig_freq: int, new_freq: int, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> np.ndarray:
    """Windowed-sinc resampler matching `engine/wav2vec/encoder.py` exactly in pure MLX/NumPy."""
    if orig_freq == new_freq:
        return waveform.astype(np.float32)
    g = math.gcd(orig_freq, new_freq)
    orig_f = orig_freq // g
    new_f = new_freq // g
    in_shape = waveform.shape
    length = in_shape[-1]
    work = mx.array(waveform.reshape(-1, length, 1), dtype=mx.float32)

    base_freq = min(orig_f, new_f) * rolloff
    width = math.ceil(lowpass_filter_width * orig_f / base_freq)
    idx = np.arange(-width, width + orig_f, dtype=np.float32)
    t = np.arange(0, -new_f, -1, dtype=np.float32)[:, None] / new_f + idx[None, :] / orig_f
    t = np.clip(t * base_freq, -lowpass_filter_width, lowpass_filter_width)
    window = np.cos(t * math.pi / lowpass_filter_width / 2.0) ** 2
    t_pi = t * math.pi
    sinc = np.where(t_pi == 0.0, 1.0, np.sin(t_pi) / np.where(t_pi == 0.0, 1.0, t_pi))
    kernels = (sinc * window * (base_freq / orig_f)).astype(np.float32)  # [new_f, K]
    k_mlx = mx.array(kernels)[:, :, None]  # [O=new_f, K, I=1]

    work = mx.pad(work, [(0, 0), (width, width + orig_f), (0, 0)])
    resampled = mx.conv1d(work, k_mlx, stride=orig_f)  # [N, L_out, new_f]
    resampled = resampled.reshape(work.shape[0], -1)
    target_len = int(math.ceil(new_f * length / orig_f))
    resampled = resampled[:, :target_len]
    mx.eval(resampled)
    return np.asarray(resampled, dtype=np.float32).reshape(*in_shape[:-1], target_len)


def _feature_output_len(num_samples: int, conv_kernel: list[int], conv_stride: list[int]) -> int:
    length = num_samples
    for k, s in zip(conv_kernel, conv_stride):
        length = (length - k) // s + 1
    return max(length, 0)


class Wav2Vec2EncoderMLX:
    """Pure-MLX Wav2Vec2-base-960h encoder (`[1, 2, L]@48kHz -> [1, T_50Hz, 768]`)."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        self.conv_kernel = list(cfg["conv_kernel"])
        self.conv_stride = list(cfg["conv_stride"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.hidden_size = int(cfg["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads
        self.ln_eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.pos_groups = int(cfg.get("num_conv_pos_embedding_groups", 16))
        self.pos_kernel = int(cfg.get("num_conv_pos_embeddings", 128))
        self.do_stable_ln = bool(cfg.get("do_stable_layer_norm", False))

        weights_path = p / "model.safetensors"
        if not weights_path.is_file():
            st = sorted(p.glob("*.safetensors"))
            weights_path = st[0]

        with CheckpointStore(weights_path) as store:
            # 7 feature extractor conv layers (layer 0 has GroupNorm num_groups=512 = InstanceNorm)
            self.feat_convs = []
            for i in range(len(self.conv_kernel)):
                w = mx.transpose(store.get_mlx(f"wav2vec2.feature_extractor.conv_layers.{i}.conv.weight", dtype=mx.float32), (0, 2, 1))
                b = None
                if f"wav2vec2.feature_extractor.conv_layers.{i}.conv.bias" in store:
                    b = store.get_mlx(f"wav2vec2.feature_extractor.conv_layers.{i}.conv.bias", dtype=mx.float32)
                gn = None
                if f"wav2vec2.feature_extractor.conv_layers.{i}.layer_norm.weight" in store:
                    gn = (
                        store.get_mlx(f"wav2vec2.feature_extractor.conv_layers.{i}.layer_norm.weight", dtype=mx.float32),
                        store.get_mlx(f"wav2vec2.feature_extractor.conv_layers.{i}.layer_norm.bias", dtype=mx.float32),
                    )
                self.feat_convs.append((w, b, gn, self.conv_stride[i]))

            self.fp_ln_w = store.get_mlx("wav2vec2.feature_projection.layer_norm.weight", dtype=mx.float32)
            self.fp_ln_b = store.get_mlx("wav2vec2.feature_projection.layer_norm.bias", dtype=mx.float32)
            self.fp_w = store.get_mlx("wav2vec2.feature_projection.projection.weight", dtype=mx.float32)
            self.fp_b = store.get_mlx("wav2vec2.feature_projection.projection.bias", dtype=mx.float32)

            # Positional conv embedding: weight_norm along dim=2 (kernel axis!)
            self.pos_w, self.pos_b = _resolve_weight_norm_conv1d(store, "wav2vec2.encoder.pos_conv_embed.conv", dim=2)
            self.enc_ln_w = store.get_mlx("wav2vec2.encoder.layer_norm.weight", dtype=mx.float32)
            self.enc_ln_b = store.get_mlx("wav2vec2.encoder.layer_norm.bias", dtype=mx.float32)

            self.layers = []
            for i in range(self.num_layers):
                lp = f"wav2vec2.encoder.layers.{i}"
                self.layers.append({
                    "q_w": store.get_mlx(f"{lp}.attention.q_proj.weight", dtype=mx.float32),
                    "q_b": store.get_mlx(f"{lp}.attention.q_proj.bias", dtype=mx.float32),
                    "k_w": store.get_mlx(f"{lp}.attention.k_proj.weight", dtype=mx.float32),
                    "k_b": store.get_mlx(f"{lp}.attention.k_proj.bias", dtype=mx.float32),
                    "v_w": store.get_mlx(f"{lp}.attention.v_proj.weight", dtype=mx.float32),
                    "v_b": store.get_mlx(f"{lp}.attention.v_proj.bias", dtype=mx.float32),
                    "o_w": store.get_mlx(f"{lp}.attention.out_proj.weight", dtype=mx.float32),
                    "o_b": store.get_mlx(f"{lp}.attention.out_proj.bias", dtype=mx.float32),
                    "ln1_w": store.get_mlx(f"{lp}.layer_norm.weight", dtype=mx.float32),
                    "ln1_b": store.get_mlx(f"{lp}.layer_norm.bias", dtype=mx.float32),
                    "ff1_w": store.get_mlx(f"{lp}.feed_forward.intermediate_dense.weight", dtype=mx.float32),
                    "ff1_b": store.get_mlx(f"{lp}.feed_forward.intermediate_dense.bias", dtype=mx.float32),
                    "ff2_w": store.get_mlx(f"{lp}.feed_forward.output_dense.weight", dtype=mx.float32),
                    "ff2_b": store.get_mlx(f"{lp}.feed_forward.output_dense.bias", dtype=mx.float32),
                    "ln2_w": store.get_mlx(f"{lp}.final_layer_norm.weight", dtype=mx.float32),
                    "ln2_b": store.get_mlx(f"{lp}.final_layer_norm.bias", dtype=mx.float32),
                })

    def encode(self, waveform: np.ndarray, sample_rate: int = 48000) -> mx.array:
        """Encode `[1, C, L]` or `[C, L]` waveform -> `[1, target_len, 768]` float32."""
        w = np.asarray(waveform, dtype=np.float32)
        if w.ndim == 3:
            mono = w.mean(axis=1)
        elif w.ndim == 2:
            mono = w.mean(axis=0, keepdims=True)
        else:
            mono = w[None, :]

        target_len = max(1, int(round(mono.shape[-1] / float(sample_rate) * 50.0)))
        audio = sinc_resample_np(mono, sample_rate, 16000)

        # Pad audio so conv stack emits >= target_len frames
        cur_len = _feature_output_len(audio.shape[-1], self.conv_kernel, self.conv_stride)
        if cur_len < target_len:
            lo = audio.shape[-1]
            s0 = self.conv_stride[0]
            hi = lo + (target_len - cur_len) * s0
            while _feature_output_len(hi, self.conv_kernel, self.conv_stride) < target_len:
                hi += s0
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if _feature_output_len(mid, self.conv_kernel, self.conv_stride) >= target_len:
                    hi = mid
                else:
                    lo = mid
            audio = np.pad(audio, ((0, 0), (0, hi - audio.shape[-1])))

        # Wav2Vec2FeatureExtractor zero-mean unit-variance normalization
        mean = audio.mean(axis=-1, keepdims=True)
        var = np.var(audio, axis=-1, keepdims=True)
        audio = (audio - mean) / np.sqrt(var + 1e-7)

        h = mx.array(audio[:, :, None], dtype=mx.float32)  # [B, L, 1]
        for w_conv, b_conv, gn, stride in self.feat_convs:
            h = _conv1d_nlc(h, w_conv, b_conv, stride=stride, padding=0)
            if gn is not None:
                # GroupNorm(num_groups=C, num_channels=C) == normalize over time axis per channel!
                m = mx.mean(h, axis=1, keepdims=True)
                v = mx.var(h, axis=1, keepdims=True)
                h = (h - m) * mx.rsqrt(v + 1e-5) * gn[0][None, None, :] + gn[1][None, None, :]
            h = nn.gelu(h)

        # Feature projection
        h = mx.fast.layer_norm(h, self.fp_ln_w, self.fp_ln_b, self.ln_eps)
        h = h @ self.fp_w.T + self.fp_b

        # Positional convolutional embedding (pad = kernel // 2 = 64, drop 1 if even kernel)
        pad = self.pos_kernel // 2
        pos = _conv1d_nlc(h, self.pos_w, self.pos_b, stride=1, padding=pad, groups=self.pos_groups)
        if self.pos_kernel % 2 == 0:
            pos = pos[:, :-1, :]
        h = h + nn.gelu(pos)

        if not self.do_stable_ln:
            h = mx.fast.layer_norm(h, self.enc_ln_w, self.enc_ln_b, self.ln_eps)

        bsz, seq_len, _ = h.shape
        scale = self.head_dim ** -0.5
        for lyr in self.layers:
            residual = h
            if self.do_stable_ln:
                h = mx.fast.layer_norm(h, lyr["ln1_w"], lyr["ln1_b"], self.ln_eps)
            q = (h @ lyr["q_w"].T + lyr["q_b"]).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = (h @ lyr["k_w"].T + lyr["k_b"]).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = (h @ lyr["v_w"].T + lyr["v_b"]).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
            h = residual + (attn @ lyr["o_w"].T + lyr["o_b"])
            if not self.do_stable_ln:
                h = mx.fast.layer_norm(h, lyr["ln1_w"], lyr["ln1_b"], self.ln_eps)

            residual = h
            if self.do_stable_ln:
                h = mx.fast.layer_norm(h, lyr["ln2_w"], lyr["ln2_b"], self.ln_eps)
            ff = nn.gelu(h @ lyr["ff1_w"].T + lyr["ff1_b"]) @ lyr["ff2_w"].T + lyr["ff2_b"]
            h = residual + ff
            if not self.do_stable_ln:
                h = mx.fast.layer_norm(h, lyr["ln2_w"], lyr["ln2_b"], self.ln_eps)

        if self.do_stable_ln:
            h = mx.fast.layer_norm(h, self.enc_ln_w, self.enc_ln_b, self.ln_eps)

        out = h[:, :target_len, :]
        mx.eval(out)
        return out


def build_avatar_audio_features(
    audio_stereo_48k: np.ndarray,
    duration: float,
    dac: DacAudioEncoderMLX,
    wav2vec: Wav2Vec2EncoderMLX,
) -> tuple[mx.array, mx.array]:
    """Build `(audio_ref [1, 64, 8+50*dur], speech_cond [1, 768, 8+50*dur])` in pure MLX."""
    if abs(duration * 2.0 - round(duration * 2.0)) > 1e-6:
        raise ValueError("Avatar duration must be a multiple of 0.5 s")
    sr = 48000
    chunk_samples = 24000
    chunk_tokens = 25
    stride = 960

    arr = np.asarray(audio_stereo_48k, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2, :]
    target = max(1, int(round(duration * sr)))
    target = -(-target // chunk_samples) * chunk_samples
    body = np.clip(arr[..., :target], -1.0, 1.0)
    if body.shape[-1] < target:
        body = np.pad(body, ((0, 0), (0, 0), (0, target - body.shape[-1])))

    head = np.zeros((1, 2, 8000), dtype=np.float32)
    head_lat = dac.encode(head)

    total_body_tokens = body.shape[-1] // stride
    boundaries = list(range(0, total_body_tokens + 1, chunk_tokens))
    pieces = [head_lat]
    overlap = 5
    for start, stop in zip(boundaries, boundaries[1:]):
        left = max(0, (start - overlap) * stride)
        right = min(body.shape[-1], (stop + overlap) * stride)
        lat = dac.encode(body[..., left:right])
        drop = start - left // stride
        pieces.append(lat[:, :, drop : drop + (stop - start)])
    audio_ref = mx.concatenate(pieces, axis=2)

    full_wav = np.concatenate([head, body], axis=-1)
    speech = mx.transpose(wav2vec.encode(full_wav, sample_rate=sr), (0, 2, 1))
    if audio_ref.shape[-1] != speech.shape[-1]:
        raise ValueError(f"DAC ({audio_ref.shape[-1]}) != Wav2Vec2 ({speech.shape[-1]})")
    mx.eval(audio_ref, speech)
    return audio_ref, speech
