"""Pure-MLX Wan2.2 VAE Encoder and LightVAE 3D Causal Streaming Decoder for Vidu-S3.

Matches `3rdparty/Vidu-S3/engine/video_vae/wvae/wan2_2.py` and `light_wan2_2.py`:
- Encoder: Wan2.2 16x spatial / 4x temporal causal 3D VAE (`z_dim=48`, `dim=160`).
  Loads from either `.safetensors` (pre-extracted) or original `Wan2.2_VAE.pth`.
- Decoder: LightVAE distilled student decoder (`pruning_rate=0.75` -> `dec_dim=64`),
  with exact `CACHE_T=2` causal streaming state per latent frame.
"""
from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.safetensors_io import CheckpointStore


WAN22_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]

WAN22_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]

CACHE_T = 2


def _load_pth_encoder_tensors(pth_path: Path, dtype=mx.bfloat16) -> dict[str, mx.array]:
    """Load only `encoder.*` and `conv1.*` from a PyTorch `.pth` zip archive without requiring PyTorch."""
    # Try pure-stdlib PyTorch zip unpickler first so zero PyTorch import is needed
    try:
        return _read_torch_zip_filtered(pth_path, prefixes=("encoder.", "conv1."), dtype=dtype)
    except Exception:
        import torch

        raw = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        out: dict[str, mx.array] = {}
        for k, v in raw.items():
            if not (k.startswith("encoder.") or k.startswith("conv1.")):
                continue
            t = v.detach().cpu().contiguous()
            if t.dtype == torch.bfloat16:
                arr = mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
            else:
                arr = mx.array(t.numpy())
            out[k] = arr.astype(dtype)
        return out


def _read_torch_zip_filtered(path: Path, prefixes: tuple[str, ...], dtype=mx.bfloat16) -> dict[str, mx.array]:
    """Minimal pure-Python reader for standard PyTorch ZIP checkpoints (`data.pkl` + `data/<id>`)."""
    zf = zipfile.ZipFile(path, "r")
    names = zf.namelist()
    pkl_name = next(n for n in names if n.endswith("data.pkl"))
    root_prefix = pkl_name[: -len("data.pkl")]

    _STORAGE_DTYPE = {
        "FloatStorage": (np.float32, False, 4),
        "HalfStorage": (np.float16, False, 2),
        "BFloat16Storage": (np.uint16, True, 2),
        "DoubleStorage": (np.float64, False, 8),
        "IntStorage": (np.int32, False, 4),
        "LongStorage": (np.int64, False, 8),
        "ByteStorage": (np.uint8, False, 1),
    }

    class _StorageRef:
        __slots__ = ("dtype_name", "key", "numel")

        def __init__(self, dtype_name: str, key: str, numel: int) -> None:
            self.dtype_name = dtype_name
            self.key = key
            self.numel = numel

    class _TensorRef:
        __slots__ = ("storage", "offset", "size", "stride")

        def __init__(self, storage: _StorageRef, offset: int, size: tuple[int, ...], stride: tuple[int, ...]) -> None:
            self.storage = storage
            self.offset = offset
            self.size = size
            self.stride = stride

    def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
        return _TensorRef(storage, int(storage_offset), tuple(int(s) for s in size), tuple(int(s) for s in stride))

    class _Unpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            # ('storage', StorageClass, key, location, numel)
            _, cls_name, key, _, numel = pid
            return _StorageRef(cls_name, str(key), int(numel))

        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch" and name in _STORAGE_DTYPE:
                return name
            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            raise pickle.UnpicklingError(f"Unsupported global {module}.{name}")

    with zf.open(pkl_name) as fp:
        state = _Unpickler(fp).load()

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    out: dict[str, mx.array] = {}
    for k, ref in state.items():
        if not isinstance(ref, _TensorRef) or not k.startswith(prefixes):
            continue
        np_dt, is_bf16, itemsize = _STORAGE_DTYPE[ref.storage.dtype_name]
        raw_bytes = zf.read(f"{root_prefix}data/{ref.storage.key}")
        count = int(np.prod(ref.size)) if ref.size else 1
        start = ref.offset * itemsize
        arr_np = np.frombuffer(raw_bytes[start : start + count * itemsize], dtype=np_dt).reshape(ref.size)
        arr = mx.array(arr_np)
        if is_bf16:
            arr = arr.view(mx.bfloat16)
        out[k] = arr.astype(dtype)
    zf.close()
    return out


# All internal tensors in MLX 3D VAE use channels-last `[B, T, H, W, C]`!
def _rms_norm_channel(x: mx.array, gamma: mx.array, eps: float = 1e-12) -> mx.array:
    """Matches Wan2.2 `RMS_norm`: `F.normalize(x, dim=C) * sqrt(C) * gamma`."""
    c = x.shape[-1]
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.maximum(mx.sum(xf * xf, axis=-1, keepdims=True), eps))
    return (xf * inv * (c ** 0.5) * gamma.astype(mx.float32)).astype(x.dtype)


def _patchify_2x_bthwc(x: mx.array) -> mx.array:
    # Matches `rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=2, r=2)`
    # In BTHWC: [B, T, H*2, W*2, C] -> [B, T, H, W, C*4] with channel order (c, r_w, q_h)
    b, t, h2, w2, c = x.shape
    x = x.reshape(b, t, h2 // 2, 2, w2 // 2, 2, c)
    x = x.transpose(0, 1, 2, 4, 6, 5, 3)  # [B, T, H, W, C, r_w, q_h]
    return x.reshape(b, t, h2 // 2, w2 // 2, c * 4)


def _unpatchify_2x_bthwc(x: mx.array) -> mx.array:
    # Inverse of patchify: [B, T, H, W, C*4] (order c, r_w, q_h) -> [B, T, H*2, W*2, C]
    b, t, h, w, c4 = x.shape
    c = c4 // 4
    x = x.reshape(b, t, h, w, c, 2, 2)  # [B, T, H, W, C, r_w, q_h]
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)  # [B, T, H, q_h, W, r_w, C]
    return x.reshape(b, t, h * 2, w * 2, c)


class _CausalConv3d:
    """Causal 3D conv operating on `[B, T, H, W, C]` with MLX weights `[O, kT, kH, kW, I]`."""

    def __init__(self, weight_oithw: mx.array, bias: mx.array | None, stride=(1, 1, 1), padding=(1, 1, 1)) -> None:
        self.weight = mx.transpose(weight_oithw, (0, 2, 3, 4, 1))
        self.bias = bias
        self.stride = stride
        self.pad_t = 2 * padding[0]
        self.pad_h = padding[1]
        self.pad_w = padding[2]
        self.kt = int(weight_oithw.shape[2])

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        pt = self.pad_t
        if cache_x is not None and pt > 0:
            x = mx.concatenate([cache_x, x], axis=1)
            pt -= cache_x.shape[1]
        if pt > 0 or self.pad_h > 0 or self.pad_w > 0:
            x = mx.pad(x, [(0, 0), (pt, 0), (self.pad_h, self.pad_h), (self.pad_w, self.pad_w), (0, 0)])
        y = mx.conv3d(x, self.weight, stride=self.stride, padding=(0, 0, 0))
        return y if self.bias is None else y + self.bias


class _Conv2dBTHWC:
    def __init__(self, weight_oihw: mx.array, bias: mx.array | None, stride=(1, 1), pad_mode: str = "same") -> None:
        self.weight = mx.transpose(weight_oihw, (0, 2, 3, 1))
        self.bias = bias
        self.stride = stride
        self.pad_mode = pad_mode  # "same" (pad 1), "asym" (0,1,0,1), or "none"

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        x2 = x.reshape(b * t, h, w, c)
        if self.pad_mode == "same":
            y = mx.conv2d(x2, self.weight, stride=self.stride, padding=1)
        elif self.pad_mode == "asym":
            x2 = mx.pad(x2, [(0, 0), (0, 1), (0, 1), (0, 0)])
            y = mx.conv2d(x2, self.weight, stride=self.stride, padding=0)
        else:
            y = mx.conv2d(x2, self.weight, stride=self.stride, padding=0)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])


def _cache_conv3d(conv: _CausalConv3d, x: mx.array, feat_cache: list | None, feat_idx: list[int]) -> mx.array:
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, -CACHE_T:, :, :, :]
    if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
        cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
    y = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return y


class _ResBlock:
    def __init__(self, get_w, prefix: str, has_shortcut: bool) -> None:
        self.g0 = get_w(f"{prefix}.residual.0.gamma").reshape(-1)
        self.c1 = _CausalConv3d(get_w(f"{prefix}.residual.2.weight"), get_w(f"{prefix}.residual.2.bias"), padding=(1, 1, 1))
        self.g1 = get_w(f"{prefix}.residual.3.gamma").reshape(-1)
        self.c2 = _CausalConv3d(get_w(f"{prefix}.residual.6.weight"), get_w(f"{prefix}.residual.6.bias"), padding=(1, 1, 1))
        if has_shortcut:
            self.shortcut = _CausalConv3d(get_w(f"{prefix}.shortcut.weight"), get_w(f"{prefix}.shortcut.bias"), padding=(0, 0, 0))
        else:
            self.shortcut = None

    def __call__(self, x: mx.array, feat_cache: list | None = None, feat_idx: list[int] | None = None) -> mx.array:
        h = self.shortcut(x) if self.shortcut is not None else x
        y = nn.silu(_rms_norm_channel(x, self.g0))
        y = _cache_conv3d(self.c1, y, feat_cache, feat_idx)  # type: ignore[arg-type]
        y = nn.silu(_rms_norm_channel(y, self.g1))
        y = _cache_conv3d(self.c2, y, feat_cache, feat_idx)  # type: ignore[arg-type]
        return y + h


class _AttnBlock:
    def __init__(self, get_w, prefix: str) -> None:
        self.gamma = get_w(f"{prefix}.norm.gamma").reshape(-1)
        self.qkv = _Conv2dBTHWC(get_w(f"{prefix}.to_qkv.weight"), get_w(f"{prefix}.to_qkv.bias"), pad_mode="none")
        self.proj = _Conv2dBTHWC(get_w(f"{prefix}.proj.weight"), get_w(f"{prefix}.proj.bias"), pad_mode="none")

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        y = _rms_norm_channel(x, self.gamma)
        qkv = self.qkv(y).reshape(b * t, 1, h * w, 3, c)
        q, k, v = qkv[:, :, :, 0, :], qkv[:, :, :, 1, :], qkv[:, :, :, 2, :]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=c ** -0.5)
        out = out.reshape(b, t, h, w, c)
        return x + self.proj(out)


def _avg_down3d(x: mx.array, out_channels: int, factor_t: int, factor_s: int) -> mx.array:
    b, t, h, w, c = x.shape
    pad_t = (factor_t - t % factor_t) % factor_t
    if pad_t > 0:
        x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])
        t += pad_t
    # Match Wan2.2 AvgDown3D channel-first reshape:
    # [B, C, T//ft, ft, H//fs, fs, W//fs, fs] -> permute(0, 1, 3, 5, 7, 2, 4, 6) -> group mean
    x = x.reshape(b, t // factor_t, factor_t, h // factor_s, factor_s, w // factor_s, factor_s, c)
    x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)  # [B, T', H', W', C, ft, fs, fs]
    factor = factor_t * factor_s * factor_s
    group_size = (c * factor) // out_channels
    x = x.reshape(b, t // factor_t, h // factor_s, w // factor_s, out_channels, group_size)
    return mx.mean(x, axis=-1)


def _dup_up3d(x: mx.array, out_channels: int, factor_t: int, factor_s: int, first_chunk: bool = False) -> mx.array:
    b, t, h, w, c = x.shape
    factor = factor_t * factor_s * factor_s
    repeats = (out_channels * factor) // c
    x = mx.repeat(x, repeats, axis=-1)
    # Matches `view(B, out_c, ft, fs, fs, T, H, W).permute(0,1,5,2,6,3,7,4)`
    x = x.reshape(b, t, h, w, out_channels, factor_t, factor_s, factor_s)
    x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)  # [B, T, ft, H, fs, W, fs, out_c]
    x = x.reshape(b, t * factor_t, h * factor_s, w * factor_s, out_channels)
    if first_chunk and factor_t > 1:
        x = x[:, factor_t - 1 :, :, :, :]
    return x


def _nearest_2x_bthwc(x: mx.array) -> mx.array:
    x = mx.repeat(x, 2, axis=2)
    x = mx.repeat(x, 2, axis=3)
    return x


class Wan22EncoderMLX:
    """Pure-MLX Wan2.2 3D Causal Video Encoder (single-image & frame encoding)."""

    def __init__(self, weights_path: str | Path, dtype=mx.bfloat16) -> None:
        self.dtype = dtype
        p = Path(weights_path)
        if p.suffix == ".safetensors":
            sd = {}
            with CheckpointStore(p) as store:
                for k in store.keys():
                    if k.startswith("encoder.") or k.startswith("conv1."):
                        sd[k] = store.get_mlx(k, dtype=dtype)
        else:
            sd = _load_pth_encoder_tensors(p, dtype=dtype)

        def get_w(name: str) -> mx.array:
            return sd[name]

        self.mean = mx.array(WAN22_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, 48)
        self.inv_std = (1.0 / mx.array(WAN22_STD, dtype=mx.float32)).reshape(1, 1, 1, 1, 48)

        self.conv1_in = _CausalConv3d(get_w("encoder.conv1.weight"), get_w("encoder.conv1.bias"), padding=(1, 1, 1))
        dim_mult = [1, 2, 4, 4]
        dims = [160 * u for u in [1] + dim_mult]
        t_down = [False, True, True]
        self.downs = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_flag = t_down[i] if i < len(t_down) else False
            s_flag = i != len(dim_mult) - 1
            blocks = []
            cur_d = in_d
            for j in range(2):
                pfx = f"encoder.downsamples.{i}.downsamples.{j}"
                blocks.append(_ResBlock(get_w, pfx, has_shortcut=(cur_d != out_d)))
                cur_d = out_d
            resample_conv = None
            resample_time = None
            if s_flag:
                rp = f"encoder.downsamples.{i}.downsamples.2"
                resample_conv = _Conv2dBTHWC(get_w(f"{rp}.resample.1.weight"), get_w(f"{rp}.resample.1.bias"), stride=(2, 2), pad_mode="asym")
                if t_flag:
                    resample_time = _CausalConv3d(
                        get_w(f"{rp}.time_conv.weight"), get_w(f"{rp}.time_conv.bias"), stride=(2, 1, 1), padding=(0, 0, 0)
                    )
            self.downs.append((out_d, t_flag, s_flag, blocks, resample_conv, resample_time))

        self.mid0 = _ResBlock(get_w, "encoder.middle.0", has_shortcut=False)
        self.mid_attn = _AttnBlock(get_w, "encoder.middle.1")
        self.mid2 = _ResBlock(get_w, "encoder.middle.2", has_shortcut=False)
        self.head_g = get_w("encoder.head.0.gamma").reshape(-1)
        self.head_conv = _CausalConv3d(get_w("encoder.head.2.weight"), get_w("encoder.head.2.bias"), padding=(1, 1, 1))
        self.quant_conv = _CausalConv3d(get_w("conv1.weight"), get_w("conv1.bias"), padding=(0, 0, 0))
        mx.eval(*sd.values())

    def encode_single_image(self, image_hwc_neg1_1: np.ndarray | mx.array) -> mx.array:
        """Encode `[H, W, 3]` in `[-1, 1]` -> normalized `[1, 48, 1, H//16, W//16]` float32."""
        x = mx.array(image_hwc_neg1_1, dtype=self.dtype) if not isinstance(image_hwc_neg1_1, mx.array) else image_hwc_neg1_1.astype(self.dtype)
        if x.ndim == 3:
            x = x[None, None]  # [1, 1, H, W, 3]
        elif x.ndim == 4:
            x = x[:, None]
        x = _patchify_2x_bthwc(x)
        h = self.conv1_in(x)
        for out_d, t_flag, s_flag, blocks, r_conv, _ in self.downs:
            shortcut = _avg_down3d(h, out_d, factor_t=2 if t_flag else 1, factor_s=2 if s_flag else 1)
            for blk in blocks:
                h = blk(h)
            if r_conv is not None:
                h = r_conv(h)
            # For single frame (T=1), downsample3d does not call time_conv (only caches frame 0)
            h = h + shortcut
        h = self.mid0(h)
        h = self.mid_attn(h)
        h = self.mid2(h)
        h = self.head_conv(nn.silu(_rms_norm_channel(h, self.head_g)))
        h = self.quant_conv(h)
        mu = h[:, :, :, :, :48].astype(mx.float32)
        lat = (mu - self.mean) * self.inv_std  # [1, 1, H/16, W/16, 48]
        out = mx.transpose(lat, (0, 4, 1, 2, 3))  # [1, 48, 1, H/16, W/16]
        mx.eval(out)
        return out


class LightVAEDecoderMLX:
    """Pure-MLX LightVAE 3D causal streaming decoder (`pruning_rate=0.75`, `dec_dim=64`)."""

    def __init__(self, lightvae_dir_or_ckpt: str | Path, dtype=mx.bfloat16) -> None:
        self.dtype = dtype
        p = Path(lightvae_dir_or_ckpt)
        if p.is_dir():
            cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
            ckpt_path = p / "decoder.safetensors"
        else:
            cfg_path = p.parent / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {"pruning_rate": 0.75, "use_ema": True}
            ckpt_path = p

        use_ema = bool(cfg.get("use_ema", True))
        pruning_rate = float(cfg.get("pruning_rate", 0.75))
        dec_dim = max(1, int(round(256 * (1.0 - pruning_rate))))

        sd: dict[str, mx.array] = {}
        with CheckpointStore(ckpt_path) as store:
            self._store_keys = set(store.keys())

            def _load(prefix: str, key: str) -> mx.array:
                full = f"ae.student.{prefix}.{key}"
                ema = "model_ema." + full.replace(".", "")
                if use_ema and ema in store:
                    return store.get_mlx(ema, dtype=dtype)
                if full in store:
                    return store.get_mlx(full, dtype=dtype)
                direct = f"{prefix}.{key}"
                if direct in store:
                    return store.get_mlx(direct, dtype=dtype)
                raise KeyError(f"Missing LightVAE key {full} / {ema} / {direct}")

            self.mean = mx.array(WAN22_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, 48)
            self.std = mx.array(WAN22_STD, dtype=mx.float32).reshape(1, 1, 1, 1, 48)

            self.conv2 = _CausalConv3d(_load("conv2", "weight"), _load("conv2", "bias"), padding=(0, 0, 0))
            self.dec_conv1 = _CausalConv3d(_load("decoder", "conv1.weight"), _load("decoder", "conv1.bias"), padding=(1, 1, 1))
            self.mid0 = _ResBlock(lambda k: _load("decoder", k), "middle.0", has_shortcut=False)
            self.mid_attn = _AttnBlock(lambda k: _load("decoder", k), "middle.1")
            self.mid2 = _ResBlock(lambda k: _load("decoder", k), "middle.2", has_shortcut=False)

            dim_mult = [1, 2, 4, 4]
            dims = [dec_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
            t_up = [True, True, False]
            self.ups = []
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                t_flag = t_up[i] if i < len(t_up) else False
                u_flag = i != len(dim_mult) - 1
                blocks = []
                cur_d = in_d
                for j in range(3):
                    pfx = f"upsamples.{i}.upsamples.{j}"
                    blocks.append(_ResBlock(lambda k: _load("decoder", k), pfx, has_shortcut=(cur_d != out_d)))
                    cur_d = out_d
                r_conv = None
                r_time = None
                if u_flag:
                    rp = f"upsamples.{i}.upsamples.3"
                    r_conv = _Conv2dBTHWC(_load("decoder", f"{rp}.resample.1.weight"), _load("decoder", f"{rp}.resample.1.bias"), pad_mode="same")
                    if t_flag:
                        r_time = _CausalConv3d(
                            _load("decoder", f"{rp}.time_conv.weight"), _load("decoder", f"{rp}.time_conv.bias"), padding=(1, 0, 0)
                        )
                self.ups.append((out_d, t_flag, u_flag, blocks, r_conv, r_time))

            self.head_g = _load("decoder", "head.0.gamma").reshape(-1)
            self.head_conv = _CausalConv3d(_load("decoder", "head.2.weight"), _load("decoder", "head.2.bias"), padding=(1, 1, 1))
            sd["done"] = self.head_g

        # Count causal conv slots (including time_conv slots in upsample3d)
        # 1 (conv1) + 4 (mid0, mid2) + sum(3*2 + (1 if t_flag)) + 1 (head) = 32 slots
        self._num_cache_slots = 1 + 4 + sum(6 + (1 if t_f and u_f else 0) for _, t_f, u_f, _, _, _ in self.ups) + 1
        self.reset_stream()

    def reset_stream(self) -> None:
        self._feat_cache: list = [None] * self._num_cache_slots
        self._first_chunk = True

    def decode_streaming_chunk(self, z_bcthw: mx.array) -> mx.array:
        """Decode one latent frame `[1, 48, 1, h, w]` -> `[T_out, H, W, 3]` float32 in `[-1, 1]`.

        `T_out` is 1 on the first chunk and 4 on every subsequent chunk.
        """
        # [1, 48, T, h, w] -> [1, T, h, w, 48]
        z = mx.transpose(z_bcthw.astype(mx.float32), (0, 2, 3, 4, 1))
        z = (z * self.std + self.mean).astype(self.dtype)
        x = self.conv2(z)

        feat_idx = [0]
        fc = self._feat_cache
        first = self._first_chunk

        x = _cache_conv3d(self.dec_conv1, x, fc, feat_idx)
        x = self.mid0(x, fc, feat_idx)
        x = self.mid_attn(x)
        x = self.mid2(x, fc, feat_idx)

        for out_d, t_flag, u_flag, blocks, r_conv, r_time in self.ups:
            x_in = x
            for blk in blocks:
                x = blk(x, fc, feat_idx)
            if u_flag:
                if t_flag and r_time is not None:
                    idx = feat_idx[0]
                    if fc[idx] is None:
                        fc[idx] = "Rep"
                        feat_idx[0] += 1
                    else:
                        cache_x = x[:, -CACHE_T:, :, :, :]
                        if cache_x.shape[1] < 2 and fc[idx] is not None and fc[idx] != "Rep":
                            cache_x = mx.concatenate([fc[idx][:, -1:, :, :, :], cache_x], axis=1)
                        elif cache_x.shape[1] < 2 and fc[idx] == "Rep":
                            cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                        if fc[idx] == "Rep":
                            x = r_time(x)
                        else:
                            x = r_time(x, fc[idx])
                        fc[idx] = cache_x
                        feat_idx[0] += 1
                        b, t, h, w, c2 = x.shape
                        c = c2 // 2
                        # Match PyTorch: x.reshape(b, 2, c, t, h, w).stack((0,1), dim=3).reshape(b, c, t*2, h, w)
                        x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)
                x = _nearest_2x_bthwc(x)
                assert r_conv is not None
                x = r_conv(x)
                x = x + _dup_up3d(x_in, out_d, factor_t=2 if t_flag else 1, factor_s=2, first_chunk=first)

        x = nn.silu(_rms_norm_channel(x, self.head_g))
        x = _cache_conv3d(self.head_conv, x, fc, feat_idx)
        x = _unpatchify_2x_bthwc(x)  # [1, T_out, H, W, 3]
        self._first_chunk = False
        out = x[0].astype(mx.float32)
        mx.eval(out)
        return out
