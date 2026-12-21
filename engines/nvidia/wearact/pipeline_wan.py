"""Causal TokenCat Wan2.2-5B streaming video virtual try-on pipeline.

Implements chunk-by-chunk autoregressive generation with:
  - 480p aspect-ratio buckets matching training & evaluation;
  - Causal 3D VAE streaming encoder & decoder feature caches (`_enc_feat_map` / `_feat_map`);
  - Finite sliding-window KV cache (`window_chunk_sink`) with pinned reference-garment +
    first-chunk sink tokens so arbitrary-length videos run in constant GPU memory;
  - First-class `stream()` iterator yielding decoded pixel chunks progressively as each
    chunk completes denoising + causal VAE decoding.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn


# Canonical 480p aspect-ratio buckets (height, width) matching training & WearAct-Bench.
ASPECT_RATIO_BUCKETS_480: dict[str, tuple[int, int]] = {
    '1.733': (832, 480),   # 9:16 portrait
    '1.353': (736, 544),   # 3:4 portrait
    '1.0':   (640, 640),   # 1:1 square
    '0.739': (544, 736),   # 4:3 landscape
    '0.577': (480, 832),   # 16:9 landscape
}

DEFAULT_CONFIG: dict[str, Any] = {
    'mode': 'v2v',
    'enable_tokencat': True,
    'tokencat_y_timestep_zero': True,
    'independent_first_frame': False,
    'warp_denoising_step': True,
    'context_noise': 0,
    # Streaming window configuration: 4 latent frames clean history + pinned ref/chunk0 sink
    'local_attn_size': 4,
    'sink_size': 0,
    'rope_mode': 'window_chunk_sink',
    'dynamic_ref_sink': True,
    'window_relative_rope': True,
    'pin_first_chunk': True,
    # Causal TokenCat generates 2 latent frames per block (= 5 pixel frames on chunk 0, 8 afterward)
    'num_frame_per_block': 2,
    'max_num_ref': 8,
    'image_or_video_shape': [1, 20, 48, 52, 30],
    # Asymmetric few-step schedules: 4 steps on chunk 0 for crisp structure, 2 steps on subsequent chunks
    'denoising_step_list': [1000, 500],
    'denoising_step_list_first_chunk': [1000, 750, 500, 250],
    'model_kwargs': {'timestep_shift': 5.0},
}


def resolve_default_backend_root() -> Path:
    """Resolve the bundled Wan2.2 TokenCat backbone (local wan_src or upstream demo/third_party/wan_src)."""
    here = Path(__file__).resolve().parent
    for candidate in (
        here / 'wan_src',
        here.parent / 'demo' / 'third_party' / 'wan_src',
    ):
        if (candidate / 'utils' / 'wan_wrapper.py').is_file():
            return candidate
    raise FileNotFoundError(
        f'Bundled Wan backend not found under {here / "wan_src"}; pass backend_root explicitly.'
    )


def resolve_480p_bucket(source_height: int, source_width: int) -> tuple[int, int, str]:
    """Select the nearest WearAct-480p resolution bucket (height, width, ratio_key)."""
    if source_height <= 0 or source_width <= 0:
        raise ValueError(f'Invalid video frame geometry: {source_height}x{source_width}')
    ratio = float(source_height) / float(source_width)
    ratio_key = min(ASPECT_RATIO_BUCKETS_480, key=lambda key: abs(float(key) - ratio))
    target_h, target_w = ASPECT_RATIO_BUCKETS_480[ratio_key]
    return int(target_h), int(target_w), ratio_key


def crop_and_resize(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Aspect-preserving cover resize + center crop matching source-video training preprocessing."""
    return ImageOps.fit(
        image.convert('RGB'),
        (target_width, target_height),
        method=Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )


def resize_and_pad(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Aspect-preserving fit resize + centered zero-padding so garments are never cropped."""
    return ImageOps.pad(
        image.convert('RGB'),
        (target_width, target_height),
        method=Image.Resampling.BILINEAR,
        color=0,
        centering=(0.5, 0.5),
    )


@dataclass
class StreamingChunkOutput:
    """One decoded chunk yielded live during streaming generation."""
    chunk_index: int
    total_chunks: int
    frame_start: int
    frame_end: int
    num_steps: int
    frames: np.ndarray            # [n, H, W, 3] float32 in [0, 1]
    source_frames: np.ndarray     # [n, H, W, 3] uint8
    reference_canvas: np.ndarray  # [H, W, 3] uint8
    encode_ms: float
    denoise_ms: float
    decode_ms: float
    total_ms: float
    latents: torch.Tensor | None = None  # Optional [1, block, 48, h, w] on CPU


@dataclass
class WanPipelineOutput:
    """Full video output returned when calling `pipe(...)`."""
    frames: np.ndarray                   # [frames, height, width, RGB], float32 [0, 1]
    latents: torch.Tensor | None = None  # Optional CPU [1, latent_frames, 48, H/16, W/16]


def _sdpa_attention(
    q, k, v, q_lens=None, k_lens=None, dropout_p=0.0,
    softmax_scale=None, q_scale=None, causal=False,
    window_size=(-1, -1), deterministic=False,
    dtype=torch.bfloat16, version=None, fa_version=None,
):
    """FlashAttention-compatible B,L,H,D fallback using native PyTorch SDPA kernels."""
    output_dtype = q.dtype
    window_size = tuple(window_size)
    q, k, v = [x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype) for x in (q, k, v)]
    if q_scale is not None:
        q = q * q_scale
    batch, nq, _, _ = q.shape
    nk = k.shape[1]
    mask = None
    if q_lens is not None or k_lens is not None or causal or window_size != (-1, -1):
        q_lengths = torch.full((batch,), nq, device=q.device) if q_lens is None else torch.as_tensor(q_lens, device=q.device)
        k_lengths = torch.full((batch,), nk, device=q.device) if k_lens is None else torch.as_tensor(k_lens, device=q.device)
        qi = torch.arange(nq, device=q.device)[None, :, None]
        ki = torch.arange(nk, device=q.device)[None, None, :]
        center = qi + (k_lengths - q_lengths)[:, None, None]
        mask = (qi < q_lengths[:, None, None]) & (ki < k_lengths[:, None, None])
        if causal:
            mask = mask & (ki <= center)
        left, right = window_size
        if left >= 0:
            mask = mask & (ki >= center - left)
        if right >= 0:
            mask = mask & (ki <= center + right)
        mask = mask[:, None]
    if q.shape[2] != k.shape[2]:
        if q.shape[2] % k.shape[2]:
            raise ValueError('query head count must be a multiple of key head count')
        repeats = q.shape[2] // k.shape[2]
        k, v = k.repeat_interleave(repeats, dim=2), v.repeat_interleave(repeats, dim=2)
    result = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, dropout_p=dropout_p, is_causal=False, scale=softmax_scale,
    )
    return result.transpose(1, 2).contiguous().to(output_dtype)


def _install_sdpa_fallback() -> None:
    """Install PyTorch SDPA fallback if FlashAttention extensions are unavailable."""
    for name in ('wan.modules.attention', 'wan.wan22.modules.attention'):
        module = sys.modules.get(name)
        if module is None:
            continue
        if any(getattr(module, flag, False) for flag in ('FLASH_ATTN_2_AVAILABLE', 'FLASH_ATTN_3_AVAILABLE')):
            continue
        if getattr(module, 'SAGE_ATTN_AVAILABLE', False) and not getattr(module, 'SAGE_ATTENTION_DISABLE', False):
            continue
        originals = tuple(fn for fn in (getattr(module, 'flash_attention', None), getattr(module, 'attention', None)) if fn is not None)
        if not originals:
            continue
        for module_name, consumer in list(sys.modules.items()):
            if module_name == 'wan' or module_name.startswith('wan.'):
                for attr in ('flash_attention', 'attention'):
                    if any(getattr(consumer, attr, None) is fn for fn in originals):
                        setattr(consumer, attr, _sdpa_attention)


def _backend(root: str | Path | None = None):
    """Import the Wan2.2 backbone package cleanly without polluting conflicting namespaces."""
    resolved_root = resolve_default_backend_root() if root is None else Path(root).expanduser().resolve(strict=True)
    for relative in ('utils/wan_wrapper.py', 'wan/wan22/modules/causal_model.py'):
        if not (resolved_root / relative).is_file():
            raise FileNotFoundError(resolved_root / relative)
    for name in ('utils', 'wan', 'utils.wan_wrapper'):
        module = sys.modules.get(name)
        if module is not None:
            origin = getattr(module, '__file__', None)
            if origin is None or not Path(origin).resolve().is_relative_to(resolved_root):
                raise RuntimeError(f'{name} is already loaded from another package; use a fresh process')
    if str(resolved_root) not in sys.path:
        sys.path.insert(0, str(resolved_root))
    backend = importlib.import_module('utils.wan_wrapper')
    _install_sdpa_fallback()
    return backend


def _filter_kwargs(fn: Any, candidates: Mapping[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _decode_metadata_dict(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    decoded: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            low = v.strip().lower()
            if low == 'true':
                decoded[k] = True
                continue
            if low == 'false':
                decoded[k] = False
                continue
            try:
                decoded[k] = json.loads(v)
                continue
            except Exception:
                pass
        decoded[k] = v
    return decoded or None


def _unwrap_checkpoint_state(saved: Mapping[str, Any]) -> tuple[dict[str, torch.Tensor], dict | None]:
    metadata = saved.get('architecture') if isinstance(saved.get('architecture'), dict) else None
    if metadata is None and isinstance(saved.get('metadata'), dict):
        metadata = saved['metadata']

    # Unwrap nested checkpoint containers if present; prefer flat state_dict directly.
    for container_key in ('state_dict', 'model', 'ema', 'generator_ema', 'generator'):
        sub = saved.get(container_key)
        if isinstance(sub, Mapping):
            if isinstance(sub.get('state_dict'), Mapping):
                sub = sub['state_dict']
            tensors = {k: v for k, v in sub.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
            if tensors:
                return tensors, _decode_metadata_dict(metadata)

    tensors = {k: v for k, v in saved.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
    for prefix in ('model_state_dict.', 'ema.', 'generator_ema.', 'generator.'):
        if any(k.startswith(prefix) for k in tensors):
            return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}, _decode_metadata_dict(metadata)
    return tensors, _decode_metadata_dict(metadata)


def _load_weights(transformer, checkpoint: str | Path, config, backend, allow_legacy: bool) -> None:
    path = Path(checkpoint).expanduser().resolve(strict=True)
    metadata: dict[str, Any] | None = None
    state: dict[str, torch.Tensor] | None = None

    if path.is_dir():
        cfg_file = path / 'config.json'
        if cfg_file.is_file():
            metadata = _decode_metadata_dict(json.loads(cfg_file.read_text(encoding='utf-8')))
        if (path / 'model.safetensors').is_file():
            path = path / 'model.safetensors'
        elif (path / 'diffusion_pytorch_model.safetensors').is_file():
            path = path / 'diffusion_pytorch_model.safetensors'
        elif (path / 'model.safetensors.index.json').is_file():
            index = json.loads((path / 'model.safetensors.index.json').read_text(encoding='utf-8'))
            from safetensors.torch import load_file
            state = {}
            for shard in sorted(set(index['weight_map'].values())):
                state.update(load_file(str(path / shard), device='cpu'))
        elif (path / 'model.pt').is_file():
            path = path / 'model.pt'
        else:
            candidates = sorted(path.glob('*.safetensors'))
            if len(candidates) == 1:
                path = candidates[0]
            else:
                raise ValueError(f'Checkpoint directory needs model.safetensors (or sharded index): {path}')

    if state is None and path.is_file():
        cfg_file = path.parent / 'config.json'
        if metadata is None and cfg_file.is_file():
            metadata = _decode_metadata_dict(json.loads(cfg_file.read_text(encoding='utf-8')))
        if path.suffix == '.safetensors':
            from safetensors import safe_open
            raw_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(path), framework='pt', device='cpu') as handle:
                st_meta = _decode_metadata_dict(handle.metadata())
                if metadata is None:
                    metadata = st_meta
                elif st_meta:
                    metadata = {**st_meta, **metadata}
                for k in handle.keys():
                    raw_tensors[k] = handle.get_tensor(k)
            state, _ = _unwrap_checkpoint_state(raw_tensors)
        else:
            try:
                saved = torch.load(path, map_location='cpu', weights_only=True)
            except TypeError:
                saved = torch.load(path, map_location='cpu')
            state, ckpt_meta = _unwrap_checkpoint_state(saved)
            if ckpt_meta is not None and metadata is None:
                metadata = ckpt_meta

    if not state:
        raise ValueError(f'No model tensors found in checkpoint: {checkpoint}')

    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        if key.startswith('model._fsdp_wrapped_module.'):
            key = key.replace('model._fsdp_wrapped_module.', 'model.', 1)
        elif key.startswith('_fsdp_wrapped_module.'):
            key = key[len('_fsdp_wrapped_module.'):]
        if not key.startswith('model.'):
            key = 'model.' + key
        normalized[key] = value

    # Validate architecture against either demo's validate_checkpoint_architecture or reference validator
    validator = getattr(backend, 'validate_checkpoint_architecture', None)
    if validator is not None:
        validator(
            normalized, metadata, backend.checkpoint_architecture(config),
            str(path), require_metadata=not allow_legacy,
        )
    else:
        legacy_validator = getattr(backend, 'validate_sft_checkpoint_architecture', None)
        if legacy_validator is not None:
            legacy_validator(
                normalized, metadata, backend.checkpoint_architecture(config),
                str(path), allow_legacy_tokencat=True, allow_missing_metadata=allow_legacy,
            )
    transformer.load_state_dict(normalized, strict=True)


class WanVideoEditPipeline(nn.Module):
    """Streaming causal Wan2.2-5B TokenCat pipeline for video virtual try-on.

    Architecture summary:
      1. Reference garment encoding: `1..max_num_ref` padded garment images are encoded once
         via the 48-channel causal VAE and committed into the transformer's sliding-window KV sink.
      2. Streaming source encoding: incoming video frames are grouped into chunks (`5` pixel frames
         on chunk 0, `8` pixel frames per subsequent chunk) and encoded incrementally using the
         causal 3D VAE encoder feature cache (`_enc_feat_map`).
      3. Few-step causal TokenCat denoising: chunk 0 uses a 4-step schedule `[1000, 750, 500, 250]`,
         while subsequent chunks use 2 steps `[1000, 500]`. Only clean predicted latents are committed
         to the KV cache (`tokencat_phase="commit", t=0`), keeping GPU memory bounded via `window_chunk_sink`.
      4. Progressive causal VAE decoding: each denoised latent block (`2` latent frames) is decoded
         immediately via `_feat_map` and yielded as RGB pixel frames (`stream()`), allowing real-time
         chunk-by-chunk display or incremental disk writing.
    """

    def __init__(self, transformer, text_encoder, vae, config):
        super().__init__()
        self.transformer, self.text_encoder, self.vae = transformer, text_encoder, vae
        self.config = SimpleNamespace(**config)
        if (
            self.config.mode != 'v2v'
            or not self.config.enable_tokencat
            or self.config.independent_first_frame
            or self.config.context_noise != 0
        ):
            raise ValueError('Only TokenCat v2v with clean context and no independent first frame is supported')
        if any(getattr(self.config, key, False) for key in ('enable_source_role_rope', 'source_role_ref_time_minus_one')):
            raise ValueError('Source-role RoPE is a bidirectional option, not supported by this causal pipeline')
        model = transformer.model
        if model.patch_embedding.in_channels != 48 or model.out_dim != 48:
            raise ValueError('Expected shared 48-channel Wan2.2 TokenCat patch embedding')
        if self.config.num_frame_per_block < 1 or self.config.max_num_ref < 1:
            raise ValueError('num_frame_per_block and max_num_ref must be positive')

        self.scheduler = (
            transformer.get_scheduler()
            if hasattr(transformer, 'get_scheduler')
            else transformer.scheduler
        )
        self._vae_uses_first_chunk_api = 'first_chunk' in inspect.signature(vae.decode_to_pixel).parameters
        self.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        checkpoint: str | Path,
        backend_root: str | Path | None = None,
        config: str | Path | dict[str, Any] | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        allow_legacy_checkpoint: bool = True,
    ) -> 'WanVideoEditPipeline':
        """Load Wan2.2-TI2V-5B base modules (T5 + VAE + causal transformer) and WearAct-480p safetensors checkpoint."""
        backend = _backend(backend_root)
        values = dict(DEFAULT_CONFIG)
        if config is not None:
            values.update(json.loads(Path(config).read_text(encoding='utf-8')) if isinstance(config, (str, Path)) else config)

        base = Path(pretrained_model_name_or_path).expanduser().resolve()
        if not base.is_dir():
            raise NotADirectoryError(base)
        for required in ('Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth'):
            if not (base / required).is_file():
                raise FileNotFoundError(f'Missing {required} inside base model directory {base}')
        if not (base / 'google' / 'umt5-xxl').is_dir():
            raise NotADirectoryError(f'Missing tokenizer directory google/umt5-xxl inside {base}')

        values['model_name'] = str(base)
        args = SimpleNamespace(**values)

        diffusion_kwargs = _filter_kwargs(
            backend.WanDiffusionWrapper.__init__,
            {
                'model_name': str(base),
                'architecture_name': 'Wan2.2-5B',
                'is_causal': True,
                'seq_list': args.image_or_video_shape,
                'local_attn_size': args.local_attn_size,
                'sink_size': args.sink_size,
                'enable_tokencat': True,
                'tokencat_y_timestep_zero': args.tokencat_y_timestep_zero,
                'load_weights': False,
                **dict(args.model_kwargs),
            },
        )
        transformer = backend.WanDiffusionWrapper(**diffusion_kwargs)
        transformer.model.num_frame_per_block = int(args.num_frame_per_block)

        if hasattr(backend, 'apply_inference_window_flags'):
            backend.apply_inference_window_flags(
                transformer.model, args, args.local_attn_size, args.num_frame_per_block
            )
        elif hasattr(backend, 'apply_causal_window_flags'):
            backend.apply_causal_window_flags(transformer.model, args)

        _load_weights(transformer, checkpoint, args, backend, allow_legacy_checkpoint)
        transformer.to(dtype=torch_dtype)

        t5_kwargs = _filter_kwargs(
            backend.WanTextEncoder.__init__,
            {'model_name': str(base), 'device': torch.device('cpu'), 'dtype': torch_dtype},
        )
        text_encoder = backend.WanTextEncoder(**t5_kwargs).to(dtype=torch_dtype)

        vae_kwargs = _filter_kwargs(
            backend.WanVAEWrapper.__init__,
            {'model_name': str(base), 'device': torch.device('cpu'), 'dtype': torch_dtype},
        )
        vae = backend.WanVAEWrapper(**vae_kwargs).to(dtype=torch_dtype)

        return cls(transformer, text_encoder, vae, values).to(dtype=torch_dtype)

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.transformer.parameters()).dtype

    def _schedule(self, first: bool = False) -> torch.Tensor:
        values = self.config.denoising_step_list
        if first and getattr(self.config, 'denoising_step_list_first_chunk', None) is not None:
            values = self.config.denoising_step_list_first_chunk
        if not values or any(not 0 <= t <= 1000 or int(t) != t for t in values):
            raise ValueError('denoising steps must be a nonempty list of integers in [0, 1000]')
        if any(a <= b for a, b in zip(values, values[1:])):
            raise ValueError('denoising steps must be strictly decreasing')
        steps = torch.tensor(values, dtype=torch.long)
        if getattr(self.config, 'warp_denoising_step', True):
            grid = torch.cat([self.scheduler.timesteps.cpu(), torch.zeros(1)])
            steps = grid[1000 - steps]
        return steps

    def _caches(self, batch: int, frames: int, h: int, w: int, block: int, device: torch.device, dtype: torch.dtype, num_ref_frames: int):
        model = self.transformer.model
        ph, pw = model.patch_size[-2:]
        if h % ph or w % pw:
            raise ValueError(f'Latent dimensions {h}x{w} must be divisible by patch size {ph}x{pw}')
        tokens = (h // ph) * (w // pw)
        if model.local_attn_size == -1:
            size = frames + num_ref_frames
        elif getattr(model, 'dynamic_ref_sink', False):
            pin = block if getattr(model, 'pin_first_chunk', False) else 0
            size = max(self.config.max_num_ref, num_ref_frames) + pin + model.local_attn_size + block
        else:
            raise ValueError('Finite-window TokenCat requires dynamic_ref_sink=True')
        heads, dim = model.num_heads, model.dim // model.num_heads
        kv, cross = [], []
        for _ in range(model.num_layers):
            kv.append({
                'k': torch.zeros(batch, size * tokens, heads, dim, device=device, dtype=dtype),
                'v': torch.zeros(batch, size * tokens, heads, dim, device=device, dtype=dtype),
                'global_end_index': torch.zeros(1, device=device, dtype=torch.long),
                'local_end_index': torch.zeros(1, device=device, dtype=torch.long),
            })
            cross.append({
                'k': torch.zeros(batch, model.text_len, heads, dim, device=device, dtype=dtype),
                'v': torch.zeros(batch, model.text_len, heads, dim, device=device, dtype=dtype),
                'is_init': False,
            })
        return tokens, kv, cross

    @staticmethod
    def prepare(
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        block_size: int = 2,
    ) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int, int, str]]:
        """Preprocess source video frames and garment reference(s) for WearAct-480p.

        - If `height`/`width` are omitted, automatically snaps to the nearest 480p bucket
          in `ASPECT_RATIO_BUCKETS_480` (e.g. `832x480`, `736x544`, `640x640`, `544x736`, `480x832`).
        - Source frames use cover-crop (`crop_and_resize`); garment references use centered fit-pad (`resize_and_pad`).
        - Tail frames are repeat-padded temporally to an integer number of latent chunks and trimmed on output.
        """
        if isinstance(video, np.ndarray):
            if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
                raise ValueError('numpy video must be uint8 [T, H, W, 3] RGB')
            pil_frames = [Image.fromarray(frame) for frame in video]
        else:
            pil_frames = list(video)
        if not pil_frames or not all(isinstance(frame, Image.Image) for frame in pil_frames):
            raise ValueError('video must be nonempty PIL frames or uint8 RGB numpy video')
        if (height is None) != (width is None):
            raise ValueError('height and width must be supplied together')

        w0, h0 = pil_frames[0].size
        if any(frame.size != (w0, h0) for frame in pil_frames):
            raise ValueError('All video frames must have the same spatial resolution')

        if height is None:
            h, w, ratio_key = resolve_480p_bucket(h0, w0)
        else:
            h, w = int(height), int(width)
            if min(h, w) < 1 or block_size < 1:
                raise ValueError('height, width and block_size must be positive integers')
            ratio_key = f'{h / w:.3f}'

        # Align spatial grid to 32-pixel patches (Wan2.2 16x VAE * 2x DiT patch)
        hp, wp = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32

        def _place_on_grid(img: Image.Image) -> np.ndarray:
            if (wp, hp) == (w, h):
                return np.asarray(img)
            padded = Image.new('RGB', (wp, hp))
            padded.paste(img, (0, 0))
            return np.asarray(padded)

        pixels = np.stack([_place_on_grid(crop_and_resize(frame, h, w)) for frame in pil_frames])

        latent_count = math.ceil((len(pil_frames) - 1) / 4) + 1
        if latent_count > 1:
            latent_count = math.ceil(latent_count / block_size) * block_size
        pixel_count = 4 * (latent_count - 1) + 1
        if pixel_count > len(pixels):
            pixels = np.concatenate([pixels, np.repeat(pixels[-1:], pixel_count - len(pixels), axis=0)])

        refs_raw = (
            [reference_image]
            if isinstance(reference_image, (Image.Image, str, Path))
            else list(reference_image)
        )
        if not refs_raw:
            raise ValueError('At least one garment reference image is required')
        ref_arrays: list[np.ndarray] = []
        for item in refs_raw:
            pil_ref = item.convert('RGB') if isinstance(item, Image.Image) else Image.open(item).convert('RGB')
            ref_arrays.append(_place_on_grid(resize_and_pad(pil_ref, h, w)))

        return pixels, ref_arrays, (len(pil_frames), h, w, ratio_key)

    def _encode_ref_latents(self, ref_arrays: Sequence[np.ndarray]) -> torch.Tensor:
        """Encode 1..N garment reference canvases into `[1, N, 48, h, w]` clean latents."""
        model = self.vae.model
        latents = []
        for ref in ref_arrays:
            model.clear_cache()
            tensor = (
                torch.from_numpy(ref.copy())
                .permute(2, 0, 1)[None, :, None]
                .float()
                .div(255.0)
                .mul(2.0)
                .sub(1.0)
                .to(device=self.device, dtype=self.dtype)
            )
            latents.append(self.vae.encode_to_latent(tensor).to(dtype=self.dtype))
            del tensor
        model.clear_cache()
        return torch.cat(latents, dim=1)

    def _encode_source_chunk(self, chunk_pixels: np.ndarray, first: bool) -> torch.Tensor:
        """Encode one source-video chunk while preserving the causal 3D VAE encoder cache."""
        x = (
            torch.from_numpy(chunk_pixels.copy())
            .permute(3, 0, 1, 2)[None]
            .float()
            .div(127.5)
            .sub(1.0)
            .to(device=self.device, dtype=self.dtype)
        )
        if self._vae_uses_first_chunk_api:
            return self.vae.encode_to_latent(x, use_cache=True, first_chunk=first).to(dtype=self.dtype)

        from wan.wan22.modules.vae2_2 import patchify
        model = self.vae.model
        parts = []
        count = 1 + (len(chunk_pixels) - 1) // 4 if first else len(chunk_pixels) // 4
        for i in range(count):
            if first:
                sl = slice(0, 1) if i == 0 else slice(1 + 4 * (i - 1), 1 + 4 * i)
            else:
                sl = slice(4 * i, 4 * (i + 1))
            model._enc_conv_idx = [0]
            parts.append(model.encoder(
                patchify(x[:, :, sl], patch_size=2),
                feat_cache=model._enc_feat_map,
                feat_idx=model._enc_conv_idx,
            ))
        mu, _ = model.conv1(torch.cat(parts, dim=2)).chunk(2, dim=1)
        mu = (mu - self.vae.mean.to(mu).view(1, model.z_dim, 1, 1, 1)) * (1.0 / self.vae.std.to(mu)).view(1, model.z_dim, 1, 1, 1)
        return mu.float().permute(0, 2, 1, 3, 4).to(dtype=self.dtype)

    def _decode_chunk(self, latent_block: torch.Tensor, first: bool) -> torch.Tensor:
        """Decode one clean latent block via the persistent causal 3D VAE decoder cache."""
        if self._vae_uses_first_chunk_api:
            decoded = self.vae.decode_to_pixel(latent_block, first_chunk=first)
            return decoded.float().mul(0.5).add(0.5).clamp(0.0, 1.0).cpu()

        from wan.wan22.modules.vae2_2 import unpatchify
        model = self.vae.model
        z = latent_block.permute(0, 2, 1, 3, 4)
        z = z / (1.0 / self.vae.std.to(z)).view(1, model.z_dim, 1, 1, 1) + self.vae.mean.to(z).view(1, model.z_dim, 1, 1, 1)
        x, frames = model.conv2(z), []
        for i in range(x.shape[2]):
            model._conv_idx = [0]
            out = model.decoder(
                x[:, :, i:i + 1],
                feat_cache=model._feat_map,
                feat_idx=model._conv_idx,
                **({'first_chunk': True} if first and i == 0 else {}),
            )
            frames.append(unpatchify(out, patch_size=2).float().clamp(-1.0, 1.0).cpu())
        return torch.cat(frames, dim=2).permute(0, 2, 1, 3, 4).mul(0.5).add(0.5).clamp(0.0, 1.0)

    def _sync_cuda(self) -> None:
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def stream(
        self,
        prompt: str,
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        seed: int = 42,
        generator: torch.Generator | None = None,
        return_latents: bool = False,
        callback_on_block_end: Callable | None = None,
    ) -> Iterator[StreamingChunkOutput]:
        """Yield decoded pixel chunks one block at a time as causal denoising + VAE decoding finish."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a nonempty string')
        if self.transformer.model.local_attn_size == -1:
            raise ValueError('Streaming video inference requires a finite local attention window')
        model = self.vae.model
        if any(tuple(getattr(getattr(model, name), 'kernel_size', ())) != (1, 1, 1) for name in ('conv1', 'conv2')):
            raise ValueError('Streaming requires pointwise VAE moment/input projections')
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)

        pixels, ref_arrays, (orig_count, h, w, _) = self.prepare(
            video, reference_image, height=height, width=width,
            block_size=self.config.num_frame_per_block,
        )
        frame_count = (len(pixels) - 1) // 4 + 1
        block = 1 if frame_count == 1 else int(self.config.num_frame_per_block)
        total_chunks = frame_count // block
        if len(ref_arrays) > self.config.max_num_ref:
            raise ValueError(f'Received {len(ref_arrays)} references, exceeding max_num_ref={self.config.max_num_ref}')

        # Independent noise generator for per-chunk x_T preserves bit-identical initial noise with batch eval
        noise_gen = torch.Generator(device=self.device).manual_seed(int(seed)) if generator is None else generator
        step_gen = torch.Generator(device=self.device).manual_seed(int(seed) + 1)

        model.clear_cache()
        kv, cross = [], []
        try:
            ref_latents = self._encode_ref_latents(ref_arrays)
            num_ref = ref_latents.shape[1]
            _, channels, lat_h, lat_w = ref_latents.shape[1:]
            tokens, kv, cross = self._caches(1, frame_count, lat_h, lat_w, block, self.device, self.dtype, num_ref)

            self.transformer.seq_len = 2 * block * tokens
            self.transformer.model.num_frame_per_block = block
            self.transformer.model.set_rope_time_offset(num_ref)

            cond = self.text_encoder(text_prompts=[prompt])

            def _predict(latent: torch.Tensor, timestep: int | torch.Tensor, start_frame: int, phase: str, y: torch.Tensor | None = None) -> torch.Tensor:
                t = torch.ones(1, latent.shape[1], device=self.device, dtype=torch.int64) * timestep
                cond['wan22_input_timestep'] = t[:, :, None].expand(-1, -1, tokens).reshape(1, -1).long()
                cond['wan22_input_timestep_clean_aug'] = None
                return self.transformer(
                    noisy_image_or_video=latent,
                    conditional_dict=cond,
                    timestep=t,
                    kv_cache=kv,
                    crossattn_cache=cross,
                    current_start=start_frame * tokens,
                    cache_start=start_frame * tokens,
                    y=y,
                    num_ref_frames=num_ref,
                    tokencat_phase=phase,
                    num_frame_per_block=block,
                )[1]

            # Prime persistent KV sink with garment reference latents, then start clean VAE video caches
            _predict(ref_latents, 0, 0, 'commit', y=None)
            model.clear_cache()

            pixel_cursor = 0
            for chunk_idx in range(total_chunks):
                is_first = chunk_idx == 0
                num_chunk_pixels = (1 + 4 * (block - 1)) if is_first else (4 * block)
                chunk_src = pixels[pixel_cursor:pixel_cursor + num_chunk_pixels]

                self._sync_cuda()
                t_chunk_start = time.perf_counter()

                # Stage 1: Causal 3D VAE streaming encode of source chunk
                source_latent = self._encode_source_chunk(chunk_src, first=is_first)
                self._sync_cuda()
                t_enc_end = time.perf_counter()

                # Stage 2: Few-step causal TokenCat denoising + KV commit
                x = torch.randn(source_latent.shape, device=self.device, dtype=self.dtype, generator=noise_gen)
                steps = self._schedule(first=is_first)
                start_frame = num_ref + chunk_idx * block
                for step_idx, step in enumerate(steps):
                    clean = _predict(x, step, start_frame, 'denoise', y=source_latent)
                    if step_idx + 1 < len(steps):
                        fresh = torch.randn(clean.shape, device=self.device, dtype=self.dtype, generator=step_gen)
                        next_t = steps[step_idx + 1] * torch.ones(block, device=self.device, dtype=torch.long)
                        x = self.scheduler.add_noise(clean.flatten(0, 1), fresh.flatten(0, 1), next_t).unflatten(0, clean.shape[:2])
                _predict(clean, 0, start_frame, 'commit', y=None)

                if callback_on_block_end is not None:
                    callback_on_block_end(self, chunk_idx, clean)

                self._sync_cuda()
                t_den_end = time.perf_counter()

                # Stage 3: Causal 3D VAE streaming decode (immediately emits RGB frames for this chunk)
                decoded = self._decode_chunk(clean, first=is_first)
                self._sync_cuda()
                t_dec_end = time.perf_counter()

                valid_n = min(decoded.shape[1], max(0, orig_count - pixel_cursor))
                out_frames = decoded[0, :valid_n, :, :h, :w].permute(0, 2, 3, 1).numpy()
                src_crop = chunk_src[:valid_n, :h, :w]
                ref_crop = ref_arrays[0][:h, :w]

                saved_lat = clean.cpu() if return_latents else None
                del source_latent, x, clean, decoded

                yield StreamingChunkOutput(
                    chunk_index=chunk_idx,
                    total_chunks=total_chunks,
                    frame_start=pixel_cursor,
                    frame_end=pixel_cursor + valid_n,
                    num_steps=len(steps),
                    frames=out_frames,
                    source_frames=src_crop,
                    reference_canvas=ref_crop,
                    encode_ms=(t_enc_end - t_chunk_start) * 1000.0,
                    denoise_ms=(t_den_end - t_enc_end) * 1000.0,
                    decode_ms=(t_dec_end - t_den_end) * 1000.0,
                    total_ms=(t_dec_end - t_chunk_start) * 1000.0,
                    latents=saved_lat,
                )
                pixel_cursor += valid_n
                if pixel_cursor >= orig_count:
                    break
        finally:
            kv.clear()
            cross.clear()
            model.clear_cache()

    @torch.inference_mode()
    def __call__(
        self,
        prompt: str,
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        seed: int = 42,
        generator: torch.Generator | None = None,
        return_latents: bool = False,
        callback_on_block_end: Callable | None = None,
    ) -> WanPipelineOutput:
        """Run streaming inference end-to-end and return concatenated frames (and optional latents)."""
        chunks_frames: list[np.ndarray] = []
        chunks_latents: list[torch.Tensor] = []
        with closing(self.stream(
            prompt, video, reference_image,
            height=height, width=width, seed=seed, generator=generator,
            return_latents=return_latents, callback_on_block_end=callback_on_block_end,
        )) as chunks:
            for chunk in chunks:
                chunks_frames.append(chunk.frames)
                if return_latents and chunk.latents is not None:
                    chunks_latents.append(chunk.latents)
        frames = np.concatenate(chunks_frames, axis=0) if chunks_frames else np.empty((0, 0, 0, 3), dtype=np.float32)
        latents = torch.cat(chunks_latents, dim=1) if (return_latents and chunks_latents) else None
        return WanPipelineOutput(frames=frames, latents=latents)
