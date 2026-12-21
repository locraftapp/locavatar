import os
from typing import List, Optional
import torch

from utils.scheduler import FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.t5 import umt5_xxl
from wan.wan22.modules.causal_model import CausalWan22Model, ROPE_MODES
from wan.wan22.modules.vae2_2 import _video_vae_2_2

# Runtime sliding-window flags, in the order they must be applied. All three are
# runtime-only (not register_to_config), so they have to be re-applied on every
# load; see CausalWan22Model.set_dynamic_ref_sink and friends.
CAUSAL_WINDOW_FLAGS = ("dynamic_ref_sink", "window_relative_rope", "pin_first_chunk")
CHECKPOINT_ARCHITECTURE_FIELDS = (
    "enable_tokencat",
    "patch_input_channels",
    "block_size_policy",
    "num_frame_per_block",
    "segment_layout_version",
)


def checkpoint_architecture(args):
    return {
        "enable_tokencat": True,
        "patch_input_channels": int(args.image_or_video_shape[2]),
        "block_size_policy": "image_p1_video_configured",
        "num_frame_per_block": int(getattr(args, "num_frame_per_block", 1)),
        "segment_layout_version": 1,
    }


def validate_checkpoint_architecture(
        state_dict, metadata, expected, label, require_metadata=True):
    metadata_fields = set() if metadata is None else {
        field for field in CHECKPOINT_ARCHITECTURE_FIELDS
        if field in metadata}
    if not metadata_fields:
        if require_metadata:
            raise ValueError(
                f"{label}: checkpoint is missing architecture metadata")
    else:
        missing = [
            field for field in CHECKPOINT_ARCHITECTURE_FIELDS
            if field not in metadata]
        if missing:
            raise ValueError(
                f"{label}: checkpoint architecture metadata is missing {missing}")
        mismatches = {
            field: (metadata[field], expected[field])
            for field in CHECKPOINT_ARCHITECTURE_FIELDS
            if metadata[field] != expected[field]
        }
        if mismatches:
            raise ValueError(
                f"{label}: checkpoint architecture mismatch: {mismatches}")

    patch_channels = {
        int(value.shape[1])
        for key, value in state_dict.items()
        if isinstance(key, str)
        and key.endswith("patch_embedding.weight")
        and getattr(value, "ndim", 0) >= 2
    }
    if not patch_channels:
        raise ValueError(
            f"{label}: checkpoint has no patch_embedding.weight")
    if patch_channels != {expected["patch_input_channels"]}:
        raise ValueError(
            f"{label}: checkpoint patch input channels {sorted(patch_channels)} "
            f"do not match expected {expected['patch_input_channels']}")


def resolve_causal_window_flags(args):
    """Final value of each CAUSAL_WINDOW_FLAGS entry that `args` requests.

    `rope_mode` is the named 2x2 interface over the last two flags (see
    ROPE_MODES). When present it is the single source of truth for both, so a
    config that sets `rope_mode: window` does not also have to flip
    `window_relative_rope`, and a stale `pin_first_chunk: true` left in the yaml
    cannot silently survive into an `absolute` run.
    """
    flags = {name: bool(getattr(args, name, False)) for name in CAUSAL_WINDOW_FLAGS}
    rope_mode = getattr(args, "rope_mode", None)
    if rope_mode is not None:
        if rope_mode not in ROPE_MODES:
            raise ValueError(
                f"unknown rope_mode {rope_mode!r}; expected one of "
                f"{sorted(ROPE_MODES)}")
        flags["window_relative_rope"], flags["pin_first_chunk"] = ROPE_MODES[rope_mode]
    return flags


def apply_inference_window_flags(model, args, local_attn_size, num_frame_per_block):
    """Apply the runtime sliding-window flags (dynamic_ref_sink / rope_mode).

    They are runtime-only, so without this the backbone would run
    absolute-position RoPE over a full cache. Only True is applied.
    """
    flags = resolve_causal_window_flags(args)

    if flags["window_relative_rope"] and local_attn_size == -1:
        raise ValueError(
            "window_relative_rope needs a sliding window to be relative to; "
            "global attention (local_attn_size=-1) never evicts and keeps "
            "absolute positions. Set local_attn_size, or use rope_mode "
            "'absolute'.")
    if local_attn_size != -1:
        if not flags["dynamic_ref_sink"]:
            raise ValueError(
                "finite-window TokenCat requires dynamic_ref_sink=true so every "
                "reference frame remains visible")
        block = int(num_frame_per_block)
        if block <= 0 or local_attn_size % block != 0:
            raise ValueError(
                f"finite-window TokenCat needs local_attn_size ({local_attn_size}) "
                f"to be a multiple of num_frame_per_block ({block})")
    if flags["pin_first_chunk"]:
        if not flags["dynamic_ref_sink"]:
            # pin_frames is only read inside the dynamic_ref_sink branch of
            # CausalWanSelfAttention, so without it the pin is a silent no-op.
            raise ValueError(
                "pin_first_chunk requires dynamic_ref_sink=True; the legacy fixed "
                "sink_size window has no per-batch sink to pin the chunk behind.")
        if local_attn_size != -1 and local_attn_size <= num_frame_per_block:
            raise ValueError(
                f"pin_first_chunk pins {num_frame_per_block} frames "
                f"(num_frame_per_block) inside the window, so local_attn_size "
                f"({local_attn_size}) must exceed it; otherwise the pinned chunk "
                f"leaves no room for clean history.")

    enabled = []
    for name in CAUSAL_WINDOW_FLAGS:
        if not flags[name]:
            continue
        getattr(model, f"set_{name}")(True)
        enabled.append(name)

    if enabled:
        print(f"[Pipeline] causal window flags: {', '.join(enabled)} "
              f"(W={local_attn_size} latent frames, P={num_frame_per_block})")
    return enabled


class WanTextEncoder(torch.nn.Module):
    def __init__(self, model_name) -> None:
        super().__init__()
        self.model_name = model_name

        self.text_encoder = umt5_xxl(
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load(os.path.join(self.model_name, "models_t5_umt5-xxl-enc-bf16.pth"),
                       map_location='cpu', weights_only=False)
        )

        self.tokenizer = HuggingfaceTokenizer(
            name=os.path.join(self.model_name, "google/umt5-xxl"), seq_len=512)

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(text_prompts)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0

        return {
            "prompt_embeds": context
        }


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name

        # Wan2.2-ti2v-5B uses a 48-channel VAE.
        self.mean = torch.tensor([
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
            -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
            -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ], dtype=torch.float32)
        self.std = torch.tensor([
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
        ], dtype=torch.float32)
        self.model = _video_vae_2_2(
            pretrained_path=os.path.join(self.model_name, "Wan2.2_VAE.pth"),
            z_dim=48,
            dim=160,
            dim_mult=[1, 2, 4, 4],
            temperal_downsample=[False, True, True],
        ).eval().requires_grad_(False)

    def clear_cache(self) -> None:
        self.model.clear_cache()

    def encode_to_latent(self, pixel: torch.Tensor, use_cache: bool = False,
                         first_chunk: bool = False) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache:
            assert pixel.shape[0] == 1, "Batch size must be 1 when using cache"

            def encode_one(u):
                return self.model.cached_encode(u, scale, first_chunk)
        else:
            def encode_one(u):
                return self.model.encode(u, scale)

        output = [encode_one(u.unsqueeze(0)).float().squeeze(0) for u in pixel]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor,
                        first_chunk: bool = False) -> torch.Tensor:
        """Streaming decode; the causal feat cache persists until clear_cache()."""
        assert latent.shape[0] == 1, "Batch size must be 1 when using cache"
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        zs = latent.permute(0, 2, 1, 3, 4)

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = []
        for u in zs:
            output.append(self.model.cached_decode(
                u.unsqueeze(0), scale, first_chunk).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output


class WanDiffusionWrapper(torch.nn.Module):
    _BASE_DIT_WEIGHT_FILES = (
        "diffusion_pytorch_model.safetensors",
        "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.bin",
        "diffusion_pytorch_model.bin.index.json",
    )

    def __init__(
            self,
            model_name,
            timestep_shift=5.0,
            local_attn_size=-1,
            sink_size=0,
            seq_list=[1, 21, 16, 60, 104],
            tokencat_y_timestep_zero=False,
            load_weights: bool | None = None,
    ):
        super().__init__()
        self.model_name = model_name

        if load_weights is None and os.path.isdir(model_name):
            use_pretrained = any(
                os.path.isfile(os.path.join(model_name, fname))
                for fname in self._BASE_DIT_WEIGHT_FILES
            )
        else:
            use_pretrained = True if load_weights is None else bool(load_weights)

        if use_pretrained:
            self.model = CausalWan22Model.from_pretrained(
                model_name, local_attn_size=local_attn_size, sink_size=sink_size,
                enable_tokencat=True,
                tokencat_y_timestep_zero=bool(tokencat_y_timestep_zero))
        else:
            # ConfigMixin.load_config() only reads config.json; it does not merge
            # model kwargs into the returned config. Apply the overrides explicitly,
            # otherwise the model is built with the class defaults
            # (local_attn_size=-1, tokencat_y_timestep_zero=False).
            cfg = dict(CausalWan22Model.load_config(model_name))
            cfg.update(
                local_attn_size=local_attn_size,
                sink_size=sink_size,
                enable_tokencat=True,
                tokencat_y_timestep_zero=bool(tokencat_y_timestep_zero),
            )
            orig_dtype = torch.get_default_dtype()
            orig_init = CausalWan22Model.init_weights
            orig_lin_reset = torch.nn.Linear.reset_parameters
            orig_c3d_reset = torch.nn.Conv3d.reset_parameters
            try:
                torch.set_default_dtype(torch.bfloat16)
                CausalWan22Model.init_weights = lambda _self: None
                torch.nn.Linear.reset_parameters = lambda _self: None
                torch.nn.Conv3d.reset_parameters = lambda _self: None
                self.model = CausalWan22Model.from_config(cfg)
            finally:
                torch.nn.Conv3d.reset_parameters = orig_c3d_reset
                torch.nn.Linear.reset_parameters = orig_lin_reset
                CausalWan22Model.init_weights = orig_init
                torch.set_default_dtype(orig_dtype)
            self.model.freqs = self.model._build_rope_freqs(
                self.model.dim // self.model.num_heads,
                self.model.rope_time_offset,
            )
        if (self.model.patch_embedding.in_channels != 48 or
                self.model.out_dim != 48):
            raise ValueError(
                "TokenCat requires a shared 48-channel patch embedding and "
                f"48-channel output, got in={self.model.patch_embedding.in_channels}, "
                f"out={self.model.out_dim}")
        self.model.set_rope_time_offset(0)

        patch_size = self.model.patch_size
        self.seq_len = int(
            seq_list[1] * seq_list[-2] / patch_size[-2] * seq_list[-1] / patch_size[-1]
        )
        self.model.eval()

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000)

    def _scheduler_tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The scheduler's sigmas / timesteps in float64 on `device`, copied once.

        They live on the host; copying them on every forward is a pageable
        host->device copy that blocks the host and cannot be captured in a CUDA
        graph.
        """
        sigmas, timesteps = self.scheduler.sigmas, self.scheduler.timesteps
        cached = self.__dict__.get("_scheduler_tables_cache")
        if (cached is None or cached[0] is not sigmas or cached[1] is not timesteps
                or cached[2].device != device):
            cached = (sigmas, timesteps,
                      sigmas.double().to(device), timesteps.double().to(device))
            self.__dict__["_scheduler_tables_cache"] = cached
        return cached[2], cached[3]

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """x0 = x_t - sigma_t * flow_pred, computed in float64."""
        original_dtype = flow_pred.dtype
        sigmas, timesteps = self._scheduler_tables(flow_pred.device)
        flow_pred, xt = flow_pred.double(), xt.double().to(flow_pred.device)

        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        kv_cache: List[dict],
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        cache_start: Optional[int] = None,
        y: Optional[torch.Tensor] = None,
        num_ref_frames: int = 1,
        tokencat_phase: Optional[str] = None,
        num_frame_per_block: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_embeds = conditional_dict["prompt_embeds"]

        # y (v2v conditioning video) arrives as [B, F, C, H, W] to match
        # noisy_image_or_video; the backbone consumes [B, C, F, H, W].
        if y is not None:
            y = y.permute(0, 2, 1, 3, 4)

        # Wan2.2 consumes a per-token timestep (see _set_wan22_timestep).
        input_timestep = conditional_dict["wan22_input_timestep"]

        # TokenCat concatenates source tokens after noisy tokens rather than channels.
        frames = noisy_image_or_video.shape[1]
        patch_size = self.model.patch_size
        tokens_per_frame = (
            (noisy_image_or_video.shape[-2] // patch_size[-2])
            * (noisy_image_or_video.shape[-1] // patch_size[-1]))
        source_frames = y.shape[2] if y is not None else 0
        dynamic_seq_len = int((frames + source_frames) * tokens_per_frame)

        kv_kwargs = {"num_ref_frames": num_ref_frames, "tokencat_phase": tokencat_phase}
        if num_frame_per_block is not None:
            kv_kwargs["num_frame_per_block"] = num_frame_per_block
        flow_pred = self.model(
            noisy_image_or_video.permute(0, 2, 1, 3, 4),
            t=input_timestep, context=prompt_embeds,
            seq_len=max(self.seq_len, dynamic_seq_len),
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start=current_start,
            cache_start=cache_start,
            y=y,
            **kv_kwargs
        ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])
        return flow_pred, pred_x0
