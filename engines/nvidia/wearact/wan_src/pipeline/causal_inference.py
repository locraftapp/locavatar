import torch

from utils.wan_wrapper import (
    WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, apply_inference_window_flags)
from wan.distributed.ulysses import get_sp_world_size

class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            text_encoder=None,
            vae=None,
            load_pretrained_dit: bool | None = None,
    ):
        super().__init__()
        # Step 1: Initialize all models
        self.model_name = args.model_name

        seq_list = list(args.image_or_video_shape)
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), model_name=self.model_name, seq_list=seq_list,
            local_attn_size=getattr(args, "local_attn_size", -1),
            sink_size=getattr(args, "sink_size", 0),
            tokencat_y_timestep_zero=bool(getattr(args, "tokencat_y_timestep_zero", False)),
            load_weights=load_pretrained_dit,
        )
        self.text_encoder = WanTextEncoder(model_name=self.model_name) if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper(model_name=self.model_name) if vae is None else vae

        self.generator.model.set_rope_time_offset(getattr(args, "max_num_ref", 8))

        self.scheduler = self.generator.scheduler
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Optional separate denoising schedule for the first chunk.
        if hasattr(args, "denoising_step_list_first_chunk") and args.denoising_step_list_first_chunk is not None:
            self.denoising_step_list_first_chunk = torch.tensor(
                args.denoising_step_list_first_chunk, dtype=torch.long)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list_first_chunk = timesteps[1000 - self.denoising_step_list_first_chunk]
        else:
            self.denoising_step_list_first_chunk = None

        self.num_transformer_blocks = self.generator.model.num_layers
        patch_size = self.generator.model.patch_size
        latent_height, latent_width = seq_list[-2], seq_list[-1]
        self.frame_seq_length = int(
            (latent_height // patch_size[-2]) * (latent_width // patch_size[-1])
        )
        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.local_attn_size = self.generator.model.local_attn_size

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        # RoPE position layout, first-chunk pinning and dynamic_ref_sink.
        apply_inference_window_flags(
            self.generator.model, args, self.local_attn_size, self.num_frame_per_block)

    def _set_wan22_timestep(self, conditional_dict, timestep, height, width, device):
        """Expand the per-frame timestep [B, F] to Wan2.2's per-token timestep
        [B, F * (H // 2) * (W // 2)] and store it in `conditional_dict`."""
        per_token_timestep = timestep[:, :, None, None].expand(
            -1, -1, height // 2, width // 2)
        conditional_dict['wan22_input_timestep'] = per_token_timestep.reshape(
            per_token_timestep.shape[0], -1).to(device=device, dtype=torch.long)

    def _initialize_kv_cache(self, batch_size, dtype, device, num_frames=None):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        if self.local_attn_size != -1:
            if getattr(self.generator.model, "dynamic_ref_sink", False):
                # local_attn_size is the fixed video window W of CLEAN HISTORY. The
                # current chunk (P frames) is written into the cache before the
                # gather and pin_first_chunk keeps another P frames resident, and up
                # to max_num_ref reference frames are pinned on top, so the buffer
                # must hold (max_num_ref + pin + W + P) frames — matching the
                # per-batch logical cap in CausalWanSelfAttention.
                pin_frames = (
                    self.num_frame_per_block
                    if getattr(self.generator.model, "pin_first_chunk", False) else 0
                )
                kv_cache_size = (
                    getattr(self.args, "max_num_ref", 0)
                    + pin_frames
                    + self.local_attn_size
                    + self.num_frame_per_block
                ) * self.frame_seq_length
                print(f"[KV cache] sliding window, "
                      f"{getattr(self.args, 'max_num_ref', 0)}(max_ref) + "
                      f"{pin_frames}(pin) + {self.local_attn_size}(W) + "
                      f"{self.num_frame_per_block}(P) latent frames "
                      f"x {self.frame_seq_length} tokens = {kv_cache_size} tokens")
            else:
                # Use the local attention size to compute the KV cache size
                kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Global attention: cache all tokens of the full clip. Size by the
            # actually generated latent frames (--num_output_frames can exceed the
            # config's clip length), falling back to image_or_video_shape. For v2v
            # add max_num_ref so the prepended reference frames also fit.
            if num_frames is None:
                num_frames = list(self.args.image_or_video_shape)[1]
            num_frames = num_frames + getattr(self.args, "max_num_ref", 0)
            kv_cache_size = num_frames * self.frame_seq_length
            print(f"[KV cache] global attention, {num_frames} latent frames "
                  f"x {self.frame_seq_length} tokens = {kv_cache_size} tokens")

        # Read the attention head count and head dim from the model so the cache
        # adapts to different backbones (wan2.1 has 12 heads, wan2.2-5B has 24).
        # head_dim is derived from dim // num_heads.
        num_heads = self.generator.model.num_heads
        head_dim = self.generator.model.dim // num_heads
        # Ulysses sequence parallel keeps a head-sharded cache: each rank only
        # stores the num_heads / world_size heads its attention computes.
        sp_world_size = get_sp_world_size()
        if num_heads % sp_world_size:
            raise ValueError(
                f"sequence parallel needs num_heads ({num_heads}) divisible by "
                f"the world size ({sp_world_size})")
        num_heads //= sp_world_size

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        # Match the model's head configuration (see _initialize_kv_cache) and use
        # the model's text_len as the cross-attention cache length instead of a
        # hardcoded 512, so wan2.2-5B (24 heads) works out of the box.
        num_heads = self.generator.model.num_heads
        head_dim = self.generator.model.dim // num_heads
        text_len = self.generator.model.text_len

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
