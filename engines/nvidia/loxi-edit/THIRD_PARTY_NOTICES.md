# Third-Party Notices (`engines/nvidia/loxi-edit`)

This directory implements a standalone pure C++20 / CUDA inference engine for **Loxi-Edit** real-time streaming video character replacement inside LocAvatar. LocAvatar's engine code in this directory is licensed under the root [Business Source License 1.1 (`BUSL-1.1`)](../../../LICENSE) (see also [COMMERCIAL.md](../../../COMMERCIAL.md)); it does **not** use Vidu S3 weights or Vidu S3 code.

## Upstream Models & Components

1. **Soul-AILab / Loxi-Edit**
   - Repository: https://github.com/Soul-AILab/Loxi-Edit
   - Model weights: https://huggingface.co/Soul-AILab/Loxi-Edit
   - License: Apache-2.0
   - Usage: Dual-stage 1.3B Wan2.1 causal DiT architecture (`high_noise_model` + `low_noise_model`), 4-step Stage-Local Forcing schedule, visual-ID 3D RoPE, and precomputed replacement text prompt embeddings (`replace.npz`).

2. **Wan-AI / Wan2.1 Causal 3D VAE (`Wan2.1_VAE.pth`)**
   - Repository: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B
   - License: Apache-2.0
   - Usage: Full 96-channel causal 3D VAE decoder (and optional encoder), re-implemented natively in C++/CUDA + cuDNN 9 NDHWC.

3. **LightX2V / Autoencoders (`lightvaew2_1.safetensors`)**
   - Repository: https://huggingface.co/lightx2v/Autoencoders
   - License: Apache-2.0
   - Usage: Optional 24-channel pruned Wan2.1 causal 3D VAE encoder for fast low-latency input conditioning (`LightEnc + FullDec` hybrid mode preserves full 96-channel decoder facial sharpness).

4. **Shared Native CUDA Kernels (in `third_party/`)**
   - **FlashAttention-2** (`third_party/flash-attn`, BSD-3-Clause): BF16 cross-attention and optional BF16 self-attention fallback (`--no-sage`).
   - **SageAttention INT8** (`third_party/sage-attention`, Apache-2.0): Zero-transpose NHD INT8 self-attention kernels.
