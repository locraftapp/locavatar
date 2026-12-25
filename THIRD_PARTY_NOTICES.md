# Third-party notices

**LocAvatar**'s own software — including its native NVIDIA CUDA (`engines/nvidia/*`), AMD ROCm/HIP (`engines/amd/*`), Apple Silicon Swift MLX (`engines/swift-mlx/*`), desktop app (`apps/desktop`), web demo (`apps/web`), and tooling (`scripts/*`) — is licensed by **VatarStudio LLC** under the [Business Source License 1.1 (`BUSL-1.1`)](LICENSE) (see [COMMERCIAL.md](COMMERCIAL.md)).

Third-party pretrained model weights, upstream model materials, and vendored libraries under [`third_party/`](third_party/) are **not** covered by LocAvatar's `BUSL-1.1` grant and remain strictly subject to their respective upstream licenses listed below.

---

## 1. Vidu S3 model components

- **Scope**: *"This product is based on Vidu S3."* Vidu S3 model weights, Vidu S3 demo assets, and any upstream-derived Vidu S3 materials are governed by the [Vidu S3 Community Model License Agreement](licenses/VIDU-S3-LICENSE) (including its Acceptable Use Policy and territorial terms). Attribution and a summary of changes are in [NOTICE](NOTICE); the [original Vidu S3 notice](licenses/VIDU-S3-NOTICE) refers to paths in the upstream project.
- **Weights**: Downloaded separately from [`locraftapp/vidu-s3-avatar-mini-int4`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4) or [`locraftapp/vidu-s3-avatar-mini-mlx`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-mlx).

| Component | Source and terms |
| --- | --- |
| Vidu S3 Avatar Mini backbone and Refiner | Shengshu Vidu S team. [Vidu S3 Community Model License Agreement](licenses/VIDU-S3-LICENSE). |
| Wan2.2 video VAE encoder | Copyright 2024–2025 The Alibaba Wan Team Authors. [Upstream weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0) · [Upstream notice](licenses/video-vae/NOTICE). |
| LightVAE decoder | Shengshu Vidu S team adapted the Wan VAE and trained the pruned decoder. The Wan-derived portions retain their Apache-2.0 terms. The decoder weights are covered by the [Vidu S3 agreement](licenses/VIDU-S3-LICENSE). [Upstream notice](licenses/video-vae/NOTICE). |
| Audio VAE | Based on [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec). DAC-derived code is copyright Descript. Vidu S team modifications and independently trained weights are copyright the Shengshu Vidu S team. [DAC MIT license](licenses/audio-vae/LICENSE.DAC-MIT) · [Vidu S3 Audio VAE MIT license](licenses/audio-vae/LICENSE) · [Upstream notice](licenses/audio-vae/NOTICE). |
| wav2vec2-base-960h | Meta. [Upstream model card](https://huggingface.co/facebook/wav2vec2-base-960h) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| T5Gemma text encoder and tokenizer | Google. [Upstream model card](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://gemma.ai/resources/terms/) · [Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy). |

For redistribution of T5Gemma or a covered derivative, see the [Gemma distribution terms and required notice](https://gemma.ai/resources/terms/#31-distribution-and-redistribution), the [Gemma use restrictions](https://gemma.ai/resources/terms/#32-use-restrictions), and section V.4 of the [Vidu S3 agreement](licenses/VIDU-S3-LICENSE).

---

## 2. SenseNova-Realita V1.0 (MiniMax H3) model components

- **Scope**: Inference integration follows [OpenSenseNova/SenseNova-Realita](https://github.com/OpenSenseNova/SenseNova-Realita) (Apache-2.0 code). SenseNova-Realita V1.0, MiniMax-H3, Sol-H3-VAE, and FastH3 model weights are governed by the [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE).
- **Weights**: Downloaded separately from [`locraftapp/h3-realtime`](https://huggingface.co/locraftapp/h3-realtime) or [`locraftapp/h3-realtime-mlx`](https://huggingface.co/locraftapp/h3-realtime-mlx).

| Component | Source and terms |
| --- | --- |
| SenseNova-Realita V1.0 DiT | SenseTime (OpenSenseNova), built on MiniMax-H3. [Upstream code](https://github.com/OpenSenseNova/SenseNova-Realita) (Apache-2.0) · [Upstream weights](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) · [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| MiniMax-H3 base DiT, 36L Video VAE & Audio VAE | MiniMax (Nanonoble Pte. Ltd.). [Upstream model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| Sol-H3-VAE (24L non-causal decoder) | NVIDIA Efficient-Large-Model / Sana team. [Upstream repository](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) · Code under [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0); distilled weights under [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| FastH3 (8L streaming video decoder) | Distilled 8-layer H3 Video VAE decoder. Distilled weights governed by [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| Qwen3-VL-32B multimodal encoder & tokenizer | Alibaba Qwen Team. [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| Pi-H3 1.5 2-step DWD Adapter (optional benchmark/offline) | [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3). Subject to upstream Pi-H3 and [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |

---

## 3. WearAct-480p model components

- **Scope**: Virtual try-on model weights and upstream components are Apache-2.0 and independent of Vidu S3 and MiniMax H3. See [engines/nvidia/wearact/THIRD_PARTY_NOTICES.md](engines/nvidia/wearact/THIRD_PARTY_NOTICES.md).
- **Weights**: Downloaded separately from [`locraftapp/wearact-480p-fp8`](https://huggingface.co/locraftapp/wearact-480p-fp8) or [`locraftapp/wearact-480p-mlx`](https://huggingface.co/locraftapp/wearact-480p-mlx).

| Component | Source and terms |
| --- | --- |
| WearAct-480p DiT | TaobaoTmall-AlgorithmProducts. [Upstream repo](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct) · [Upstream weights](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| Wan2.2-TI2V-5B VAE encoder | Alibaba Wan Team. [Upstream weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| LightVAE (64-ch Wan2.2 decoder) | [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |

---

## 4. Loxi-Edit model components

- **Scope**: Video character-swap model weights and upstream components are Apache-2.0 and completely independent of Vidu S3 and MiniMax H3 (no Vidu S3 weights or Vidu S3 code are used). See [engines/nvidia/loxi-edit/THIRD_PARTY_NOTICES.md](engines/nvidia/loxi-edit/THIRD_PARTY_NOTICES.md).
- **Weights**: Downloaded separately from [`locraftapp/loxi-edit-fp8`](https://huggingface.co/locraftapp/loxi-edit-fp8) or [`locraftapp/loxi-edit-mlx`](https://huggingface.co/locraftapp/loxi-edit-mlx).

| Component | Source and terms |
| --- | --- |
| Loxi-Edit Dual-Stage DiT | Soul-AILab. [Upstream repo](https://github.com/Soul-AILab/Loxi-Edit) · [Upstream weights](https://huggingface.co/Soul-AILab/Loxi-Edit) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| Wan2.1 Causal 3D VAE | Alibaba Wan Team. [Upstream weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| LightVAE (24-ch Wan2.1 VAE) | LightX2V. [Upstream weights](https://huggingface.co/lightx2v/Autoencoders) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |

---

## 5. Shared speech & upscaling components

| Component | Source and terms |
| --- | --- |
| NanoVSR | [NanoVSR](https://github.com/filippawlicki/nanovsr), MIT. See `licenses/NanoVSR-MIT.txt` in the Vidu S3 model bundle. |
| SenseVoice-Small-INT8 | [SenseVoice](https://github.com/FunAudioLLM/SenseVoice). See `asr/sensevoice-small-int8/LICENSE` in the model bundle. |
| MOSS-TTS-Nano and MOSS Audio Tokenizer Nano | OpenMOSS. See [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) and [MOSS Audio Tokenizer Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano). |
| Silero VAD | [Silero VAD](https://github.com/snakers4/silero-vad), MIT. |

---

## 6. Vendored third-party libraries (`third_party/`)

| Component | License and attribution |
| --- | --- |
| NVIDIA CUTLASS and CuTe | [Bundled license](third_party/cutlass/LICENSE.txt) (BSD-3-Clause). |
| FlashAttention | [Upstream notice](third_party/flash-attn/UPSTREAM-NOTICE.md) · [License files and attributions](third_party/flash-attn) (BSD-3-Clause). |
| SageAttention kernels from ComfyKitchen | [Bundled notice](third_party/sage-attention/NOTICE) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| nlohmann/json | [Bundled MIT license](third_party/nlohmann/LICENSE.MIT). |

The native CLI and desktop bundles invoke FFmpeg and FFprobe. The web bridge and frontend install their dependencies separately. See the [FFmpeg license information](https://ffmpeg.org/legal.html) and the license files shipped by each dependency.
