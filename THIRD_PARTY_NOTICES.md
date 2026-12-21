# Third-party notices

LocAvatar supports two native local video-avatar engines — **Vidu S3** and **SenseNova-Realita V1.0 (MiniMax H3)** — alongside shared local speech and upscaling components.

- **Vidu S3**: This product is based on Vidu S3. The [Vidu S3 Community Model License Agreement](LICENSE) includes the Acceptable Use Policy. Its attribution and a summary of LocAvatar's changes are in [NOTICE](NOTICE). The [original Vidu S3 notice](licenses/VIDU-S3-NOTICE) refers to paths in the upstream project.
- **SenseNova-Realita V1.0 (MiniMax H3)**: Inference integration follows [OpenSenseNova/SenseNova-Realita](https://github.com/OpenSenseNova/SenseNova-Realita) (Apache-2.0 code). SenseNova-Realita V1.0, MiniMax-H3, Sol-H3-VAE, and FastH3 model weights are governed by the [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE).

## Vidu S3 model components

Model weights are downloaded separately from [`locraftapp/vidu-s3-avatar-mini-int4`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4). See the bundle's license files and the upstream terms for each component.

| Component | Source and terms |
| --- | --- |
| Vidu S3 Avatar Mini backbone and Refiner | Shengshu Vidu S team. [Vidu S3 Community Model License Agreement](LICENSE). |
| Wan2.2 video VAE encoder | Copyright 2024–2025 The Alibaba Wan Team Authors. [Upstream weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0) · [Upstream notice](licenses/video-vae/NOTICE). |
| LightVAE decoder | Shengshu Vidu S team adapted the Wan VAE and trained the pruned decoder. The Wan-derived portions retain their Apache-2.0 terms. The decoder weights are covered by the [Vidu S3 agreement](LICENSE). [Upstream notice](licenses/video-vae/NOTICE). |
| Audio VAE | Based on [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec). DAC-derived code is copyright Descript. Vidu S team modifications and independently trained weights are copyright the Shengshu Vidu S team. [DAC MIT license](licenses/audio-vae/LICENSE.DAC-MIT) · [Vidu S3 Audio VAE MIT license](licenses/audio-vae/LICENSE) · [Upstream notice](licenses/audio-vae/NOTICE). |
| wav2vec2-base-960h | Meta. [Upstream model card](https://huggingface.co/facebook/wav2vec2-base-960h) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| T5Gemma text encoder and tokenizer | Google. [Upstream model card](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://gemma.ai/resources/terms/) · [Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy). |

For redistribution of T5Gemma or a covered derivative, see the [Gemma distribution terms and required notice](https://gemma.ai/resources/terms/#31-distribution-and-redistribution), the [Gemma use restrictions](https://gemma.ai/resources/terms/#32-use-restrictions), and section V.4 of the [Vidu S3 agreement](LICENSE).

## SenseNova-Realita V1.0 (MiniMax H3) model components

Model weights are downloaded separately from [`locraftapp/h3-realtime`](https://huggingface.co/locraftapp/h3-realtime).

| Component | Source and terms |
| --- | --- |
| SenseNova-Realita V1.0 DiT | SenseTime (OpenSenseNova), built on MiniMax-H3. [Upstream code](https://github.com/OpenSenseNova/SenseNova-Realita) (Apache-2.0) · [Upstream weights](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) · [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| MiniMax-H3 base DiT, 36L Video VAE & Audio VAE | MiniMax (Nanonoble Pte. Ltd.). [Upstream model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| Sol-H3-VAE (24L non-causal decoder) | NVIDIA Efficient-Large-Model / Sana team. [Upstream repository](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) · Code under [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0); distilled weights under [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| FastH3 (8L streaming video decoder) | Distilled 8-layer H3 Video VAE decoder. Distilled weights governed by [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |
| Qwen3-VL-32B multimodal encoder & tokenizer | Alibaba Qwen Team. [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| Pi-H3 1.5 2-step DWD Adapter (optional benchmark/offline) | [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3). Subject to upstream Pi-H3 and [MiniMax H3 Community License Agreement](licenses/MINIMAX-H3-LICENSE). |

## Shared speech & upscaling components

| Component | Source and terms |
| --- | --- |
| NanoVSR | [NanoVSR](https://github.com/filippawlicki/nanovsr), MIT. See `licenses/NanoVSR-MIT.txt` in the Vidu S3 model bundle. |
| SenseVoice-Small-INT8 | [SenseVoice](https://github.com/FunAudioLLM/SenseVoice). See `asr/sensevoice-small-int8/LICENSE` in the model bundle. |
| MOSS-TTS-Nano and MOSS Audio Tokenizer Nano | OpenMOSS. See [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) and [MOSS Audio Tokenizer Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano). |
| Silero VAD | [Silero VAD](https://github.com/snakers4/silero-vad), MIT. |

## Bundled libraries

| Component | License and attribution |
| --- | --- |
| NVIDIA CUTLASS and CuTe | [Bundled license](engines/nvidia/vidu-s3/third_party/cutlass/LICENSE.txt). |
| FlashAttention | [Upstream notice](engines/nvidia/vidu-s3/third_party/flash-attn/UPSTREAM-NOTICE.md) · [License files and attributions](engines/nvidia/vidu-s3/third_party/flash-attn). |
| SageAttention kernels from ComfyKitchen | [Bundled notice](engines/nvidia/vidu-s3/third_party/sage-attention/NOTICE) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| nlohmann/json | [Bundled MIT license](engines/nvidia/vidu-s3/third_party/nlohmann/LICENSE.MIT). |

The native CLI invokes the system FFmpeg and FFprobe. The web bridge and frontend install their dependencies separately. See the [FFmpeg license information](https://ffmpeg.org/legal.html) and the license files shipped by each dependency.
