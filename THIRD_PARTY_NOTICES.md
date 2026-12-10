# Third-party notices

LocAvatar is based on Vidu S3. The [Vidu S3 Community Model License Agreement](LICENSE) includes the Acceptable Use Policy. Its attribution and a summary of LocAvatar's changes are in [NOTICE](NOTICE). The [original Vidu S3 notice](licenses/VIDU-S3-NOTICE) refers to paths in the upstream project.

## Model components

Model weights are downloaded as a separate [model bundle](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4). See the bundle's license files and the upstream terms for each component.

| Component | Source and terms |
| --- | --- |
| Vidu S3 Avatar Mini backbone and Refiner | Shengshu Vidu S team. [Vidu S3 Community Model License Agreement](LICENSE). |
| Wan2.2 video VAE encoder | Copyright 2024–2025 The Alibaba Wan Team Authors. [Upstream weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0) · [Upstream notice](licenses/video-vae/NOTICE). |
| LightVAE decoder | Shengshu Vidu S team adapted the Wan VAE and trained the pruned decoder. The Wan-derived portions retain their Apache-2.0 terms. The decoder weights are covered by the [Vidu S3 agreement](LICENSE). [Upstream notice](licenses/video-vae/NOTICE). |
| Audio VAE | Based on [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec). DAC-derived code is copyright Descript. Vidu S team modifications and independently trained weights are copyright the Shengshu Vidu S team. [DAC MIT license](licenses/audio-vae/LICENSE.DAC-MIT) · [Vidu S3 Audio VAE MIT license](licenses/audio-vae/LICENSE) · [Upstream notice](licenses/audio-vae/NOTICE). |
| wav2vec2-base-960h | Meta. [Upstream model card](https://huggingface.co/facebook/wav2vec2-base-960h) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| T5Gemma text encoder and tokenizer | Google. [Upstream model card](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://gemma.ai/resources/terms/) · [Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy). |
| NanoVSR | See the NanoVSR MIT license included in the model bundle at `licenses/NanoVSR-MIT.txt`. |
| SenseVoice-Small-INT8 | [SenseVoice](https://github.com/FunAudioLLM/SenseVoice). See the license in the model bundle at `asr/sensevoice-small-int8/LICENSE`. |
| MOSS-TTS-Nano and MOSS Audio Tokenizer Nano | OpenMOSS. See the upstream model cards and license terms for [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) and [MOSS Audio Tokenizer Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano). |
| Silero VAD | [Silero VAD](https://github.com/snakers4/silero-vad), MIT. |

For redistribution of T5Gemma or a covered derivative, see the [Gemma distribution terms and required notice](https://gemma.ai/resources/terms/#31-distribution-and-redistribution), the [Gemma use restrictions](https://gemma.ai/resources/terms/#32-use-restrictions), and section V.4 of the [Vidu S3 agreement](LICENSE).

## Bundled libraries

| Component | License and attribution |
| --- | --- |
| NVIDIA CUTLASS and CuTe | [Bundled license](engines/nvidia/vidu-s3/third_party/cutlass/LICENSE.txt). |
| FlashAttention | [Upstream notice](engines/nvidia/vidu-s3/third_party/flash-attn/UPSTREAM-NOTICE.md) · [License files and attributions](engines/nvidia/vidu-s3/third_party/flash-attn). |
| SageAttention kernels from ComfyKitchen | [Bundled notice](engines/nvidia/vidu-s3/third_party/sage-attention/NOTICE) · [Apache License 2.0](licenses/video-vae/LICENSE.Apache-2.0). |
| nlohmann/json | [Bundled MIT license](engines/nvidia/vidu-s3/third_party/nlohmann/LICENSE.MIT). |

The native CLI invokes the system FFmpeg and FFprobe. The web bridge and frontend install their dependencies separately. See the [FFmpeg license information](https://ffmpeg.org/legal.html) and the license files shipped by each dependency.
