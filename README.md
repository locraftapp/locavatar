# LocAvatar

Real-time local AI avatars, powered by Vidu S3. Runs on your device.

LocAvatar packages the Vidu S3 Avatar Mini native generator, native NanoVSR, and a browser voice demo. The implemented platform is Linux with NVIDIA CUDA. RTX 4090 is the verified GPU. RTX 5090 setup and acceptance checks are included in [Linux setup](docs/LINUX_NVIDIA.md). [Architecture](docs/ARCHITECTURE.md) covers the Windows and macOS backend plans.

| Path | Purpose |
| --- | --- |
| `engines/nvidia/vidu-s3` | C++20/CUDA inference, model bundle loader, media I/O, Rust tokenizer |
| `apps/web` | Browser UI and optional Python voice and WebRTC bridge |
| `assets/demo` | Vidu S3 portrait, driving audio, and prompt timeline for smoke tests |
| `platforms/linux` | Linux NVIDIA build profile |

The native CLI runs with CUDA-enabled LibTorch and FFmpeg/FFprobe. The Web demo also uses Python, Vosk for speech recognition, and MOSS-TTS-Nano on onnxruntime's CUDA provider for speech synthesis. An optional Chat Completions endpoint supplies dialogue text. The default demo uses built-in replies and runs locally.

The demo page takes a portrait upload and an avatar short side from 288 to 768, fits the image to the engine's 32-pixel grid by centre crop or a mirrored, blurred margin, and restarts the generator at the new geometry. Dialogue endpoint and speech voice live in its settings panel.

Follow [Linux setup](docs/LINUX_NVIDIA.md) for the build, a five-second CLI generation, and the Web demo. The [benchmark guide](docs/BENCHMARKS.md) records RTX 4090 performance and gives the repeatable RTX 5090 procedure.
