# Architecture

| Platform | GPU backend | Status |
| --- | --- | --- |
| Linux | NVIDIA CUDA | CLI, Web Demo, and multi-GPU implemented (Vidu-S3, Realita H3, WearAct-480p, Loxi-Edit) |
| Windows | NVIDIA CUDA | Desktop App (Tauri 2) and native CUDA engines supported |
| Windows | AMD ROCm/HIP | Desktop App (Tauri 2) and native HIP engines supported (`amd` branch) |
| macOS | Apple Silicon with MLX | Desktop App (Tauri 2) and pure-MLX engines (`engines/mlx/` — Vidu-S3, Realita H3, WearAct-480p, Loxi-Edit), Apple M5 Pro verified |

The root CMake project selects a platform and backend profile. Under Linux NVIDIA, LocAvatar ships native CUDA engines (`engines/nvidia/vidu-s3`, `engines/nvidia/h3`, `engines/nvidia/wearact`, `engines/nvidia/loxi-edit`). Under macOS Apple Silicon, LocAvatar ships pure-MLX engines (`engines/mlx/vidu_s3`, `engines/mlx/h3`, `engines/mlx/wearact`, `engines/mlx/loxi_edit`; see [MACOS_MLX.md](MACOS_MLX.md)).

All model bundles live outside the source tree and are addressed by explicit paths. Both avatar engines expose the same `--live-worker` newline-delimited JSON + RGB24 + 48 kHz stereo PCM bridge protocol, and WearAct / Loxi-Edit expose unified CLI flags consumed by both the Web Demo and the Tauri 2 Desktop App.

```mermaid
flowchart LR
    Browser -->|Microphone and controls| Bridge[Voice and media bridge]
    Bridge --> VAD[Silero VAD]
    VAD --> ASR[SenseVoice-Small-INT8]
    ASR --> Dialogue[Built-in replies or Chat Completions]
    Dialogue --> TTS[MOSS-TTS-Nano]
    Bridge -->|JSON request and driving WAV| Worker[Vidu / H3 worker]
    Models[Model bundle] --> Worker
    Worker -->|RGB and PCM windows| Bridge
    Bridge -->|Timed audio and video| Browser
    CLI[Native CLI] --> Models
    CLI --> MP4
```

The native execution path encodes text, driving speech and portrait, computes Vidu backbone latents, then runs Refiner and LightVAE in successive windows. Refined video feeds Wan conditioning for continuity. Optional NanoVSR runs on the decoded frames. The CLI muxes audio and video through FFmpeg and verifies the container with FFprobe.

The live CLI protocol uses newline-delimited JSON requests and responses over stdin/stdout. Each `frames` event announces the following raw RGB24 and interleaved 48 kHz stereo PCM byte counts. A `done` event carries generation timing. Stderr goes to `native.log`. Video and audio share a 24 fps timeline. The bridge warms up a greeting, silent motion loop, and common replies. It can start a built-in reply on partial speech recognition, then releases that reply only after the final transcript confirms it. External dialogue requests use the final transcript. The backbone currently works across the whole reply before Refiner and NanoVSR begin emitting windows. End-to-end reply latency includes this work, weight transfers, ASR endpoint detection and playback buffering.

Windows NVIDIA, Windows AMD, and macOS MLX share the same Tauri 2 + React desktop UI (`apps/desktop`) and the same engine CLI/worker protocols, allowing all four core models (Vidu-S3, Realita H3, WearAct-480p, Loxi-Edit) to run natively on each platform.
