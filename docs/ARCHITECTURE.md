# Architecture

| Platform | GPU backend | Status |
| --- | --- | --- |
| Linux | NVIDIA CUDA | CLI and voice demo implemented, RTX 4090 verified |
| Windows | NVIDIA CUDA | Planned |
| Windows | AMD | Planned, GPU runtime selection and parity testing pending |
| macOS | Apple Silicon with MLX | Planned |

The root CMake project selects a platform and backend profile. Under Linux NVIDIA, LocAvatar ships two co-resident native engines that share the same vendored CUDA attention primitives (`third_party/cutlass`, `third_party/flash-attn`, `third_party/sage-attention`):
- `engines/nvidia/vidu-s3` — **Vidu S3 Avatar Mini** (`vidu_generate`, `vidu_validate`)
- `engines/nvidia/h3` — **SenseNova-Realita-V1.0 / H3** (`h3_stream_daemon`, `h3_generate`, `h3_decode`, `h3_media`, `h3_upscale`; see [H3_REALITA.md](H3_REALITA.md))

Both model bundles live outside the source tree and are addressed by explicit paths. Both engines expose the same `--live-worker` newline-delimited JSON + RGB24 + 48 kHz stereo PCM bridge protocol (`vidu_live.py --engine-type vidu-s3|h3`). Each future backend can map the same model component names to its supported tensor format and kernels.

```mermaid
flowchart LR
    Browser -->|Microphone and controls| Bridge[Voice and media bridge]
    Bridge --> VAD[Silero VAD]
    VAD --> ASR[SenseVoice-Small-INT8]
    ASR --> Dialogue[Built-in replies or Chat Completions]
    Dialogue --> TTS[MOSS-TTS-Nano]
    Bridge -->|JSON request and driving WAV| Worker[Vidu worker]
    Models[Model bundle] --> Worker
    Worker -->|RGB and PCM windows| Bridge
    Bridge -->|Timed audio and video| Browser
    CLI[Native CLI] --> Models
    CLI --> MP4
```

The native execution path encodes text, driving speech and portrait, computes Vidu backbone latents, then runs Refiner and LightVAE in successive windows. Refined video feeds Wan conditioning for continuity. Optional NanoVSR runs on the decoded frames. The CLI muxes audio and video through FFmpeg and verifies the container with FFprobe.

The live CLI protocol uses newline-delimited JSON requests and responses over stdin/stdout. Each `frames` event announces the following raw RGB24 and interleaved 48 kHz stereo PCM byte counts. A `done` event carries generation timing. Stderr goes to `native.log`. Video and audio share a 24 fps timeline. The bridge warms up a greeting, silent motion loop, and common replies. It can start a built-in reply on partial speech recognition, then releases that reply only after the final transcript confirms it. External dialogue requests use the final transcript. The backbone currently works across the whole reply before Refiner and NanoVSR begin emitting windows. End-to-end reply latency includes this work, weight transfers, ASR endpoint detection and playback buffering.

Windows NVIDIA can reuse CUDA kernels after porting the POSIX checkpoint mapping and process spawning, adapting DLL/CMake discovery, and testing managed-memory behavior under the Windows driver. Windows AMD and macOS MLX need their own device memory, quantized projection, attention, VAE and NanoVSR implementations. The worker protocol gives all three profiles a common integration point for browser and CLI acceptance checks.
