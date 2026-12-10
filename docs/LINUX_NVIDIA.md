# Build and run on Linux with NVIDIA

Install CMake 3.25+, a CUDA-supported C++20 compiler, Rust with Cargo, OpenSSL development headers, FFmpeg with `libx264` and AAC, and FFprobe. On Ubuntu, install `build-essential libssl-dev ffmpeg` from the system packages. The optional Web demo also needs Python 3.10+ and Node.js 22+ with npm. Use 64 GB host RAM as the starting point for the live demo. The verified configuration has one RTX 4090 and approximately 62 GiB of usable host RAM.

| GPU | `CMAKE_CUDA_ARCHITECTURES` | Toolchain |
| --- | --- | --- |
| RTX 2080 Ti | `75` | Single-GPU offline (11 GB VRAM) or 4-GPU pipeline; verified with CUDA Toolkit 12.1 and LibTorch `cu126`/cuDNN 9 |
| RTX 4090 | `89` | Verified with CUDA Toolkit 12.1, PyTorch 2.8.0 `cu126` C++ libraries, cuDNN 8 for native convolution, and driver 560.35.03 |
| RTX 5090 | `120` | Use a driver supporting RTX 5090, CUDA Toolkit 12.8+, CUDA 12.8+ LibTorch with `sm_120` kernels, and matching cuDNN 9 |

Run from the project root. The following commands select a CUDA 12.8 profile for RTX 5090. The same toolchain profile can target an RTX 4090 by setting `cuda_arch=89`. On the RTX 5090, the PyTorch check must report `(12, 0)` and successfully allocate the CUDA tensor. See the [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) and [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/).

```bash
cuda_arch=120
cuda_root=/usr/local/cuda-12.8
work="$PWD/runs"
models="$PWD/models/avatar-mini-int4"
build="$PWD/build-sm$cuda_arch"
mkdir -p "$work"
venv="$PWD/.venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
nvidia-smi
"$venv/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.get_arch_list()); torch.empty(1, device="cuda")'
torch_root=$("$venv/bin/python" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cudnn_root="$torch_root/../nvidia/cudnn"

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build "$build" -j 4
```

A standalone CUDA-enabled LibTorch distribution can supply `LOCAVATAR_LIBTORCH_ROOT` instead. Point `LOCAVATAR_CUDNN_ROOT` to cuDNN headers and libraries if cuDNN is installed outside the system paths. Keep the virtual environment on a filesystem that supports symlinks. If `LD_LIBRARY_PATH` contains a different CUDA runtime, remove those entries or put the matching LibTorch CUDA runtime first. In an environment that resolves the GPU driver through the system linker, `env -u LD_LIBRARY_PATH ldd "$build/bin/vidu_generate"` shows the build's default library selection.

### Verified RTX 5090 runtime

The RTX 5090 throughput in the [benchmark guide](BENCHMARKS.md) and the voice demo were both run on this stack. The one virtual environment serves the build, the benchmarks and the bridge, so LibTorch and the bridge's runtime cannot drift apart.

| Component | Version |
| --- | --- |
| Driver | 595.84 |
| LibTorch / PyTorch | 2.8.0 `cu128` |
| cuDNN | 9.10.2 (from `nvidia-cudnn-cu12`) |
| `CMAKE_CUDA_ARCHITECTURES` | 120 |
| CMake / Ninja | 3.26.3 / 1.10.0 |
| Python | 3.10.13 |
| Node / npm | 26.14.0 / 11.21.3 |

The bridge resolves `aiohttp` 3.14.5, `aiortc` 1.15.0, `av` 17.1.0, `numpy` 2.2.6, `onnxruntime-gpu` 1.23.2, `sentencepiece` 0.2.1 and `PyYAML` 6.0.3 from the ranges in `apps/web/server/vidu_live_requirements.txt`. Install `onnxruntime-gpu`, not `onnxruntime`: the two packages provide the same module, so a CPU build already in the environment has to be uninstalled first or the CUDA provider is missing with no error other than the fallback. Run the CLI and the bridge with the LibTorch CUDA libraries ahead of anything else, and give OpenMP a thread count that matches the benchmark runs:

```bash
nv="$torch_root/../nvidia"
export LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

A host configured for a regional package mirror needs the index named explicitly, because several mirrors no longer carry these packages or have been retired outright. Pass `--index-url https://pypi.org/simple` to `pip install` and `--registry=https://registry.npmjs.org` to `npm ci` when the configured mirror resolves but serves nothing. Check the build output rather than the exit status: `npm run build` runs `tsc --noEmit && vite build`, and piping it into another command hides a missing `tsc` behind the pipeline's exit code. The build is finished when `apps/web/dist` contains `index.html` and an `assets` directory.

## Native CLI

Download the `avatar-mini-int4` bundle using the [model setup instructions](../README.md#1-download-models), or set `models` to an existing copy. Its `diffusion_models` contains the INT4 backbone and INT8 Refiner. `vae` contains separate Wan encoder, LightVAE decoder, and DAC artifacts. `text_encoders`, `audio_encoders`, and `upscale_models` provide T5Gemma, wav2vec, and the NanoVSR-644k weights. Keep the bundle and associated model metadata together. For model and demo asset terms, see [third-party notices](../THIRD_PARTY_NOTICES.md).

```bash
"$build/bin/vidu_validate" "$models" inspect
"$build/bin/vidu_generate" --model-root "$models" \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration \
  --avatar-size 288 480 --seed 42 --benchmark --cache-backbone-bf16 --cache-text-bf16 \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output "$work/avatar-288-x2.mp4"
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
  -of compact "$work/avatar-288-x2.mp4"
ffmpeg -v error -i "$work/avatar-288-x2.mp4" -f null -
```

Expect 576×960 at 24 fps, 120 frames, and 5.000 seconds of audio and video. The JSON beside the MP4 contains per-model load and inference timings. Use a fresh output path for each run. Omit `--nanovsr` and `--upscale` for base output. Pass `--upscale 4` with the same weights for native 4× output. `--inference-only` writes timing JSON and skips MP4 production.

### Single RTX 2080 Ti (11 GB, offline)

When built with `-DCMAKE_CUDA_ARCHITECTURES=75`, a single 11 GB RTX 2080 Ti can run offline (non-realtime) generation up to **384×640** base resolution, and attach **NanoVSR 2×** to emit **768×1280** (`416×704` and `480×800` OOM in the INT4 backbone activations on 11 GB VRAM). The 16.7 GB INT8 Refiner automatically uses CUDA Unified Memory (`CudaWeightSet`) on `< 20 GB` GPUs so weights page from host RAM without OOM, while the INT4 backbone fits directly in VRAM.

```bash
CUDA_VISIBLE_DEVICES=0 "$build/bin/vidu_generate" --model-root "$models" \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 1 --exact-duration \
  --fast-math --no-pipeline --avatar-size 384 640 --seed 42 \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output "$work/avatar-1gpu-384-x2.mp4"
```

Use `--no-pipeline` (or `CUDA_VISIBLE_DEVICES=0`, which disables the 4-GPU pipeline automatically) and `--fast-math` on `sm_75`. Expect ~5.4 minutes per 1-second clip (24 frames) for the Refiner unified-memory pass at `384×640`, plus first-pass cuDNN convolution search on NanoVSR.

### Multi-GPU configuration (`multigpu` branch)

The `multigpu` branch supports two multi-GPU execution modes. Both are architecture-agnostic at the scheduling layer (build with the target `CMAKE_CUDA_ARCHITECTURES`: `75` for RTX 2080 Ti, `86` for RTX 3090, `89` for RTX 4090, `120` for RTX 5090), though only **4× RTX 2080 Ti** has been benchmarked on hardware so far; 3090 / 4090 / 5090 multi-GPU setups are supported in code and pending hardware verification.

| Mode | Supported GPU counts | Auto-enabled when | Notes |
| --- | --- | --- | --- |
| **4-GPU concurrent pipeline** (`--pipeline`) | **4** (fixed to GPUs `0,1,2,3`; errors if `< 4` GPUs) | `count >= 4` and GPU 0 VRAM `< 20 GiB` | GPU `0,1` run Backbone; GPU `2,3` run Refiner (`2` also runs VAE, `3` also runs NanoVSR). On 8-GPU hosts, `--pipeline` uses GPUs `0..3` only; run a second process with `CUDA_VISIBLE_DEVICES=4,5,6,7` for data parallelism. |
| **Layer-sharded sequential** (`--no-pipeline` or `< 4` GPUs) | **2, 3, 4, 8** (any `N` GPUs) | `count` is `2` or `3` and GPU 0 VRAM `< 20 GiB` | Evenly shards Backbone (28 layers) and Refiner (24 layers) across `LOCAVATAR_BACKBONE_DEVICES` / `LOCAVATAR_REFINER_DEVICES`, running Backbone then Refiner sequentially. |

- **4× RTX 2080 Ti (auto-selects 4-GPU pipeline, or pass `--pipeline` explicitly)**:

```bash
"$build/bin/vidu_generate" --model-root "$models" \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration \
  --fast-math --pipeline --avatar-size 288 480 --seed 42 --benchmark \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output "$work/avatar-4gpu-288-x2.mp4"
```

- **2, 3, or 8 GPUs (layer-sharded sequential mode)**: omit `--pipeline` (or pass `--no-pipeline`) and list the device IDs explicitly when running on ≥ 24 GB cards (RTX 3090 / 4090 / 5090), because cards with `>= 20 GiB` VRAM default to single-GPU `0` unless overridden:

```bash
# Example: 2 GPUs (e.g. 2x 2080 Ti or 2x 3090/4090/5090)
LOCAVATAR_BACKBONE_DEVICES=0,1 LOCAVATAR_REFINER_DEVICES=0,1 \
  "$build/bin/vidu_generate" --model-root "$models" --no-pipeline \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration \
  --avatar-size 384 640 --seed 42 \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output "$work/avatar-2gpu.mp4"

# Example: 8 GPUs (sharded sequential; for 4-GPU concurrent pipeline on ≥24 GB cards, pass --pipeline)
LOCAVATAR_BACKBONE_DEVICES=0,1,2,3,4,5,6,7 LOCAVATAR_REFINER_DEVICES=0,1,2,3,4,5,6,7 \
  "$build/bin/vidu_generate" --model-root "$models" --no-pipeline ...
```

On RTX 3090 / 4090 / 5090 (`sm_80+`), drop `--fast-math` and add `--cache-backbone-bf16` (or `--cache-backbone-mxfp8` on Blackwell). Note that `--pipeline` currently opens the Refiner with default packed INT8 weights (`--cache-refiner-bf16` / `--cache-refiner-mxfp8` are wired on the sequential `refine()` path only).

## Voice demo

The unified model bundle includes SenseVoice-Small-INT8 for Mandarin and English ASR in `asr/sensevoice-small-int8`, MOSS-TTS-Nano in `tts/moss-tts-nano-onnx`, and Silero VAD in `vad/silero_vad.onnx`. The bridge locates all three relative to the bundle. SenseVoice uses ONNX Runtime's CPU provider.

```bash
"$venv/bin/python" -m pip install -r apps/web/server/vidu_live_requirements.txt
(cd apps/web && npm ci && npm run build)
```

Speech synthesis is [MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) in its ONNX export, using the CUDA provider. The folder holds the three TTS graphs, the audio-tokenizer decoder, the SentencePiece tokenizer and `browser_poc_manifest.json`, whose `builtin_voices` carry each voice as reference audio codes rather than a speaker id. The model emits 48 kHz stereo at 3840 samples a frame, which is already the driving track's format, so the bridge only scales to 16-bit and interleaves. On an RTX 5090 it synthesizes at about 4.5× real time once warm. The very first CUDA call after a driver or package change can take over a minute while PTX is JIT-compiled into `~/.nv/ComputeCache`; later runs load in about a second.

The MIT-licensed [Silero VAD](https://github.com/snakers4/silero-vad) model detects speech and ends a turn after 0.4 seconds of silence. Without `silero_vad.onnx` the bridge logs a warning, falls back to an energy threshold and waits 0.55 seconds.

Start the bridge after the CLI exits so the persistent worker has the GPU to itself.

```bash
ENGINE="$build/bin/vidu_generate" MODELS="$models" VENV="$venv" WORK="$work/web" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894
```

`run-demo.sh` adds the virtual environment's `nvidia/*/lib` directories to `LD_LIBRARY_PATH` so the LibTorch and ONNX Runtime CUDA providers can load their shared libraries. Set `ASR`, `MOSS`, or `VAD` to use speech assets outside the model bundle.

Open `http://localhost:8894` on the host. Wait for warmup, choose a language, click **开始对话**, and grant the microphone permission. Lola introduces herself after connecting. Ask “现在几点？” to exercise on-demand synthesis and video generation. The server can host one active conversation. `--language zh` or `--language en` reduces warmup to one language.

### Portrait and avatar size

**数字人形象** takes an image upload and a short side. The upload is scaled so its short side lands exactly on the chosen value and its long side is put on the 32-pixel grid, which is what the engine's patch size requires. **居中裁剪** rounds the long side down and centre-crops; **镜像模糊** rounds it up and fills the margin by reflecting the picture outward and blurring only the filler, so a portrait is never stretched. The sizes ending in `×2` generate at the short side and upscale with NanoVSR, which has only integer scales; the rest stream the generated size. Whatever the aspect ratio, the result is clamped to the backbone's 4096-token latent grid (`width × height ≤ 1,048,576`), so an extreme panorama comes back less wide than the ratio asks.

Applying a portrait or a size restarts the worker, because the idle loop, introductions, quick replies and acknowledgements are all frames at the old geometry. The page returns to the loading phases while they are regenerated. The voice picker in **Dialogue** keeps the worker and idle loop running while the bridge regenerates the introductions and refreshes the speech caches.

### Voice cloning

Click **Clone Voice** next to the **Voice** picker to upload an audio file or record from your microphone (1–15 s; longer clips are automatically trimmed to the first 15 s via `ffmpeg`). The bridge encodes the reference waveform with `moss_audio_tokenizer_encode.onnx` into RVQ prompt codes (`POST /api/avatar-live/voice/clone`), lets you synthesize and play back test text (`POST /api/avatar-live/voice/preview`), and then saves the named voice under `$WORK/voices/*.json` (`POST /api/avatar-live/voice/save`) so it remains available across restarts.

To clone or load a voice from the CLI:

```bash
"$venv/bin/python" apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --clone reference.wav --name "My Voice" \
  --save-voice "$work/web/voices/my-voice.json" \
  --text "Hello, this is my cloned voice." \
  --output cloned_test.wav

"$venv/bin/python" apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --voice-file "$work/web/voices/my-voice.json" \
  --text "Testing the saved cloned voice." \
  --output cloned_again.wav
```

Warmup first renders a crossfaded idle loop from three seeds and the introduction. Common replies and short acknowledgements such as “嗯，我想想。” are rendered in the background. Common replies play immediately. When a reply has to be generated, the acknowledgement plays at once and covers part of the wait. Clip boundaries crossfade over five frames. A new utterance cancels an outdated render at the worker's next half-second chunk. The worker accepts `{"cancel": id}` on stdin for this.

A remote browser needs HTTPS for microphone access. Set `--allowed-origin` to the public HTTPS origin and forward WebSocket upgrades at `/api/avatar-live/stream`. The direct local path uses WebRTC. The HTTPS reverse-proxy path carries microphone PCM and fragmented media over the WebSocket. Put authentication on that proxy if exposing the demo to untrusted clients.

The flag does more than admit the origin. The status response reports the allowed origins, and a page whose own origin appears there switches to the WebSocket transport. Without it the page falls back to WebRTC, which needs UDP that an HTTP proxy does not carry, so naming the origin is what selects the transport that works.

A proxy terminating TLS is the usual reason the page loads but **开始对话** fails with `Avatar origin is not allowed`. The browser sends `https://host:port` while the bridge, behind the proxy, sees `http` and compares against its own scheme, so host and port match and only the scheme differs. The rejected origin is logged at warning level; name it verbatim, including the port:

```bash
--allowed-origin https://proxy.example.com:29136
```

A conversation takes its replies from the first source that is configured: the **实时 LLM 接口** form on the page, then `LOCAVATAR_LLM_*` in `.env`, and otherwise the built-in replies. Copy `.env.example` to `.env` in the project root to set a provider for every conversation. An endpoint named there is trusted, so it may use plain HTTP and a private address. `--env` selects another file.

```bash
cp .env.example .env
$EDITOR .env
```

The **实时 LLM 接口** form accepts a Chat Completions URL, model ID, and optional key, and overrides `.env` for that page. **测试接口** sends a short test prompt. Public providers use HTTPS. Use `--allowed-llm-origin` to allow a specific trusted private endpoint for the form. When configured, the provider receives the transcript and recent dialogue turns. The bridge streams the response and stops at the first complete sentence. It sends the request during the trailing pause before the endpoint, and reuses that answer when the final transcript matches.

Replies are spoken as they arrive, so the request asks the provider to skip reasoning. Models that reason anyway spend the short reply budget on a chain of thought and return it as the answer. The bridge sends the switches those providers accept, retries without them on HTTP 400, and drops a `<think>` block or a leading aside such as `（用户在问时间……）` before speaking.
