# Build and run on Linux with NVIDIA

Install CMake 3.25+, a CUDA-supported C++20 compiler, Rust with Cargo, OpenSSL development headers, FFmpeg with `libx264` and AAC, and FFprobe. On Ubuntu, install `build-essential libssl-dev ffmpeg` from the system packages. The optional Web demo also needs Python 3.10+ and Node.js 22+ with npm. Use 64 GB host RAM as the starting point for the live demo. The verified configuration has one RTX 4090 and approximately 62 GiB of usable host RAM.

| GPU | `CMAKE_CUDA_ARCHITECTURES` | Toolchain |
| --- | --- | --- |
| RTX 4090 | `89` | Verified with CUDA Toolkit 12.1, PyTorch 2.8.0 `cu126` C++ libraries, cuDNN 8 for native convolution, and driver 560.35.03 |
| RTX 5090 | `120` | Use a driver supporting RTX 5090, CUDA Toolkit 12.8+, CUDA 12.8+ LibTorch with `sm_120` kernels, and matching cuDNN 9 |

Run from the project root. The following commands select a CUDA 12.8 profile for RTX 5090. The same toolchain profile can target an RTX 4090 by setting `cuda_arch=89`. On the RTX 5090, the PyTorch check must report `(12, 0)` and successfully allocate the CUDA tensor. See the [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) and [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/).

```bash
cuda_arch=120
cuda_root=/usr/local/cuda-12.8
work=/mnt/WujieAITeam/private/zgp/locraft/locavatar
models=/mnt/WujieAITeam/private/zgp/locraft/locraft-models/avatar-mini-int4
speech=/mnt/WujieAITeam/private/zgp/locraft/locraft-models/vidu-live-speech
build="$work/build-sm$cuda_arch"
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

The bridge resolves `aiohttp` 3.14.5, `aiortc` 1.15.0, `av` 17.1.0, `numpy` 2.2.6, `onnxruntime-gpu` 1.23.2, `sentencepiece` 0.2.1, `PyYAML` 6.0.3 and `vosk` 0.3.45 from the ranges in `apps/web/server/vidu_live_requirements.txt`. Install `onnxruntime-gpu`, not `onnxruntime`: the two packages provide the same module, so a CPU build already in the environment has to be uninstalled first or the CUDA provider is missing with no error other than the fallback. Run the CLI and the bridge with the LibTorch CUDA libraries ahead of anything else, and give OpenMP a thread count that matches the benchmark runs:

```bash
nv="$venv/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

A host configured for a regional package mirror needs the index named explicitly, because several mirrors no longer carry these packages or have been retired outright. Pass `--index-url https://pypi.org/simple` to `pip install` and `--registry=https://registry.npmjs.org` to `npm ci` when the configured mirror resolves but serves nothing. Check the build output rather than the exit status: `npm run build` runs `tsc --noEmit && vite build`, and piping it into another command hides a missing `tsc` behind the pipeline's exit code. The build is finished when `apps/web/dist` contains `index.html` and an `assets` directory.

## Native CLI

The existing `avatar-mini-int4` bundle can be used in place. Its `diffusion_models` contains the INT4 backbone and INT8 Refiner. `vae` contains separate Wan encoder, LightVAE decoder, and DAC artifacts. `text_encoders`, `audio_encoders`, and `upscale_models` provide T5Gemma, wav2vec, and the NanoVSR-644k weights. Keep the bundle and associated model metadata together. For model and demo asset terms, see [third-party notices](../assets/demo/THIRD_PARTY_NOTICES.md).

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

## Voice demo

Use the existing speech asset folder or populate an empty one with the following commands.

```bash
"$venv/bin/python" -m pip install -r apps/web/server/vidu_live_requirements.txt
(cd apps/web && npm ci && npm run build)
mkdir -p "$speech"
for model in vosk-model-small-cn-0.22 vosk-model-small-en-us-0.15; do
  curl -fL "https://alphacephei.com/vosk/models/$model.zip" -o "$speech/$model.zip"
  unzip -q "$speech/$model.zip" -d "$speech"
done
curl -fL https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx \
  -o "$speech/silero_vad.onnx"
```

Speech synthesis is [MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) in its ONNX export, passed to the bridge with `--moss`. The folder holds the three TTS graphs, the audio-tokenizer decoder, the SentencePiece tokenizer and `browser_poc_manifest.json`, whose `builtin_voices` carry each voice as reference audio codes rather than a speaker id. The model emits 48 kHz stereo at 3840 samples a frame, which is already the driving track's format, so the bridge only scales to 16-bit and interleaves. On an RTX 5090 it synthesizes at about 4.5× real time once warm. The very first CUDA call after a driver or package change can take over a minute while PTX is JIT-compiled into `~/.nv/ComputeCache`; later runs load in about a second.

The MIT-licensed [Silero VAD](https://github.com/snakers4/silero-vad) model detects speech and ends a turn after 0.4 seconds of silence. Without `silero_vad.onnx` the bridge logs a warning, falls back to an energy threshold and waits 0.55 seconds.

Start the bridge after the CLI exits so the persistent worker has the GPU to itself.

```bash
apps/web/run-demo.sh --host 0.0.0.0 --port 8894
```

`run-demo.sh` fills in the engine, model, speech, MOSS and work paths (each overridable through the environment variable named in the script) and, importantly, puts **every** `nvidia/*/lib` directory of the toolchain venv on `LD_LIBRARY_PATH`. LibTorch needs only cudnn, nvrtc and nvjitlink, but onnxruntime's CUDA provider also loads cufft, curand, cusparse and cublas; with those missing it logs one line about `libcufft.so.11` and silently runs the TTS on the CPU. The equivalent call by hand is:

```bash
"$venv/bin/python" apps/web/server/vidu_live.py \
  --host 0.0.0.0 --port 8894 --engine "$build/bin/vidu_generate" \
  --models "$models" --image assets/demo/avatar_example_image.png \
  --speech "$speech" --moss "$moss" --work "$work/web"
```

Open `http://localhost:8894` on the host. Wait for warmup, choose a language, click **开始对话**, and grant the microphone permission. Lola introduces herself after connecting. Ask “现在几点？” to exercise on-demand synthesis and video generation. The server can host one active conversation. `--language zh` or `--language en` reduces warmup to one language.

### Portrait and avatar size

**数字人形象** takes an image upload and a short side. The upload is scaled so its short side lands exactly on the chosen value and its long side is put on the 32-pixel grid, which is what the engine's patch size requires. **居中裁剪** rounds the long side down and centre-crops; **镜像模糊** rounds it up and fills the margin by reflecting the picture outward and blurring only the filler, so a portrait is never stretched. The sizes ending in `×2` generate at the short side and upscale with NanoVSR, which has only integer scales; the rest stream the generated size. Whatever the aspect ratio, the result is clamped to the backbone's 4096-token latent grid (`width × height ≤ 1,048,576`), so an extreme panorama comes back less wide than the ratio asks.

Applying a portrait or a size restarts the worker, because the idle loop, introductions, quick replies and acknowledgements are all frames at the old geometry. The page returns to the loading phases while they are regenerated. The voice picker in **设置** restarts the same way, since those clips also carry the old voice.

Warmup renders a crossfaded idle loop from three seeds, the introduction, common replies and short acknowledgements such as “嗯，我想想。”. Common replies play immediately. When a reply has to be generated, the acknowledgement plays at once and covers part of the wait. Clip boundaries crossfade over five frames. A new utterance cancels an outdated render at the worker's next half-second chunk. The worker accepts `{"cancel": id}` on stdin for this.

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
