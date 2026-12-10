# Performance

All throughput rows use the Vidu S3 sample portrait, audio and prompt timeline, seed 42, 120 delivery frames at 24 fps, and five seconds of driving audio. The prompt switches at 3.0 seconds. Warm inference is the sum of timed second passes while each stage still has its weights loaded. Cold model load, MP4 encode and probe, and WebRTC latency use their own timers.

## RTX 4090

The historical comparison uses the same Avatar Mini weights with GPU text and audio conditioning. The reference is Vidu S3's Python path with PyTorch 2.8.0 `cu126` and BF16 SDPA, plus the INT4 bundle loader and timing instrumentation from reference revision `30c569b`. The aligned native release measurements were collected before the standalone extraction.

| Output | Native warm | Vidu S3 Python warm | Native weight load | Native mux and probe | FFmpeg SSIM | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384×640 | 10.47 s | 10.14 s | 76.95 s | 2.65 s | 0.9852 | 42.83 dB |
| 480×800 | 14.65 s | 14.21 s | 85.63 s | 3.08 s | 0.9837 | 42.35 dB |
| 768×1280 | 41.14 s | 39.73 s | 76.53 s | 6.66 s | 0.9857 | 43.70 dB |

The aligned runs passed full decode and matched the reference audio after decoding to PCM. SSIM and PSNR measure frame similarity. A dedicated lip-sync score and additional driving inputs are pending. The table captures the historical aligned profile. It can serve as a baseline when comparing the current CLI against the reference with the commands below.

| Optimized 288×480 input | Output | Native warm | Throughput |
| --- | --- | ---: | ---: |
| Published base run | 288×480 | 4.98 s | 24.10 fps |
| Published NanoVSR 2× run | 576×960 | 5.69 s | 21.10 fps |
| Published NanoVSR 4× run | 1152×1920 | 5.71 s | 21.01 fps |
| Standalone NanoVSR 2× smoke test | 576×960 | 5.54 s | 21.66 fps |

The 384×640 optimization work was then measured here at the size the live bridge uses, a 288×480 base with NanoVSR 2×. MXFP8 needs Blackwell, so `--cache-backbone-mxfp8` and `--cache-refiner-mxfp8` abort on this card and the remaining gain comes from the channels-last VAE, NanoVSR strip tiling and the fused kernels.

| Configuration on the 288×480 base | Warm | Throughput |
| --- | ---: | ---: |
| Before the optimization work | 5.69 s | 21.10 fps |
| After it, BF16 projection cache | 4.92 s | 24.39 fps |
| The same plus `--sage-attention all` | 4.87 s | 24.66 fps |
| The same plus `--cache-refiner-bf16` | 5.05 s | 23.77 fps |

That is 1.16× here against 2.37× on the RTX 5090, where MXFP8 carries most of the difference. SageAttention and a BF16 Refiner cache land within run-to-run noise on this card, so the bridge keeps `--cache-backbone-bf16` alone. Warm time splits 2.13 s backbone, 1.78 s Refiner, 0.39 s NanoVSR and 0.24 s LightVAE decode, and 24.39 fps clears the 24 fps delivery rate for the first time.

Standalone CLI verification used the system FFmpeg and took 94.62 s total with `--benchmark`. It spent 72.90 s in model load calls and 6.95 s in MP4 mux and probe. The warm stages took 0.18 s for text, 0.09 s for audio, 0.02 s for initial portrait conditioning, 2.06 s for backbone, 2.50 s for Refiner and decode with feedback, and 0.70 s for NanoVSR. `--benchmark` runs stages twice, so the command wall time includes both passes. The emitted MP4 passed full decode at 576×960, 120 frames, 24 fps, and 5.000 s of 48 kHz audio.

In an earlier Chromium WebRTC test with the previous speech recognizer, the worker generated a 96-frame reply to “Who are you?” with live audio and video tracks. The first window arrived in 4.31 s and generation took 7.48 s. The interval from the last detected speech to scheduled server playout was 7.16 s. Playback began with 49 frames generated and held zero frames waiting for later windows. These values are from one synthetic microphone fixture and give a reproducible interaction scenario with the bundled portrait.

### Conversation latency

The live bridge was then measured over its WebSocket path with a synthetic microphone that speaks pre-rendered Mandarin into the session. The interval runs from the last detected speech to scheduled server playout. A reply the warmup already rendered plays from memory. Otherwise a pre-rendered acknowledgement answers first while the reply generates, and playback starts on the first media window rather than waiting for half the reply.

| Reply | First reaction | Reply audio | Frames buffered at start | Held frames |
| --- | ---: | ---: | ---: | ---: |
| Pre-rendered | 0.69 s | 0.69 s | 84 of 84 | 0 |
| Generated | 0.81 s | 4.83 s | 13 of 60 | 0 |

Generated replies spent 3.1–3.9 s in the worker's first window. Later windows arrived every 0.36–0.41 s against a 0.5 s media window, so generation outpaced playback once it began. Interrupting a reply mid-render cancelled it within 1 s and restored the backbone weights in 1.25 s.

After the optimization work the later windows arrive every 0.32–0.42 s and a 72-frame reply renders in 5.54 s instead of 5.99 s. The first window is unchanged at around 3.5 s: it waits for the backbone to run the whole clip and for the Refiner weights to reach the GPU, neither of which the kernel work addresses. Shortening it wants the two weight sets resident at once, which does not fit in 24 GB. With a hosted reasoning model answering in 5–8 s, the provider now costs more than the picture does.

## RTX 5090

Measure on a machine set up with the [RTX 5090 build profile](LINUX_NVIDIA.md). Capture the CUDA toolkit, driver, LibTorch and cuDNN versions with each result. Use the same checkpoint bundle, precision settings, sample files, seed, and FFmpeg binary for both engines. Run the applications serially on an otherwise idle GPU. Save the JSON for each output and record at least three runs per size to report a median.

The rows below are from driver 595.84, LibTorch 2.8.0 `cu128`, cuDNN 9.10.2, `sm_120` Release build, with the INT4 Avatar Mini bundle. The output is 768×1280 from a 384×640 base with NanoVSR 2×, 120 frames at 24 fps.

| Configuration | Warm | Throughput | Reproducible |
| --- | ---: | ---: | --- |
| Baseline, BF16 projection cache | 6.99 s | 17.17 fps | byte-identical |
| MXFP8 caches, SageAttention, fused kernels | 2.95 s | 40.66 fps | SSIM to 5 decimals |
| The same with `VIDU_FAST_CUDNN=1` | 2.85 s | 42.19 fps | no |

The optimized row is 2.37× the baseline and 1.69× real time. It spends 33.4% of warm time in the Refiner, 31.1% in the backbone, 16.5% in NanoVSR and 10.2% in LightVAE decode. The Refiner and backbone are dominated by kernel launch overhead rather than arithmetic, so further gains there want graph capture rather than more kernel fusion.

`VIDU_FAST_CUDNN` enables cuDNN benchmark mode and TF32 for cuDNN and cuBLAS. Benchmark mode selects convolution algorithms by timing them at run time, so the same seed stops producing the same video: three runs of one configuration spread 0.874 to 0.881 SSIM against the reference. That spread is wider than the difference between successive optimization steps, which makes it unusable for quality comparison. It is off by default and costs 3.7% throughput. TF32 on its own does not measurably affect output.

Set `project`, `build` and `models` as in [Linux setup](LINUX_NVIDIA.md), then reproduce the optimized row with:

```bash
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image "$project/assets/demo/avatar_example_image.png" \
  --audio "$project/assets/demo/avatar_example_audio.wav" \
  --prompt-file "$project/assets/demo/avatar_example_prompt.json" \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
  --cache-backbone-mxfp8 --cache-refiner-mxfp8 --cache-text-bf16 --sage-attention all \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output "$run/384x640_2x.mp4"
```

For the baseline row, swap the two MXFP8 flags for `--cache-backbone-bf16`, keep `--cache-text-bf16`, and drop `--sage-attention`. Read `warm_generation_fps` from the emitted JSON, and compare frames with `ffmpeg -i candidate.mp4 -i reference.mp4 -lavfi ssim -f null -`.

### Throughput by avatar size

The same optimized configuration across base sizes on the 0.6 aspect the sample portrait uses. Both dimensions must be multiples of 32, so 512 and 640 take the nearest legal height rather than an exact 0.6. Real time is 24 fps.

| Base | Generation only | Real time | With NanoVSR 2× | Output | Real time |
| --- | ---: | ---: | ---: | --- | ---: |
| 384×640 | — | — | 40.66 fps | 768×1280 | 1.69× |
| 480×800 | 33.09 fps | 1.38× | 26.99 fps | 960×1600 | 1.12× |
| 512×864 | 27.47 fps | 1.14× | 22.90 fps | 1024×1728 | 0.95× |
| 640×1056 | 17.66 fps | 0.74× | 14.67 fps | 1280×2112 | 0.61× |
| 768×1280 | 11.45 fps | 0.48× | 9.68 fps | 1536×2560 | 0.40× |

Real time holds to a 512 short side without upscaling and to 480 with it. Cost grows slightly faster than pixel count because attention is quadratic in tokens: 768×1280 has 4.0× the pixels of 384×640 and takes 4.3× the warm time. NanoVSR itself scales with output pixels and stays a small share, from 0.82 s at a 480 base to 1.92 s at 768.

The backbone caps the latent grid at 4096 tokens. At 16× downsampling, 768×1280 occupies 3840 of them, which is why it is the largest size listed.

NanoVSR runs at 2× or 4× only. It is a ×4 network built from two pixel-shuffle stages, and 2× folds a halving resample into the final convolution's weights, which works because the factor is an integer. A fractional scale cannot fold that way and would need a separate resample pass over the ×4 output, costing more than 2× rather than less. A size between two of the rows above belongs to the base size, not the upscale factor.

## RTX 2080 Ti

### Single GPU (offline)

Single-GPU offline runs (`CUDA_VISIBLE_DEVICES=0`, `--duration 1 --exact-duration --fast-math`, 24 frames, `sm_75` Release build) fit the INT4 backbone directly in 11 GB VRAM and page the 16.7 GB INT8 Refiner via CUDA Unified Memory (`CudaWeightSet`).

| Base | NanoVSR | Output | Backbone | Refiner | LightVAE decode | NanoVSR | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 288×480 | none | 288×480 | 1.71 s | 181.41 s | 0.46 s | — | passed |
| 384×640 | 2× | 768×1280 | 2.73 s | 323.74 s | 0.54 s | 62.63 s (1st pass) | passed |
| 416×704 | 2× | 832×1408 | OOM | — | — | — | backbone OOM (`shape=[32,2641,128]`) |
| 480×800 | 2× | 960×1600 | OOM | — | — | — | backbone OOM (`shape=[1125,21760]`) |

**384×640** with **NanoVSR 2×** (`768×1280`) is the maximum 32-aligned portrait size verified on a single 11 GB RTX 2080 Ti without offloading the backbone.

### 4× RTX 2080 Ti (`--pipeline`)

With 4× RTX 2080 Ti (`288×480` base + NanoVSR `2×` → `576×960`, 5 s / 120 frames at 24 fps, `--fast-math --pipeline --benchmark`):

| Configuration | `pipeline_4gpu` warm | Total warm (incl. conditioning) | Throughput |
| --- | ---: | ---: | ---: |
| 4-GPU layer-sharded sequential baseline (`--no-pipeline`) | — | 25.56 s | 4.69 fps |
| 4-GPU concurrent pipeline baseline | 8.28 s | 9.18 s | 13.07 fps |
| + SM75 swizzled W8A8 GEMM, channels-last FP16 VAE, GPU NanoVSR handoff, overlapped `LatentUpscaler` | **6.52 s** | **7.42 s** | **16.17 fps** |

In the latest `16.17 fps` run (`pipeline_4gpu` first pass `7.91 s`, warm `6.52 s`), warm stage times split into `0.62 s` text conditioning, `0.24 s` audio conditioning, `0.04 s` initial pixel encode, `5.59 s` backbone (`11` calls on GPU 0+1), `4.52 s` Refiner (`10` calls on GPU 2+3), `0.72 s` LightVAE decode, `0.25 s` feedback encode, and `0.31 s` NanoVSR (`10` calls on GPU 3).

### Speech synthesis

MOSS-TTS-Nano-100M in ONNX, through onnxruntime's CUDA provider on the RTX 5090, synthesizes at about 4.5× real time: 2.24 s of audio in 0.50 s, 6.96 s in 1.58 s, 6.88 s in 1.50 s. The same graphs on the CPU provider run at 0.35–0.45×, so the avatar cannot be driven without the GPU provider — and the fallback is silent apart from one `libcufft.so.11` line, which is why `run-demo.sh` puts every `nvidia/*/lib` directory of the venv on `LD_LIBRARY_PATH`.

The model is autoregressive at 12.5 frames a second (3840 samples of 48 kHz stereo a frame), so cost tracks the length of the reply rather than the length of the text. Loading all four graphs takes about 7 s. The first CUDA call on a machine whose PTX cache is cold took 70 s; after that warmup is 1.0 s.

### Reading SSIM on an autoregressive pipeline

Whole-clip SSIM against a reference video measures trajectory divergence here, not image quality. The pipeline feeds each window's output back into the next window, so a last-bit arithmetic difference compounds across the ten steps. The optimized configuration scores 0.9895 on frame 1, decays to 0.965 by frame 8, and settles into a 0.83–0.93 band. Side-by-side frames show no blur, blocking or tiling seams, and sharpness matches the reference; what differs is head pose and hair position, which is a different sample rather than a worse one.

Use frame 1 SSIM as the correctness tripwire for kernel changes, where a real arithmetic error shows up before divergence can mask it. A faithful change holds above 0.98 there. Judge delivered quality by perceptual inspection and lip-sync against the driving audio instead, and do not trade throughput to push the whole-clip number back up.

Changing the backbone needs a run in the default math mode as well, not only the `--cache-backbone-mxfp8` path that throughput runs use. The two aligned-math modes take a separate branch through the attention fallback and have broken independently of the MXFP8 path.

## Repeat the comparison

Set `work`, `build`, and `models` as in [Linux setup](LINUX_NVIDIA.md). The optional Python reference uses the Vidu S3 checkout with the INT4 bundle additions. The mounted Git bundle preserves the exact commit used for the historical results. Its prerequisite is upstream revision `8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85`. Install the Python reference dependencies following the reference checkout's setup instructions. Use a CUDA-enabled `torchrun` from that environment.

```bash
project="$PWD"
reference="$work/reference-vidu-s3"
run="$work/compare-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run"
git clone https://github.com/shengshu-ai/Vidu-S3 "$reference"
git -C "$reference" fetch "$work/vidu-s3-reference-30c569b.bundle" refs/heads/main
git -C "$reference" checkout --detach FETCH_HEAD

for dimensions in 384x640 480x800 768x1280; do
  width=${dimensions%x*}
  height=${dimensions#*x}
  args=(--model-root "$models" --avatar-size "$width" "$height"
    --image "$project/assets/demo/avatar_example_image.png"
    --audio "$project/assets/demo/avatar_example_audio.wav"
    --prompt-file "$project/assets/demo/avatar_example_prompt.json"
    --duration 5 --exact-duration --seed 42 --cpu-threads 12
    --text-device cuda --dac-device cuda)
  "$build/bin/vidu_generate" "${args[@]}" --benchmark --output "$run/$dimensions-native.mp4"
  (cd "$reference" && PYTHONPATH="$reference" OMP_NUM_THREADS=12 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc-per-node=1 scripts/benchmark_second_pass.py \
    --task avatar --variant mini "${args[@]}" --output "$run/$dimensions-reference.mp4")
  ffmpeg -hide_banner -i "$run/$dimensions-native.mp4" -i "$run/$dimensions-reference.mp4" \
    -lavfi ssim -an -f null - 2>"$run/$dimensions-ssim.log"
  ffmpeg -hide_banner -i "$run/$dimensions-native.mp4" -i "$run/$dimensions-reference.mp4" \
    -lavfi psnr -an -f null - 2>"$run/$dimensions-psnr.log"
done
```

The native report lists `warm_seconds`, `warm_model_timings`, `model_timings`, and `media.mux_probe_seconds`. Sum the reference report's `second_pass_benchmark.*.seconds` fields for its warm total. Keep the managed-memory live worker off during throughput runs. Use the Web demo timing panel when measuring live playout.
