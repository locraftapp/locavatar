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

Standalone CLI verification used the system FFmpeg and took 94.62 s total with `--benchmark`. It spent 72.90 s in model load calls and 6.95 s in MP4 mux and probe. The warm stages took 0.18 s for text, 0.09 s for audio, 0.02 s for initial portrait conditioning, 2.06 s for backbone, 2.50 s for Refiner and decode with feedback, and 0.70 s for NanoVSR. `--benchmark` runs stages twice, so the command wall time includes both passes. The emitted MP4 passed full decode at 576×960, 120 frames, 24 fps, and 5.000 s of 48 kHz audio. Workspace result files are under `locavatar/verify-4090` on the mounted drive.

In a direct Chromium WebRTC session, Vosk recognized “Who are you?” and the worker generated a 96-frame reply with live audio and video tracks. The first window arrived in 4.31 s and generation took 7.48 s. The interval from the last detected speech to scheduled server playout was 7.16 s. Playback began with 49 frames generated and held zero frames waiting for later windows. These values are from one synthetic microphone fixture and give a reproducible interaction scenario with the bundled portrait.

### Conversation latency

The live bridge was then measured over its WebSocket path with a synthetic microphone that speaks Piper-rendered Mandarin into the session. The interval runs from the last detected speech to scheduled server playout. A reply the warmup already rendered plays from memory. Otherwise a pre-rendered acknowledgement answers first while the reply generates, and playback starts on the first media window rather than waiting for half the reply.

| Reply | First reaction | Reply audio | Frames buffered at start | Held frames |
| --- | ---: | ---: | ---: | ---: |
| Pre-rendered | 0.69 s | 0.69 s | 84 of 84 | 0 |
| Generated | 0.81 s | 4.83 s | 13 of 60 | 0 |

Generated replies spent 3.1–3.9 s in the worker's first window. Later windows arrived every 0.36–0.41 s against a 0.5 s media window, so generation outpaced playback once it began. Interrupting a reply mid-render cancelled it within 1 s and restored the backbone weights in 1.25 s.

## RTX 5090

Measure on a machine set up with the [RTX 5090 build profile](LINUX_NVIDIA.md). Hardware measurements are pending. Capture the CUDA toolkit, driver, LibTorch and cuDNN versions with each result. Use the same checkpoint bundle, precision settings, sample files, seed, and FFmpeg binary for both engines. Run the applications serially on an otherwise idle GPU. Save the JSON for each output and record at least three runs per size to report a median.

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
