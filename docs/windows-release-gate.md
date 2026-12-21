# Windows NVIDIA reproducible package gate

This is a packaging/native-runtime gate, not whole-product or visual-quality acceptance.
It refuses a dirty source checkout or an existing output directory. It never runs
the installer, downloads models, changes the installed Beta, switches branches,
or pushes Git. Use a clean separate worktree.

## Prerequisites and one invocation

Windows x64, NVIDIA driver/RTX 4090 (SM89), VS2022 C++ tools with CMake/Ninja,
CUDA12.4, LibTorch2.5.1+cu124, cuDNN, FFmpeg, Python3 standard library, node/npm,
Rust, ONNX Runtime libraries, 7-Zip. npm/Cargo dependencies and Tauri's NSIS and
WebView2 build tools must be cached (offline dependency resolution).
Reuse a complete local model root including MOSS TTS. Close only your own test
LocAvatar before running; the script rejects active app/engine processes.

From the clean checkout root, with node/npm/cargo on PATH, run this ONE command.
Replace all tool/cache paths; use a new output folder each time:

~~~powershell
python scripts/verify-windows-nvidia-release.py --vsdevcmd "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" --cuda-root "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" --libtorch-root "D:\__dev\__tool\libtorch\libtorch" --cudnn-root "D:\__dev\__tool\cudnn" --ffmpeg-root "D:\__dev\__tool\ffmpeg-full_build" --ort-lib "C:\path\to\onnxruntime\lib" --model-root "D:\path\to\existing-models" --sevenzip "C:\path\to\7z.exe" --output "build-win\release-gate-unique-id" --cuda-allow-unsupported-compiler --require-nanovsr
~~~

The compiler opt-in is explicit because CUDA12.4 rejects the lab's newer VS toolset.
Prefer a supported MSVC version elsewhere and omit the flag. 7-Zip only extracts
the newly built NSIS payload; it does not install the application.

## Gate steps

1. Compile new native CUDA worker/tokenizer in an empty build directory.
2. Offline npm install, frontend startup test, ordinary Rust tests, explicit
   real-MOSS selected-voice regression and runtime integrity tests.
3. Build actual desktop and NSIS using locked Cargo dependencies in a new target.
4. Produce separate CUDA runtime ZIP with whole-file and per-runtime-file SHA256.
5. Extract the actual NSIS; require all three native binary hashes to match this
   build. Desktop bytes must match after only the documented unique Tauri
   NSIS bundle marker substitution (UNK to NSS); both actual hashes are recorded.
6. Install runtime only into extracted scratch payload. Smoke its engine using
   ONLY packaged DLLs and Windows on PATH. Native 288x512/24fps idle and speech
   must produce distinct real frames and valid PCM. When NanoVSR weights exist,
   also test 576x1024 output from 288x512 inference (2x, not native resolution).
7. Require the committed source to remain clean/unchanged.

Every step retains its command/output log. Nonzero exit is failure.
release-manifest.json starts as running, becomes failed on exception, and becomes
passed only after the required steps. It records commit, setup/runtime/app hashes,
dimensions and native timing evidence. Failed outputs remain for diagnosis; they
are never reused as a successful release. Hashes identify the run's artifacts,
not a promise that compiler outputs are bit-for-bit reproducible.

Output: artifacts/ (setup/runtime/install helpers), payload/ (actual extracted
app with runtime), capture-native/ (diagnostic RGB/PCM), numbered logs, manifest.
Models are not duplicated or downloaded.

## Separate mandatory acceptance items

- Interactive Windows QA uses an isolated data directory and WebView profile:
  LOCAVATAR_DATA_ROOT and WEBVIEW2_USER_DATA_FOLDER must be existing absolute local
  directories outside live AppData; LOCAVATAR_MODEL_ROOT points to existing models.
  SSH session0 cannot create a WebView; use an authorized interactive session.
- Verify actual UI text entry, fixed reply, selected MOSS voice, native frames and
  screenshot. Backend tests alone do not prove that UI sequence.
- Clean install/upgrade/uninstall requires a disposable Windows profile/VM.
  Do NOT overwrite the user's current same-ID NVIDIA Beta to test it.
- Physical microphone/permissions, all resolutions, AMD/5090, and mouth/background
  jitter/visual quality remain independent gates.
- GUI MP4 export is not implemented/accepted here; CLI/FFmpeg encoding does not
  prove a desktop export button.
- Artifacts are internal lab builds; signing/distribution licensing is separate.

Do not merge experimental temporal caching, fixed-background or TTS branches
merely because the packaging gate passes.

## Fail-closed evidence and concurrency

The gate verifies the named real-MOSS test executed exactly once and emitted
nonzero PCM for all four voice cases. Required NanoVSR is checked again just
before inference. Native/NanoVSR receipts must match their exact output size,
24 fps, 24 unique-capable frames, silent idle and audible speech.

A per-checkout build-win/.windows-release-gate.lock excludes concurrent gates.
On any failure, timeout or forcible termination the lock is intentionally retained.
Inspect owner.json and confirm the PID
and all descendant build processes have stopped before removing a stale lock. Do not
run other manual packaging commands against the same checkout during a gate.
App/engine process guards are point-in-time checks, not an exclusive GPU lock.

The distributed setup copy is extracted, its runtime resource allowlist is
checked, and all distributed helper scripts receive SHA256 receipts. Tauri
2.11 writes __TAURI_BUNDLE_TYPE_VAR_NSS during NSIS bundling and restores the
Cargo binary to UNK afterwards. No other binary differences are allowed.

NanoVSR proof: the native live worker constructs NanoVsr when --nanovsr is
present and directly calls upscaler->upscale per window (vidu_generate.cpp).
NanoVsr loads the requested safetensors and has no ordinary-interpolation
fallback. The gate supplies the existing weights, not just an output-size flag.
