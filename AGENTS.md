# LocAvatar Windows Installer Packaging Guide (for NVIDIA & AMD Agents)

This guide captures the production-verified workflow, architecture choices, and pitfall fixes for building self-contained **Windows x64 NSIS (`.exe`) installers** for LocAvatar (`apps/desktop`, Tauri 2 + Rust + React) — designed primarily as an actionable runbook for **NVIDIA Windows (`win-nvidia`)** environments based on the proven zero-Python self-contained **AMD Windows (`win-amd` v1.0.0)** pipeline.

---

## 1. Packaging Strategy: Single `.exe` vs. Split Runtime ZIP

NSIS (32-bit installer stub used by Tauri 2) enforces a hard **2 GiB compressed data block limit**. Choose the layout based on your native engine DLL footprint:

| Packaging Mode | When to Use | Uncompressed Payload | LZMA Compressed Size | Scripts / Config |
| --- | --- | --- | --- | --- |
| **Mode A: Single Self-Contained `.exe`** *(Recommended for pure C++/CUDA engines without LibTorch)* | Engines link only `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, `cudnn64_9.dll` (+ `cudnn_ops`/`cudnn_cnn`), static `ffmpeg.exe`/`ffprobe.exe`, VC++ DLLs — **no `torch_cuda.dll`** | ~0.8 – 1.6 GB | ~170 – 450 MB (well under 2 GiB) | Reference: `scripts/build-windows-amd-desktop.ps1` & `apps/desktop/src-tauri/tauri.amd.conf.json` |
| **Mode B: NSIS `.exe` + Runtime ZIP** *(Required when `vidu_worker.dll` links `LibTorch 2.5.1+cu124`)* | `torch_cuda.dll` + CUDA/cuDNN DLLs exceed ~2.5–4.5 GB uncompressed and risk hitting the 2 GiB NSIS cap | App `.exe` ~60 MB + Runtime ZIP ~2.5 GB | App ~25 MB + Runtime ZIP ~1.6 GB | Existing NV scripts: `scripts/build-windows-nvidia-installer.ps1`, `scripts/build-windows-nvidia-runtime.ps1`, `apps/desktop/src-tauri/tauri.nvidia.conf.json` |

> **Target Goal for NVIDIA Windows**: Once `vidu_generate.exe` drops LibTorch (or for pure C++/CUDA `h3_stream_daemon.exe`, `wearact_native.exe`, `loxi_native.exe`, `nanovsr_upscale.exe`), migrate `tauri.nvidia.conf.json` to **Mode A** so customers download and double-click a single `LocAvatar NVIDIA_<ver>_x64-setup.exe`.

---

## 2. Core Components to Bundle (Zero Python, Zero External SDKs)

All 4 models (**Vidu S3**, **SenseNova-Realita H3**, **WearAct-480p**, **Loxi-Edit**) + **NanoVSR** run **100% natively without Python**:

1. **Zero-Python Native Rust H3 (Already Implemented)**:
   - `apps/desktop/src-tauri/src/h3_native.rs` replaces all legacy Python scripts (`h3_live_worker.py`, etc.) using pure-Rust `tokenizers = "0.21"`.
   - For NVIDIA Windows, simply compile `h3_stream_daemon.exe` and stage it into `apps/desktop/src-tauri/resources/win-nvidia/` — **do not stage or bundle Python or `.py` files**.
2. **Native Binaries to Stage into `resources/win-nvidia/`**:
   - `vidu_generate.exe`, `vidu-tokenizer.exe` (and `vidu_worker.dll` if using Mode B)
   - `h3_stream_daemon.exe`
   - `wearact_native.exe`
   - `loxi_native.exe`
   - `nanovsr_upscale.exe`
   - `nv_gpu_probe.exe` (see Section 4)
   - `ffmpeg.exe` **and** `ffprobe.exe` (must be **static** builds; verify with `dumpbin /dependents` that only Windows inbox DLLs are imported! `vidu_generate.exe` invokes both `ffmpeg` and `ffprobe` via `CreateProcessW`).
3. **CUDA / cuDNN Minimal Runtime DLLs** (verify exact imports of every `.exe` via `dumpbin /dependents`):
   - Typical pure-CUDA set: `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, `cudnn64_9.dll`, plus any `cudnn_ops64_9.dll` / `cudnn_cnn64_9.dll` / `cudnn_engines_*64_9.dll` loaded at runtime.
   - **NEVER bundle**: `nvcuda.dll`, `nvlddmkm.sys` (NVIDIA kernel/user driver — must come from the user's installed NVIDIA Game Ready / Studio Driver) or `DirectML.dll` (Windows 10/11 inbox OS DLL).
4. **Visual C++ x64 Runtime DLLs (Dual-Path Requirement — see Pitfall #2)**:
   - `msvcp140.dll`, `msvcp140_1.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` from `C:\Windows\System32` (or VS Redist x64).
5. **Built-in Demo Presets & Model Manifests**:
   - `resources/model-manifest.json`, `h3-model-manifest.json`, `wearact-model-manifest.json`, `loxi-model-manifest.json`, `portrait.png`
   - `resources/presets/tryon/dance_01/*` and `resources/presets/swap/05_fashion_walk/*`

---

## 3. Multi-Architecture CUDA Fat Binaries (`CMAKE_CUDA_ARCHITECTURES`)

To support as many customer NVIDIA GPUs as possible in a single build without recompiling on target machines:

1. Compile all 4 CUDA engines with multi-arch targets:
   ```powershell
   # Ada (RTX 40 series) + Blackwell (RTX 50 series) + PTX forward compatibility;
   # add 86 if Ampere (RTX 3090/3080) kernels are enabled & tested.
   -DCMAKE_CUDA_ARCHITECTURES="89;120"
   ```
2. Audit every `#if defined(__CUDA_ARCH__)` / `#if __CUDA_ARCH__ >= 1200` guard across `engines/nvidia/` to ensure:
   - Blackwell-only instructions (e.g., `sm_120` NVFP4/MXFP8 Tensor Core PTX) have clean `sm_89` (FP8/INT8/BF16) fallbacks so compilation succeeds for all targets in the Fat Binary.
   - Runtime dispatch selects the active kernel path based on `cudaDeviceProp::major * 10 + minor` (never hardcoded to `120`).
3. Keep `apps/desktop/src-tauri/resources/win-nvidia/` in `.gitignore` so staged binaries/DLLs are never committed to Git.

---

## 4. Startup GPU / Compute Capability / VRAM Probe & Graded Warnings

The Desktop App already has the full frontend + backend plumbing in:
- `apps/desktop/src-tauri/src/gpu_probe.rs` (`PlatformInfo` fields: `gpu_vendor`, `gpu_arch`, `vram_total_bytes`, `hip_runtime_ready`, `hardware_status`, `hardware_warning_zh`, `hardware_warning_en`, `supported_arches`)
- `apps/desktop/src/lib/platform.ts`
- `apps/desktop/src/views/StartupGate.tsx` (startup hardware status row + inline alert)
- `apps/desktop/src/App.tsx` (dismissible top compatibility banner in main workspace)

To enable identical startup hardware detection & graded warnings for **NVIDIA Windows**:

1. Build a tiny ~60-line C++ probe binary `nv_gpu_probe.exe` (reference: `engines/amd/vidu-s3/src/api/amd_gpu_probe.cpp`) linking `cudart`:
   - Calls `cudaDriverGetVersion`, `cudaRuntimeGetVersion`, `cudaGetDeviceCount`, `cudaGetDeviceProperties`.
   - Emits single-line JSON to stdout:
     ```json
     {"ok":true,"driver_version":12080,"runtime_version":12080,"device_count":1,"devices":[{"index":0,"name":"NVIDIA GeForce RTX 4090","sm":"sm_89","major":8,"minor":9,"total_global_mem":25757220864}]}
     ```
2. Stage `nv_gpu_probe.exe` into `resources/win-nvidia/`.
3. Update the `if is_nvidia_pkg` branch in `apps/desktop/src-tauri/src/gpu_probe.rs` to invoke `nv_gpu_probe.exe` (falling back to `nvidia-smi` / `Win32_VideoController`) and classify:
   - **`supported`**: Supported compute capability (e.g., `sm_89` / `sm_120`) **and** `total_global_mem >= 15 GiB` **and** driver version ≥ CUDA runtime version.
   - **`limited_vram`**: Supported compute capability **and** `total_global_mem < 15 GiB` (e.g., RTX 4070 12 GB / RTX 4060 Ti 8 GB) → amber warning explaining which models fit (Loxi-Edit / WearAct) vs. which may OOM (Vidu S3 / Realita H3).
   - **`unsupported`**: Non-NVIDIA GPU (AMD/Intel), unsupported compute capability (e.g., Turing `sm_75` / Pascal `sm_61`), or CUDA driver too old / missing → red warning naming detected GPU, exact reason, and recommended NVIDIA driver / GPU requirements.
4. Add unit tests in `gpu_probe.rs` covering all 3 tiers (`supported`, `limited_vram`, `unsupported`) before packaging.

---

## 5. Critical Tauri 2 & Windows Packaging Pitfalls (Must Follow!)

### Pitfall 1: Never Use Raw `cargo build --release` for Distributable Binaries
- Raw `cargo build --release` does **not** enable Tauri's `custom-protocol` feature, causing the packaged `.exe` to load `http://localhost:1420` (`ERR_CONNECTION_REFUSED`) instead of embedded `dist/`.
- **Always** build through Tauri CLI:
  ```powershell
  npm.cmd run tauri build -- --config src-tauri/tauri.nvidia.conf.json --bundles nsis --ci
  ```

### Pitfall 2: Tauri v2 `bundle.resources` HashMap Deduplication Bug
- Tauri v2 collects `bundle.resources` into a map keyed by **source file path**. If the same file (e.g., `resources/win-nvidia/msvcp140.dll`) matches both `"resources/win-nvidia/*.dll": "resources/win-nvidia/"` and `"resources/win-nvidia/msvcp140.dll": "msvcp140.dll"`, **one destination silently overwrites the other**!
- **Fix**: Stage VC++ DLLs into **two separate source paths**:
  1. `resources/win-nvidia/*.dll` → `"resources/win-nvidia/"` (next to native engines)
  2. `resources/win-nvidia/root-vcredist/*.dll` → `"./"` (next to `locavatar-desktop.exe` in `$INSTDIR`)
- **Mandatory Check**: After building, always inspect the generated `installer.nsi` under `target/release/nsis/x64/installer.nsi` to verify every `.exe` and `.dll` has a `File /a "/oname=..."` entry at the exact expected relative path!

### Pitfall 3: `ffprobe.exe` & Subprocess `PATH` Isolation
- `vidu_generate.exe` calls both `ffmpeg` and `ffprobe` via `CreateProcessW`. On a clean customer PC without FFmpeg installed globally, missing `ffprobe.exe` fails with `CreateProcessW failed for ffprobe (err=2)`.
- Always bundle **both** `ffmpeg.exe` and `ffprobe.exe` in `resources/win-nvidia/`.
- `worker.rs`, `h3_native.rs`, and `server.rs` already prepend `<engine_dir>` to child process `PATH` — preserve this behavior whenever adding new engine spawn sites.

### Pitfall 4: `ort-sys v2.0.0-rc.10` Workaround on Cargo 1.95+
- Before running `tauri build`, ensure Cargo build-script directories exist:
  ```powershell
  foreach ($profile in @('debug', 'release')) {
      New-Item -Path "apps\desktop\src-tauri\target\$profile\build\examples" -ItemType Directory -Force | Out-Null
      New-Item -Path "apps\desktop\src-tauri\target\$profile\build\deps" -ItemType Directory -Force | Out-Null
  }
  ```

### Pitfall 5: Windows PowerShell 5.1 Syntax Hygiene
- Default Windows PowerShell is **5.1** (not `pwsh`). Never use `&&` or `||` in scripts; use `;` with explicit `$LASTEXITCODE` checks and `-LiteralPath`.

### Pitfall 6: NSIS Configuration & Versioning
- Set version explicitly in `apps/desktop/src-tauri/tauri.nvidia.conf.json` (e.g., `"version": "1.0.0"` → outputs `LocAvatar NVIDIA_1.0.0_x64-setup.exe`).
- Recommended NSIS block in `tauri.nvidia.conf.json`:
  ```json
  "windows": {
    "webviewInstallMode": { "type": "offlineInstaller", "silent": true },
    "nsis": {
      "installMode": "currentUser",
      "compression": "lzma"
    }
  }
  ```
- Code signing is optional for internal/direct distribution; always publish the installer's **SHA-256** (`Get-FileHash -Algorithm SHA256`).

---

## 6. Step-by-Step Build & Zero-Dependency Verification Gate

### Build Commands (NVIDIA Windows)
```powershell
# Mode B (existing LibTorch split runtime):
.\scripts\test-windows-nvidia-package.ps1
.\scripts\build-windows-nvidia-installer.ps1
.\scripts\build-windows-nvidia-runtime.ps1 `
    -LibTorchRoot 'D:\path\to\libtorch-2.5.1+cu124' `
    -FFmpegRoot 'C:\ffmpeg' `
    -OutputDirectory 'D:\out\locavatar-nv-runtime'

# Mode A (single self-contained NSIS .exe, modeled on AMD):
# Mirror scripts/build-windows-amd-desktop.ps1 with -BundleNsis
```

### Mandatory Pre-Release Verification Gate (Zero-Dependency Simulation)
Before shipping any Windows installer, **never rely solely on testing inside your dev shell** (which has CUDA/ROCm, Python, and FFmpeg on `PATH`). Always run this 4-step gate:

1. **Unit & Frontend Checks**:
   ```powershell
   Push-Location apps\desktop; npm.cmd run build; Pop-Location
   Push-Location apps\desktop\src-tauri; cargo test -- --skip downloads_docs_component_and_verifies; Pop-Location
   ```
2. **Verify `installer.nsi` File Manifest**:
   Confirm all native `.exe`s, CUDA/cuDNN DLLs, `ffmpeg.exe`, `ffprobe.exe`, both copies of VC++ DLLs (`$INSTDIR` + `resources\win-nvidia`), built-in presets, and **0 `.py` files** are listed in `installer.nsi`.
3. **Stripped-`PATH` Portable Directory E2E Test** (outside the Git repo):
   - Copy `locavatar-desktop.exe`, root VC++ DLLs, and `resources/` into a clean temp folder outside the repo.
   - Launch `locavatar-desktop.exe` with:
     - `PATH = C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem`
     - Unset `CUDA_PATH`, `LIBTORCH`, `FFMPEG_PATH`, `PYTHONHOME`, `PYTHONPATH`, `CONDA_PREFIX`.
   - Verify via live HTTP/WebSocket endpoints on the app's port (`18894` for NV Beta / `8894` for standard):
     - `GET /api/avatar-live/status` reports `vidu-s3` and `h3` both `available: true` (`binary_ready: true`).
     - Complete 1 speaking turn on **Vidu S3** and 1 speaking turn on **Zero-Python Native Rust H3**; visually inspect extracted keyframes.
     - Complete 1 job on **WearAct-480p** (`dance_01` built-in preset) and 1 job on **Loxi-Edit** (`05_fashion_walk` built-in preset); visually inspect extracted keyframes.
4. **Record Final Artifacts**:
   Publish exact installer filename, byte size, SHA-256 hash, supported GPU architectures, and verified test summary.
