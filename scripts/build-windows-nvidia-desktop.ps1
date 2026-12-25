param(
    [string]$Arch = '80-real;86-real;89-real;90-real;120a-real;120-virtual',
    [string]$Version = '1.0.1',
    [string]$CudaRoot = '',
    [string]$LibTorchRoot = '',
    [string]$CudnnRoot = '',
    [string]$FfmpegExe = '',
    [string]$EngineDirectory = '',
    [string]$CargoTargetDirectory = '',
    [switch]$SkipEngineBuild,
    [switch]$SkipFrontendBuild,
    [switch]$BundleNsis
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$desktop = Join-Path $root 'apps\desktop'
$tauriDir = Join-Path $desktop 'src-tauri'
if ([string]::IsNullOrWhiteSpace($EngineDirectory)) {
    $EngineDirectory = Join-Path $root 'build-win\bin'
}
$stageDir = Join-Path $tauriDir 'resources\win-nvidia'

# Ensure Node & Cargo are on PATH
foreach ($dir in @('D:\__dev\__env\nodejs', 'C:\Program Files\nodejs', (Join-Path $env:USERPROFILE '.cargo\bin'))) {
    if ((Test-Path -LiteralPath $dir -PathType Container) -and ($env:PATH -notlike "*$dir*")) {
        $env:PATH = "$dir;$env:PATH"
    }
}
if ([string]::IsNullOrWhiteSpace($env:ORT_LIB_LOCATION)) {
    $ortCache = Join-Path $env:LOCALAPPDATA 'ort.pyke.io\dfbin\x86_64-pc-windows-msvc'
    if (Test-Path -LiteralPath $ortCache -PathType Container) {
        $foundOrt = Get-ChildItem -LiteralPath $ortCache -Recurse -Filter 'onnxruntime.lib' -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($foundOrt) { $env:ORT_LIB_LOCATION = $foundOrt.DirectoryName }
    }
}

# Resolve CUDA 12.8+ root (required for Blackwell sm_120 / sm_120a)
if ([string]::IsNullOrWhiteSpace($CudaRoot)) {
    foreach ($cand in @(
        'D:\__dev\__tool\cuda-12.8',
        'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8',
        $env:CUDA_PATH
    )) {
        if (-not [string]::IsNullOrWhiteSpace($cand) -and (Test-Path -LiteralPath (Join-Path $cand 'bin\nvcc.exe') -PathType Leaf)) {
            $CudaRoot = $cand.TrimEnd('\')
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($CudaRoot)) {
        throw "CUDA 12.8+ Toolkit not found. Set CUDA_PATH or pass -CudaRoot."
    }
}
$cudaBin = Join-Path $CudaRoot 'bin'

# Resolve LibTorch 2.7.1+cu128 root
if ([string]::IsNullOrWhiteSpace($LibTorchRoot)) {
    foreach ($cand in @(
        'D:\__dev\__tool\libtorch-2.7.1-cu128\torch',
        'D:\__dev\__tool\libtorch-2.7.1-cu128\libtorch',
        $env:LIBTORCH_ROOT,
        'D:\__dev\__tool\libtorch\libtorch'
    )) {
        if (-not [string]::IsNullOrWhiteSpace($cand) -and (Test-Path -LiteralPath (Join-Path $cand 'lib\torch_cuda.dll') -PathType Leaf)) {
            $LibTorchRoot = $cand.TrimEnd('\')
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($LibTorchRoot)) {
        throw "LibTorch cu128 root not found. Pass -LibTorchRoot."
    }
}
$libTorchLib = Join-Path $LibTorchRoot 'lib'

# Resolve cuDNN 9.10+ root (required for Blackwell sm_120 Conv3D/Conv2D)
if ([string]::IsNullOrWhiteSpace($CudnnRoot)) {
    foreach ($cand in @(
        'D:\__dev\__tool\cudnn-9.10.2',
        'D:\__dev\__tool\cudnn',
        $CudaRoot
    )) {
        if (Test-Path -LiteralPath (Join-Path $cand 'include\cudnn.h') -PathType Leaf) {
            $CudnnRoot = $cand.TrimEnd('\')
            break
        }
    }
}
$cudnnBin = if (Test-Path -LiteralPath (Join-Path $CudnnRoot 'bin\cudnn64_9.dll') -PathType Leaf) {
    Join-Path $CudnnRoot 'bin'
} else {
    $libTorchLib
}

# Resolve static ffmpeg.exe + ffprobe.exe
if ([string]::IsNullOrWhiteSpace($FfmpegExe)) {
    foreach ($cand in @('D:\__dev\__tool\ffmpeg-full_build\bin\ffmpeg.exe', 'C:\ffmpeg\bin\ffmpeg.exe')) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $FfmpegExe = $cand
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($FfmpegExe)) {
        $cmd = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
        if ($cmd) { $FfmpegExe = $cmd.Source }
    }
}
if ([string]::IsNullOrWhiteSpace($FfmpegExe) -or !(Test-Path -LiteralPath $FfmpegExe -PathType Leaf)) {
    throw "ffmpeg.exe not found. Pass -FfmpegExe."
}
$ffprobeExe = Join-Path (Split-Path -Parent $FfmpegExe) 'ffprobe.exe'
if (!(Test-Path -LiteralPath $ffprobeExe -PathType Leaf)) {
    throw "ffprobe.exe not found next to ffmpeg.exe: $ffprobeExe"
}

# 1. Build all 4 multi-arch NVIDIA Windows native engines + GPU probe + NanoVSR
if (-not $SkipEngineBuild) {
    Write-Host "=== [1/5] Building Windows NVIDIA native engines (CUDA 12.8, $Arch) ==="
    $buildDir = Join-Path $root 'build-win-nv-cu128'
    $vsBase = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
    if (!(Test-Path -LiteralPath "$vsBase\VC\Auxiliary\Build\vcvars64.bat" -PathType Leaf)) {
        $vsBase = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
    }
    $vcvars = "$vsBase\VC\Auxiliary\Build\vcvars64.bat"
    $cmakeBin = "$vsBase\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    $ninjaBin = "$vsBase\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    $nvcc = (Join-Path $CudaRoot 'bin\nvcc.exe').Replace('\', '/')
    $cudaFwd = $CudaRoot.Replace('\', '/')
    $ltFwd = $LibTorchRoot.Replace('\', '/')
    $cudnnFwd = $CudnnRoot.Replace('\', '/')
    $bat = Join-Path $env:TEMP ("locavatar-nv-build-" + [guid]::NewGuid().ToString('N') + '.cmd')
    @(
        '@echo off',
        "call `"$vcvars`"",
        'if errorlevel 1 exit /b 1',
        "set `"PATH=$cudaBin;$env:USERPROFILE\.cargo\bin;$cmakeBin;$ninjaBin;%PATH%`"",
        "set `"CUDA_PATH=$CudaRoot`"",
        "cmake -S `"$root`" -B `"$buildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLOCAVATAR_BACKEND=nvidia -DLOCAVATAR_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=`"$Arch`" -DCMAKE_CUDA_COMPILER=`"$nvcc`" -DCUDAToolkit_ROOT=`"$cudaFwd`" -DLOCAVATAR_LIBTORCH_ROOT=`"$ltFwd`" -DLOCAVATAR_CUDNN_ROOT=`"$cudnnFwd`"",
        'if errorlevel 1 exit /b 1',
        "cmake --build `"$buildDir`" --target vidu_generate vidu_worker vidu_tokenizer_cli nanovsr_upscale nv_gpu_probe h3_stream_daemon wearact_native loxi_native -j 8",
        'if errorlevel 1 exit /b 1'
    ) | Set-Content -Encoding ASCII $bat
    try {
        & cmd.exe /c $bat
        if ($LASTEXITCODE -ne 0) { throw "Windows NVIDIA engine build failed ($LASTEXITCODE)." }
    } finally {
        if (Test-Path -LiteralPath $bat) { Remove-Item -LiteralPath $bat -Force }
    }
    New-Item -Path $EngineDirectory -ItemType Directory -Force | Out-Null
    foreach ($b in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe','nanovsr_upscale.exe','nv_gpu_probe.exe','h3_stream_daemon.exe','wearact_native.exe','loxi_native.exe')) {
        Copy-Item -LiteralPath (Join-Path $buildDir "bin\$b") -Destination (Join-Path $EngineDirectory $b) -Force
    }
}

$requiredBins = @(
    'vidu_generate.exe',
    'vidu_worker.dll',
    'vidu-tokenizer.exe',
    'h3_stream_daemon.exe',
    'wearact_native.exe',
    'loxi_native.exe',
    'nanovsr_upscale.exe',
    'nv_gpu_probe.exe'
)
foreach ($name in $requiredBins) {
    $full = Join-Path $EngineDirectory $name
    if (!(Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Missing NVIDIA native binary: $full"
    }
}

# 2. Stage self-contained zero-Python NVIDIA runtime resources
Write-Host "=== [2/5] Staging self-contained Windows NVIDIA runtime (zero Python, CUDA 12.8) ==="
if (Test-Path -LiteralPath $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
New-Item -Path $stageDir -ItemType Directory -Force | Out-Null

foreach ($name in $requiredBins) {
    Copy-Item -LiteralPath (Join-Path $EngineDirectory $name) -Destination $stageDir -Force
}
foreach ($name in @('LICENSE','NOTICE','THIRD_PARTY_NOTICES.md')) {
    Copy-Item -LiteralPath (Join-Path $root $name) -Destination $stageDir -Force
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Verify-LocAvatar-Models.ps1') -Destination $stageDir -Force

# Stage static ffmpeg.exe & ffprobe.exe
Copy-Item -LiteralPath $FfmpegExe -Destination (Join-Path $stageDir 'ffmpeg.exe') -Force
Copy-Item -LiteralPath $ffprobeExe -Destination (Join-Path $stageDir 'ffprobe.exe') -Force

# Stage minimal startup CUDA 12.8 runtime (cudart64_12.dll, ~0.5 MB) so nv_gpu_probe.exe
# runs immediately on first launch and reports runtime_version=12080.
$cudartSrc = if (Test-Path -LiteralPath (Join-Path $cudaBin 'cudart64_12.dll') -PathType Leaf) {
    Join-Path $cudaBin 'cudart64_12.dll'
} else {
    Join-Path $libTorchLib 'cudart64_12.dll'
}
Copy-Item -LiteralPath $cudartSrc -Destination (Join-Path $stageDir 'cudart64_12.dll') -Force

# Companion runtime DLLs split cleanly into two verified ZIPs (each < 2 GiB GitHub Release cap):
# Part 1 (torch): LibTorch 2.7.1+cu128 (with native sm_80/86/89/90/100/120 kernels)
$torchDlls = @(
    'torch_cuda.dll',
    'torch_cpu.dll',
    'c10.dll',
    'c10_cuda.dll',
    'fbgemm.dll',
    'asmjit.dll',
    'libiomp5md.dll',
    'uv.dll',
    'zlibwapi.dll',
    'cupti64_2025.1.0.dll'
)
# Part 2 (cuda): CUDA 12.8.1 + cuDNN 9.10.2.21 (fixes Blackwell sm_120 cuDNN Conv3D/Conv2D)
$cudaDlls = @(
    @{ Name = 'cudart64_12.dll'; Dir = $cudaBin },
    @{ Name = 'cublas64_12.dll'; Dir = $cudaBin },
    @{ Name = 'cublasLt64_12.dll'; Dir = $cudaBin },
    @{ Name = 'cufft64_11.dll'; Dir = $cudaBin },
    @{ Name = 'cusparse64_12.dll'; Dir = $cudaBin },
    @{ Name = 'cusolver64_11.dll'; Dir = $cudaBin },
    @{ Name = 'nvJitLink_120_0.dll'; Dir = $cudaBin },
    @{ Name = 'cudnn64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_ops64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_cnn64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_graph64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_heuristic64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_engines_precompiled64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_engines_runtime_compiled64_9.dll'; Dir = $cudnnBin },
    @{ Name = 'cudnn_adv64_9.dll'; Dir = $cudnnBin }
)

foreach ($dll in $torchDlls) {
    $src = Join-Path $libTorchLib $dll
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Missing LibTorch cu128 DLL: $src"
    }
}
foreach ($entry in $cudaDlls) {
    $src = Join-Path $entry.Dir $entry.Name
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        $fallback = Join-Path $libTorchLib $entry.Name
        if (Test-Path -LiteralPath $fallback -PathType Leaf) {
            $entry.Dir = $libTorchLib
        } else {
            throw "Missing CUDA/cuDNN DLL: $src"
        }
    }
}

# Stage VC++ x64 runtime DLLs into BOTH resources/win-nvidia/ and resources/win-nvidia/root-vcredist/
$vcDlls = @(
    'msvcp140.dll',
    'msvcp140_1.dll',
    'vcruntime140.dll',
    'vcruntime140_1.dll'
)
$rootVcDir = Join-Path $stageDir 'root-vcredist'
New-Item -Path $rootVcDir -ItemType Directory -Force | Out-Null
foreach ($dll in $vcDlls) {
    $src = Join-Path 'C:\Windows\System32' $dll
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Missing VC++ runtime DLL: $src"
    }
    Copy-Item -LiteralPath $src -Destination $stageDir -Force
    Copy-Item -LiteralPath $src -Destination $rootVcDir -Force
}

$pyFiles = @(Get-ChildItem -LiteralPath $stageDir -Recurse -Filter '*.py' -File -ErrorAction SilentlyContinue)
if ($pyFiles.Count -gt 0) {
    throw "Found unexpected .py files in staged win-nvidia directory!"
}

$stagedTotalMB = (Get-ChildItem -LiteralPath $stageDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("  Total staged win-nvidia runtime payload: {0:N1} MB (uncompressed, 0 .py files)" -f $stagedTotalMB)

# Run installer contract check
& (Join-Path $PSScriptRoot 'test-windows-nvidia-package.ps1')
if ($LASTEXITCODE -ne 0) { throw "Windows NVIDIA package contract test failed ($LASTEXITCODE)." }

# 3. Build React/Vite frontend
if (-not $SkipFrontendBuild) {
    Write-Host "=== [3/5] Building Desktop frontend (Vite nvidia mode) ==="
    Push-Location $desktop
    try {
        & npm.cmd run build:nvidia
        if ($LASTEXITCODE -ne 0) { throw "Frontend Vite build failed ($LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
}

# Workaround for ort-sys v2.0.0-rc.10 build.rs on Cargo 1.95+
$targetRoot = if ([string]::IsNullOrWhiteSpace($CargoTargetDirectory)) { Join-Path $tauriDir 'target' } else { [IO.Path]::GetFullPath($CargoTargetDirectory) }
foreach ($profile in @('debug', 'release')) {
    New-Item -Path (Join-Path $targetRoot "$profile\build\examples") -ItemType Directory -Force | Out-Null
    New-Item -Path (Join-Path $targetRoot "$profile\build\deps") -ItemType Directory -Force | Out-Null
}

function New-RuntimeZip([string]$ZipPath, [array]$FileEntries, [string]$ProvenanceText) {
    if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
    $rtTmp = Join-Path $root ('build-win\.nv-runtime-pack-' + [guid]::NewGuid().ToString('N'))
    New-Item -Path $rtTmp -ItemType Directory -Force | Out-Null
    try {
        foreach ($fe in $FileEntries) {
            Copy-Item -LiteralPath (Join-Path $fe.Dir $fe.Name) -Destination $rtTmp -Force
        }
        $ProvenanceText | Set-Content -Encoding UTF8 (Join-Path $rtTmp 'runtime-provenance.txt')
        $records = @(Get-ChildItem -LiteralPath $rtTmp -File | Sort-Object Name | ForEach-Object {
            [pscustomobject]@{name=$_.Name; bytes=$_.Length; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}
        })
        [IO.File]::WriteAllText((Join-Path $rtTmp 'runtime-files.json'), (ConvertTo-Json -InputObject $records), [Text.UTF8Encoding]::new($false))
        $names = @($records | ForEach-Object name) + 'runtime-files.json'
        & "$env:SystemRoot\System32\tar.exe" -a -c -f "$ZipPath.partial.zip" -C $rtTmp @names
        if ($LASTEXITCODE -ne 0) { throw "Failed to create runtime ZIP: $ZipPath ($LASTEXITCODE)." }
        Move-Item -LiteralPath "$ZipPath.partial.zip" -Destination $ZipPath -Force
        $rh = Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256
        "$($rh.Hash)  $(Split-Path -Leaf $ZipPath)" | Set-Content -Encoding ASCII "$ZipPath.sha256"
        $len = (Get-Item -LiteralPath $ZipPath).Length
        if ($len -ge 2147483648) { throw "Archive exceeds GitHub Release 2 GiB cap: $ZipPath ($len bytes)" }
        Write-Output ("{0}  {1} ({2:N1} MB)" -f $rh.Hash, $ZipPath, ($len / 1MB))
    } finally {
        if (Test-Path -LiteralPath $rtTmp) { Remove-Item -LiteralPath $rtTmp -Recurse -Force }
    }
}

# 4. Build Windows NVIDIA Desktop App (Release binary or self-contained NSIS installer)
Write-Host "=== [4/5] Building Windows NVIDIA Desktop App v$Version ==="
$oldTarget = $env:CARGO_TARGET_DIR
$oldRelease = $env:LOCAVATAR_NVIDIA_RELEASE
Push-Location $desktop
try {
    if (-not [string]::IsNullOrWhiteSpace($CargoTargetDirectory)) {
        $env:CARGO_TARGET_DIR = $targetRoot
    }
    $env:LOCAVATAR_NVIDIA_RELEASE = '1'
    if ($BundleNsis) {
        & npm.cmd run tauri build -- --config src-tauri/tauri.nvidia.conf.json --bundles nsis --ci
        if ($LASTEXITCODE -ne 0) { throw "Tauri NSIS bundle build failed ($LASTEXITCODE)." }
        $bundleDir = Join-Path $targetRoot 'release\bundle\nsis'
        if (Test-Path -LiteralPath $bundleDir -PathType Container) {
            Get-ChildItem $bundleDir -File -Filter "LocAvatar NVIDIA_${Version}_x64-setup.exe" | ForEach-Object {
                $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
                "$($h.Hash)  $($_.Name)" | Set-Content -Encoding ASCII "$($_.FullName).sha256"
                Write-Output ("{0}  {1} ({2:N1} MB)" -f $h.Hash, $_.FullName, ($_.Length / 1MB))
            }
            Write-Host "=== [5/5] Building companion NVIDIA CUDA 12.8 / cuDNN 9.10.2 / LibTorch 2.7.1+cu128 runtime ZIPs ==="
            $torchEntries = @($torchDlls | ForEach-Object { @{ Name = $_; Dir = $libTorchLib } })
            $torchZip = Join-Path $bundleDir "LocAvatar-NVIDIA-Runtime-v${Version}-cu128-torch.zip"
            $cudaZip = Join-Path $bundleDir "LocAvatar-NVIDIA-Runtime-v${Version}-cu128-cuda.zip"
            New-RuntimeZip -ZipPath $torchZip -FileEntries $torchEntries -ProvenanceText (
                "LocAvatar NVIDIA Windows Runtime Pack v$Version (Part 1: LibTorch 2.7.1+cu128, sm_80/86/89/90/100/120)`n" +
                "Zero Python, zero system PATH modification, no NVIDIA driver binaries included.`n" +
                "Install alongside LocAvatar-NVIDIA-Runtime-v$Version-cu128-cuda.zip via Install-LocAvatar-NVIDIA.ps1."
            )
            New-RuntimeZip -ZipPath $cudaZip -FileEntries $cudaDlls -ProvenanceText (
                "LocAvatar NVIDIA Windows Runtime Pack v$Version (Part 2: CUDA 12.8.1 + cuDNN 9.10.2.21)`n" +
                "Zero Python, zero system PATH modification, no NVIDIA driver binaries included.`n" +
                "Install alongside LocAvatar-NVIDIA-Runtime-v$Version-cu128-torch.zip via Install-LocAvatar-NVIDIA.ps1."
            )
        }
    } else {
        & npm.cmd run tauri build -- --config src-tauri/tauri.nvidia.conf.json --no-bundle --ci
        if ($LASTEXITCODE -ne 0) { throw "Tauri release build failed ($LASTEXITCODE)." }
        $exe = Join-Path $targetRoot 'release\locavatar-desktop.exe'
        if (!(Test-Path -LiteralPath $exe -PathType Leaf)) {
            throw "Expected release binary not found: $exe"
        }
        $h = Get-FileHash -LiteralPath $exe -Algorithm SHA256
        Write-Output "$($h.Hash)  $exe"
    }
} finally {
    $env:CARGO_TARGET_DIR = $oldTarget
    $env:LOCAVATAR_NVIDIA_RELEASE = $oldRelease
    Pop-Location
}
