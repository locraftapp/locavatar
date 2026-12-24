param(
    [string]$Arch = '80-real;86-real;89',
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

# Resolve CUDA 12.4+ root
if ([string]::IsNullOrWhiteSpace($CudaRoot)) {
    if ($env:CUDA_PATH -and (Test-Path -LiteralPath $env:CUDA_PATH -PathType Container)) {
        $CudaRoot = $env:CUDA_PATH.TrimEnd('\')
    } elseif (Test-Path -LiteralPath 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4' -PathType Container) {
        $CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4'
    } else {
        throw "CUDA Toolkit not found. Set CUDA_PATH or pass -CudaRoot."
    }
}

# Resolve LibTorch 2.5.1+cu124 root
if ([string]::IsNullOrWhiteSpace($LibTorchRoot)) {
    if ($env:LIBTORCH_ROOT -and (Test-Path -LiteralPath $env:LIBTORCH_ROOT -PathType Container)) {
        $LibTorchRoot = $env:LIBTORCH_ROOT.TrimEnd('\')
    } elseif (Test-Path -LiteralPath 'D:\__dev\__tool\libtorch\libtorch' -PathType Container) {
        $LibTorchRoot = 'D:\__dev\__tool\libtorch\libtorch'
    } else {
        throw "LibTorch root not found. Pass -LibTorchRoot."
    }
}
$libTorchLib = Join-Path $LibTorchRoot 'lib'

# Resolve cuDNN root
if ([string]::IsNullOrWhiteSpace($CudnnRoot)) {
    if (Test-Path -LiteralPath 'D:\__dev\__tool\cudnn' -PathType Container) {
        $CudnnRoot = 'D:\__dev\__tool\cudnn'
    } else {
        $CudnnRoot = $CudaRoot
    }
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
    Write-Host "=== [1/4] Building Windows NVIDIA native engines ($Arch) ==="
    $buildDir = Join-Path $root 'build-win-nv'
    $vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
    if (!(Test-Path -LiteralPath $vcvars -PathType Leaf)) {
        $vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
    }
    $nvcc = (Join-Path $CudaRoot 'bin\nvcc.exe').Replace('\', '/')
    $cudaFwd = $CudaRoot.Replace('\', '/')
    $ltFwd = $LibTorchRoot.Replace('\', '/')
    $cudnnFwd = $CudnnRoot.Replace('\', '/')
    $cmdLine = "call `"$vcvars`" && set `"PATH=$CudaRoot\bin;$env:USERPROFILE\.cargo\bin;%PATH%`" && " +
        "cmake -S `"$root`" -B `"$buildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLOCAVATAR_BACKEND=nvidia " +
        "-DLOCAVATAR_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=`"$Arch`" -DCMAKE_CUDA_COMPILER=`"$nvcc`" " +
        "-DCUDAToolkit_ROOT=`"$cudaFwd`" -DLOCAVATAR_LIBTORCH_ROOT=`"$ltFwd`" -DLOCAVATAR_CUDNN_ROOT=`"$cudnnFwd`" && " +
        "cmake --build `"$buildDir`" --target vidu_generate vidu_worker vidu_tokenizer_cli nanovsr_upscale nv_gpu_probe h3_stream_daemon wearact_native loxi_native -j 8"
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) { throw "Windows NVIDIA engine build failed ($LASTEXITCODE)." }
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
Write-Host "=== [2/4] Staging self-contained Windows NVIDIA runtime (zero Python) ==="
if (Test-Path -LiteralPath $stageDir) {
    Remove-Item -LiteralPath $stageDir -Recurse -Force
}
New-Item -Path $stageDir -ItemType Directory -Force | Out-Null

# Stage native engines + GPU probe
foreach ($name in $requiredBins) {
    Copy-Item -LiteralPath (Join-Path $EngineDirectory $name) -Destination $stageDir -Force
}

# Stage license/notice & model verifier
foreach ($name in @('LICENSE','NOTICE','THIRD_PARTY_NOTICES.md')) {
    Copy-Item -LiteralPath (Join-Path $root $name) -Destination $stageDir -Force
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Verify-LocAvatar-Models.ps1') -Destination $stageDir -Force

# Stage static ffmpeg.exe & ffprobe.exe
Copy-Item -LiteralPath $FfmpegExe -Destination (Join-Path $stageDir 'ffmpeg.exe') -Force
Copy-Item -LiteralPath $ffprobeExe -Destination (Join-Path $stageDir 'ffprobe.exe') -Force

# Stage minimal startup CUDA runtime (cudart64_12.dll, ~0.5 MB) so nv_gpu_probe.exe
# runs immediately on first launch even before extracting the companion runtime ZIP.
Copy-Item -LiteralPath (Join-Path $libTorchLib 'cudart64_12.dll') -Destination $stageDir -Force

# Companion runtime DLLs (LibTorch 2.5.1+cu124 + CUDA 12.4 + cuDNN 9; ~3.1 GB uncompressed).
# Kept in a companion ZIP (Mode B per AGENTS.md) because 32-bit makensis hits a 2 GiB
# uncompressed mmap limit when packing >2 GB directly into an NSIS datablock.
$runtimeDlls = @(
    'torch_cuda.dll',
    'torch_cpu.dll',
    'c10.dll',
    'c10_cuda.dll',
    'fbgemm.dll',
    'asmjit.dll',
    'libiomp5md.dll',
    'uv.dll',
    'zlibwapi.dll',
    'cudart64_12.dll',
    'cublas64_12.dll',
    'cublasLt64_12.dll',
    'cufft64_11.dll',
    'cusparse64_12.dll',
    'cusolver64_11.dll',
    'nvJitLink_120_0.dll',
    'cudnn64_9.dll',
    'cudnn_ops64_9.dll',
    'cudnn_cnn64_9.dll',
    'cudnn_graph64_9.dll',
    'cudnn_heuristic64_9.dll',
    'cudnn_engines_precompiled64_9.dll',
    'cudnn_engines_runtime_compiled64_9.dll'
)
foreach ($dll in $runtimeDlls) {
    $src = Join-Path $libTorchLib $dll
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Missing NVIDIA runtime DLL in LibTorch: $src"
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

# Ensure zero .py files exist in staged win-nvidia directory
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
    Write-Host "=== [3/4] Building Desktop frontend (Vite nvidia mode) ==="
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

# 4. Build Windows NVIDIA Desktop App (Release binary or self-contained NSIS installer)
Write-Host "=== [4/4] Building Windows NVIDIA Desktop App ==="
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
            Get-ChildItem $bundleDir -File -Filter 'LocAvatar NVIDIA_*_x64-setup.exe' | ForEach-Object {
                $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
                "$($h.Hash)  $($_.Name)" | Set-Content -Encoding ASCII "$($_.FullName).sha256"
                Write-Output ("{0}  {1} ({2:N1} MB)" -f $h.Hash, $_.FullName, ($_.Length / 1MB))
            }
            # Build companion CUDA 12.4 / cuDNN 9 / LibTorch 2.5.1 runtime ZIP next to the NSIS installer
            Write-Host "=== [5/5] Building companion NVIDIA CUDA 12.4 / cuDNN 9 / LibTorch runtime ZIP ==="
            $rtZip = Join-Path $bundleDir 'LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip'
            if (Test-Path -LiteralPath $rtZip) { Remove-Item -LiteralPath $rtZip -Force }
            $rtTmp = Join-Path $root ('build-win\.nv-runtime-pack-' + [guid]::NewGuid().ToString('N'))
            New-Item -Path $rtTmp -ItemType Directory -Force | Out-Null
            try {
                foreach ($dll in $runtimeDlls) {
                    Copy-Item -LiteralPath (Join-Path $libTorchLib $dll) -Destination $rtTmp -Force
                }
                @(
                    'LocAvatar NVIDIA Windows Runtime Pack v1.0.0 (CUDA 12.4 / cuDNN 9 / LibTorch 2.5.1+cu124)',
                    'Zero Python, zero system PATH modification, no NVIDIA driver binaries included.',
                    'Extract into %LOCALAPPDATA%\LocAvatar NVIDIA\resources\win-nvidia\ or run Install-LocAvatar-NVIDIA.ps1.'
                ) | Set-Content -Encoding UTF8 (Join-Path $rtTmp 'runtime-provenance.txt')
                $records = @(Get-ChildItem -LiteralPath $rtTmp -File | Sort-Object Name | ForEach-Object {
                    [pscustomobject]@{name=$_.Name; bytes=$_.Length; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}
                })
                [IO.File]::WriteAllText((Join-Path $rtTmp 'runtime-files.json'), (ConvertTo-Json -InputObject $records), [Text.UTF8Encoding]::new($false))
                $names = @($records | ForEach-Object name) + 'runtime-files.json'
                & "$env:SystemRoot\System32\tar.exe" -a -c -f "$rtZip.partial.zip" -C $rtTmp @names
                if ($LASTEXITCODE -ne 0) { throw "Failed to create NVIDIA runtime ZIP ($LASTEXITCODE)." }
                Move-Item -LiteralPath "$rtZip.partial.zip" -Destination $rtZip -Force
                $rh = Get-FileHash -LiteralPath $rtZip -Algorithm SHA256
                "$($rh.Hash)  $(Split-Path -Leaf $rtZip)" | Set-Content -Encoding ASCII "$rtZip.sha256"
                Write-Output ("{0}  {1} ({2:N1} MB)" -f $rh.Hash, $rtZip, ((Get-Item $rtZip).Length / 1MB))
            } finally {
                if (Test-Path -LiteralPath $rtTmp) { Remove-Item -LiteralPath $rtTmp -Recurse -Force }
            }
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
