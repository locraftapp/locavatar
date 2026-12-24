param(
    [string]$Arch = 'gfx1100;gfx1101;gfx1102;gfx1151',
    [string]$RocmRoot = '',
    [string]$FfmpegExe = '',
    [switch]$SkipEngineBuild,
    [switch]$SkipFrontendBuild,
    [switch]$BundleNsis
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$desktop = Join-Path $root 'apps\desktop'
$tauriDir = Join-Path $desktop 'src-tauri'
$engineDir = Join-Path $root 'build\windows-amd\bin'
$stageDir = Join-Path $tauriDir 'resources\win-amd'

# Ensure Node 22 & Cargo are on PATH
foreach ($dir in @('C:\deploy\software\node22', (Join-Path $env:USERPROFILE '.cargo\bin'))) {
    if ((Test-Path -LiteralPath $dir -PathType Container) -and ($env:PATH -notlike "*$dir*")) {
        $env:PATH = "$dir;$env:PATH"
    }
}

# Resolve ROCm root (for self-contained runtime DLLs & Tensile kernels)
if ([string]::IsNullOrWhiteSpace($RocmRoot)) {
    if ($env:HIP_PATH -and (Test-Path -LiteralPath $env:HIP_PATH -PathType Container)) {
        $RocmRoot = $env:HIP_PATH.TrimEnd('\')
    } elseif (Test-Path -LiteralPath 'C:\Program Files\AMD\ROCm\6.2' -PathType Container) {
        $RocmRoot = 'C:\Program Files\AMD\ROCm\6.2'
    } else {
        throw "ROCm SDK not found. Set HIP_PATH or pass -RocmRoot."
    }
}
$rocmBin = Join-Path $RocmRoot 'bin'
$rocmTensileSrc = Join-Path $rocmBin 'rocblas\library'

# Resolve static ffmpeg.exe
if ([string]::IsNullOrWhiteSpace($FfmpegExe)) {
    if (Test-Path -LiteralPath 'C:\ffmpeg\bin\ffmpeg.exe' -PathType Leaf) {
        $FfmpegExe = 'C:\ffmpeg\bin\ffmpeg.exe'
    } else {
        $cmd = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
        if ($cmd) { $FfmpegExe = $cmd.Source }
    }
}
if ([string]::IsNullOrWhiteSpace($FfmpegExe) -or !(Test-Path -LiteralPath $FfmpegExe -PathType Leaf)) {
    throw "ffmpeg.exe not found. Install FFmpeg or pass -FfmpegExe."
}

# 1. Build all 4 Windows AMD native engines (S3, H3, WearAct, Loxi-Edit + NanoVSR + GPU probe)
if (-not $SkipEngineBuild) {
    Write-Host "=== [1/4] Building Windows AMD native engines ($Arch) ==="
    & (Join-Path $PSScriptRoot 'build-windows-amd.ps1') -Arch $Arch -SkipTokenizer
    if ($LASTEXITCODE -ne 0) { throw "AMD native engine build failed ($LASTEXITCODE)." }
}

$requiredBins = @(
    'vidu_generate.exe',
    'vidu-tokenizer.exe',
    'h3_stream_daemon.exe',
    'wearact_native.exe',
    'loxi_native.exe',
    'nanovsr_upscale.exe',
    'amd_gpu_probe.exe'
)
foreach ($name in $requiredBins) {
    $full = Join-Path $engineDir $name
    if (!(Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Missing AMD native binary: $full"
    }
}

# 2. Stage self-contained zero-Python AMD runtime resources for Tauri packaging
Write-Host "=== [2/4] Staging self-contained Windows AMD runtime (zero Python) ==="
New-Item -Path $stageDir -ItemType Directory -Force | Out-Null

# Remove legacy Python H3 scripts if present from earlier builds
Get-ChildItem -LiteralPath $stageDir -Filter '*.py' -File -ErrorAction SilentlyContinue | Remove-Item -Force

# Stage native engines + GPU probe
foreach ($name in $requiredBins) {
    Copy-Item -LiteralPath (Join-Path $engineDir $name) -Destination $stageDir -Force
}

# Stage bundled ffmpeg.exe & ffprobe.exe (vidu_generate invokes both)
Copy-Item -LiteralPath $FfmpegExe -Destination (Join-Path $stageDir 'ffmpeg.exe') -Force
$ffprobeExe = Join-Path (Split-Path -Parent $FfmpegExe) 'ffprobe.exe'
if (!(Test-Path -LiteralPath $ffprobeExe -PathType Leaf)) {
    throw "ffprobe.exe not found next to ffmpeg.exe: $ffprobeExe"
}
Copy-Item -LiteralPath $ffprobeExe -Destination (Join-Path $stageDir 'ffprobe.exe') -Force

# Stage minimal ROCm 6.2 runtime DLLs
$rocmDlls = @(
    'amdhip64_6.dll',
    'amd_comgr_2.dll',
    'hipblas.dll',
    'rocblas.dll'
)
foreach ($dll in $rocmDlls) {
    $src = Join-Path $rocmBin $dll
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Missing ROCm runtime DLL: $src"
    }
    Copy-Item -LiteralPath $src -Destination $stageDir -Force
}

# Stage rocBLAS Tensile library kernels for RDNA 3 / 3.5 (gfx11*) + fallback metadata
$stageTensileDir = Join-Path $stageDir 'rocblas\library'
if (Test-Path -LiteralPath $stageTensileDir) {
    Remove-Item -LiteralPath $stageTensileDir -Recurse -Force
}
New-Item -Path $stageTensileDir -ItemType Directory -Force | Out-Null
$tensileFiles = Get-ChildItem -LiteralPath $rocmTensileSrc -File | Where-Object {
    $_.Name -match 'gfx11' -or ($_.Name -notmatch 'gfx\d')
}
foreach ($f in $tensileFiles) {
    Copy-Item -LiteralPath $f.FullName -Destination $stageTensileDir -Force
}
Write-Host ("  Staged {0} rocBLAS gfx11* Tensile files ({1:N1} MB)" -f $tensileFiles.Count, (($tensileFiles | Measure-Object Length -Sum).Sum / 1MB))

# Stage VC++ x64 runtime DLLs into BOTH resources/win-amd/ (for native engines)
# and resources/win-amd/root-vcredist/ (mapped to $INSTDIR for locavatar-desktop.exe)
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

$stagedTotalMB = (Get-ChildItem -LiteralPath $stageDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("  Total staged win-amd runtime payload: {0:N1} MB (uncompressed)" -f $stagedTotalMB)

# 3. Build React/Vite frontend
if (-not $SkipFrontendBuild) {
    Write-Host "=== [3/4] Building Desktop frontend (Vite) ==="
    Push-Location $desktop
    try {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend Vite build failed ($LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
}

# Workaround for ort-sys v2.0.0-rc.10 build.rs on Cargo 1.95+ (expects target/<profile>/build/{examples,deps})
foreach ($profile in @('debug', 'release')) {
    New-Item -Path (Join-Path $tauriDir "target\$profile\build\examples") -ItemType Directory -Force | Out-Null
    New-Item -Path (Join-Path $tauriDir "target\$profile\build\deps") -ItemType Directory -Force | Out-Null
}

# 4. Build Windows AMD Desktop App (Release binary or NSIS installer)
Write-Host "=== [4/4] Building Windows AMD Desktop App ==="
Push-Location $desktop
try {
    if ($BundleNsis) {
        & npm.cmd run tauri build -- --config src-tauri/tauri.amd.conf.json --bundles nsis --ci
        if ($LASTEXITCODE -ne 0) { throw "Tauri NSIS bundle build failed ($LASTEXITCODE)." }
        $bundleDir = Join-Path $tauriDir 'target\release\bundle\nsis'
        if (Test-Path -LiteralPath $bundleDir -PathType Container) {
            Get-ChildItem $bundleDir -File -Filter '*.exe' | ForEach-Object {
                $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
                Write-Output ("{0}  {1} ({2:N1} MB)" -f $h.Hash, $_.FullName, ($_.Length / 1MB))
            }
        }
    } else {
        & npm.cmd run tauri build -- --config src-tauri/tauri.amd.conf.json --no-bundle --ci
        if ($LASTEXITCODE -ne 0) { throw "Tauri release build failed ($LASTEXITCODE)." }
        $exe = Join-Path $tauriDir 'target\release\locavatar-desktop.exe'
        if (!(Test-Path -LiteralPath $exe -PathType Leaf)) {
            throw "Expected release binary not found: $exe"
        }
        $h = Get-FileHash -LiteralPath $exe -Algorithm SHA256
        Write-Output "$($h.Hash)  $exe"
    }
} finally {
    Pop-Location
}
