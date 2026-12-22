param(
    [string]$Arch = 'gfx1151',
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

# 1. Build all 4 Windows AMD native engines (S3, H3, WearAct, Loxi-Edit + NanoVSR)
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
    'nanovsr_upscale.exe'
)
foreach ($name in $requiredBins) {
    $full = Join-Path $engineDir $name
    if (!(Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Missing AMD native binary: $full"
    }
}

# 2. Stage AMD native binaries + H3 worker scripts for Tauri packaging
Write-Host "=== [2/4] Staging Windows AMD engine resources ==="
New-Item -Path $stageDir -ItemType Directory -Force | Out-Null
foreach ($name in $requiredBins) {
    Copy-Item -LiteralPath (Join-Path $engineDir $name) -Destination $stageDir -Force
}
foreach ($script in @('h3_live_worker.py', 'h3_bundle.py', 'h3_references.py', 'h3_run.py', 'h3_tokenizer.py')) {
    Copy-Item -LiteralPath (Join-Path $root "engines\amd\h3\scripts\$script") -Destination $stageDir -Force
}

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
                Write-Output "$($h.Hash)  $($_.FullName)"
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
