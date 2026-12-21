param(
    [string]$EngineDirectory,
    [string]$CargoTargetDirectory
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$EngineDirectory) { $EngineDirectory = Join-Path $root 'build-win\bin' }
if (!$CargoTargetDirectory) { $CargoTargetDirectory = Join-Path $root 'build-win\desktop-installer-cargo' }
$EngineDirectory = [IO.Path]::GetFullPath($EngineDirectory)
$CargoTargetDirectory = [IO.Path]::GetFullPath($CargoTargetDirectory)
$desktop = Join-Path $root 'apps\desktop'
$stage = Join-Path $desktop 'src-tauri\resources\win-nvidia'
foreach ($name in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe')) {
    if (!(Test-Path -LiteralPath (Join-Path $EngineDirectory $name) -PathType Leaf)) {
        throw "Missing native engine $name; build the Windows NVIDIA engine first."
    }
}
& (Join-Path $PSScriptRoot 'test-windows-nvidia-package.ps1')
New-Item -Path $stage -ItemType Directory -Force | Out-Null
foreach ($name in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe')) {
    Copy-Item -LiteralPath (Join-Path $EngineDirectory $name) -Destination $stage -Force
}
foreach ($name in @('LICENSE','NOTICE','THIRD_PARTY_NOTICES.md')) {
    Copy-Item -LiteralPath (Join-Path $root $name) -Destination $stage -Force
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Verify-LocAvatar-Models.ps1') -Destination $stage -Force
$oldTarget = $env:CARGO_TARGET_DIR
$oldRelease = $env:LOCAVATAR_NVIDIA_RELEASE
Push-Location $desktop
try {
    $env:CARGO_TARGET_DIR = $CargoTargetDirectory
    $env:LOCAVATAR_NVIDIA_RELEASE = '1'
    & npm.cmd run tauri build -- --config src-tauri/tauri.nvidia.conf.json --bundles nsis --ci -- --locked
    if ($LASTEXITCODE -ne 0) { throw "Tauri installer build failed ($LASTEXITCODE)." }
} finally {
    $env:CARGO_TARGET_DIR = $oldTarget
    $env:LOCAVATAR_NVIDIA_RELEASE = $oldRelease
    Pop-Location
}
$bundle = Join-Path $CargoTargetDirectory 'release\bundle\nsis'
if (!(Test-Path $bundle -PathType Container)) { throw 'Unexpected Tauri output directory.' }
Get-ChildItem $bundle -File -Filter '*.exe' | ForEach-Object {
    $h = Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256
    Write-Output "$($h.Hash)  $($_.FullName)"
}
