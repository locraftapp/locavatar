param(
    [string]$Arch = 'gfx1100;gfx1101;gfx1102;gfx1151',
    [switch]$Fresh,
    [switch]$SkipTokenizer
)

$ErrorActionPreference = 'Stop'
$env:VSLANG = '1033'

$projectDir = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$installation) { throw 'Visual Studio 2022 with x64 C++ tools is required.' }

if (!$env:HIP_PATH) {
    if ($env:HIP_PATH_62) { $env:HIP_PATH = $env:HIP_PATH_62 }
    elseif (Test-Path 'C:\Program Files\AMD\ROCm\6.2') { $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\6.2' }
    else { throw 'HIP_PATH must point to the AMD Windows ROCm HIP SDK.' }
}
$hipRoot = $env:HIP_PATH.TrimEnd('\', '/').Replace('\', '/')
$env:HIP_PATH = $hipRoot

Import-Module (Join-Path $installation 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $installation -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null

$vsNinja = Join-Path $installation 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
$hipBin = Join-Path $env:HIP_PATH 'bin'
$env:PATH = "$vsNinja;$hipBin;$cargoBin;$env:PATH"

$buildDir = Join-Path $projectDir 'build\windows-amd'
if ($Fresh -and (Test-Path $buildDir)) {
    Remove-Item -Recurse -Force $buildDir
}

Push-Location $projectDir
try {
    $cmakeArgs = @(
        '-S', $projectDir,
        '-B', $buildDir,
        '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        '-DLOCAVATAR_BACKEND=amd',
        "-DCMAKE_HIP_COMPILER=$hipRoot/bin/clang++.exe",
        "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$hipRoot",
        "-DCMAKE_PREFIX_PATH=$hipRoot",
        '-DHIP_PLATFORM=amd',
        "-DCMAKE_HIP_ARCHITECTURES=$Arch"
    )
    if ($SkipTokenizer) {
        $cmakeArgs += '-DLOCAVATAR_BUILD_TOKENIZER=OFF'
    }
    Write-Host "Configuring LocAvatar Windows AMD ($Arch)..."
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)." }

    Write-Host "Building LocAvatar Windows AMD ($Arch)..."
    & cmake --build $buildDir
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)." }

    Write-Host "Build succeeded: $buildDir\bin\vidu_generate.exe"
} finally {
    Pop-Location
}
