[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$LibTorchRoot,
    [Parameter(Mandatory)][string]$FFmpegRoot,
    [Parameter(Mandatory)][string]$OutputDirectory
)
$ErrorActionPreference='Stop'
# Creates an internal-only local runtime from the same binaries validated on this lab PC.
# This is not a redistribution clearance and includes neither model files nor driver binaries.
$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root 'build-win'
$tmp = Join-Path $tools ('.runtime-pack-' + [guid]::NewGuid().ToString('N'))
$torchVersion = (Get-Content -LiteralPath (Join-Path $LibTorchRoot 'build-version') -Raw).Trim()
if ($torchVersion -ne '2.5.1+cu124') { throw 'Use the matching LibTorch 2.5.1+cu124 x64 build.' }
$torch = @(Get-ChildItem -LiteralPath (Join-Path $LibTorchRoot 'lib') -File -Filter '*.dll')
$torch = @($torch | Where-Object { $_.Name -notin @('nvcuda.dll','nvlddmkm.sys','vidu_worker.dll') })
foreach ($n in @('torch_cpu.dll','torch_cuda.dll','cudart64_12.dll','cudnn64_9.dll')) {
    if ($torch.Name -notcontains $n) { throw "LibTorch runtime is missing $n." }
}
$filespec = @(
    @('bin\ffmpeg.exe','ffmpeg.exe'),
    @('bin\ffprobe.exe','ffprobe.exe'),
    @('LICENSE','ffmpeg-GPL.txt'),
    @('README.txt','ffmpeg-build.txt')
)
New-Item -Path $tmp -ItemType Directory | Out-Null
try {
    foreach ($dll in $torch) { Copy-Item -LiteralPath $dll.FullName -Destination $tmp }
    foreach ($f in $filespec) {
        Copy-Item -LiteralPath (Join-Path $FFmpegRoot $f[0]) -Destination (Join-Path $tmp $f[1])
    }
    @("Internal lab staging only; do not redistribute outside the authorized project or permitted territories.",
        "Runtime: https://download.pytorch.org/libtorch/cu124/ ; $torchVersion",
        'PyTorch license: https://github.com/pytorch/pytorch/blob/v2.5.1/LICENSE',
        'CUDA 12.4 EULA: https://docs.nvidia.com/cuda/archive/12.4.0/pdf/EULA.pdf',
        'cuDNN licensing: https://developer.nvidia.com/cudnn/license',
        'FFmpeg build and corresponding source: see ffmpeg-build.txt and ffmpeg-GPL.txt',
        'NVIDIA driver and system fonts are not included.') | Set-Content -Encoding UTF8 (Join-Path $tmp 'runtime-provenance.txt')
    $records = @(Get-ChildItem -LiteralPath $tmp -File | Sort-Object Name | ForEach-Object {
        [pscustomobject]@{name=$_.Name; bytes=$_.Length; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}
    })
    [IO.File]::WriteAllText((Join-Path $tmp 'runtime-files.json'),(ConvertTo-Json -InputObject $records),[Text.UTF8Encoding]::new($false))
    New-Item -Path $OutputDirectory -ItemType Directory -Force | Out-Null
    $a = Join-Path $OutputDirectory 'LocAvatar-NVIDIA-Runtime-cu124.zip'
    if (Test-Path -LiteralPath $a) { throw "Runtime archive exists; use a fresh output directory: $a" }
    $names = @($records | ForEach-Object name) + 'runtime-files.json'
    & "$env:SystemRoot\System32\tar.exe" -a -c -f "$a.partial.zip" -C $tmp @names
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create runtime ZIP.' }
    Move-Item -LiteralPath "$a.partial.zip" -Destination $a
    $hash = (Get-FileHash -LiteralPath $a -Algorithm SHA256).Hash
    "$hash  $(Split-Path -Leaf $a)" | Set-Content -Encoding ASCII "$a.sha256"
    Write-Output "$hash  $a"
} finally {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse }
}
