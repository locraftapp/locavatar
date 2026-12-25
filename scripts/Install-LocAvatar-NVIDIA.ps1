# Verified one-command installation of LocAvatar NVIDIA v1.0.1 (CUDA 12.8 / cuDNN 9.10.2 / LibTorch 2.7.1+cu128, RTX 30/40/50 sm_80-sm_120, zero Python).
[CmdletBinding()]
param(
    [ValidatePattern('^$|^[a-fA-F0-9]{64}$')][string]$InstallerSha256 = '',
    [ValidatePattern('^$|^[a-fA-F0-9]{64}$')][string]$CudaRuntimeSha256 = '',
    [ValidatePattern('^$|^[a-fA-F0-9]{64}$')][string]$TorchRuntimeSha256 = '',
    [ValidatePattern('^$|^[a-fA-F0-9]{64}$')][string]$RuntimeSha256 = ''
)
$ErrorActionPreference = 'Stop'
$installer = Join-Path $PSScriptRoot 'LocAvatar.NVIDIA_1.0.1_x64-setup.exe'
if (!(Test-Path -LiteralPath $installer -PathType Leaf)) {
    $installer = Join-Path $PSScriptRoot 'LocAvatar NVIDIA_1.0.1_x64-setup.exe'
}
if (!(Test-Path -LiteralPath $installer -PathType Leaf)) {
    throw "Installer not found in $PSScriptRoot (expected LocAvatar.NVIDIA_1.0.1_x64-setup.exe)."
}
$cudaZip = Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip'
$torchZip = Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip'
$install = Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA'

if ($InstallerSha256) {
    if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $InstallerSha256) { throw "Release hash mismatch: $installer" }
}
if ($CudaRuntimeSha256) {
    if ((Get-FileHash -LiteralPath $cudaZip -Algorithm SHA256).Hash -ne $CudaRuntimeSha256) { throw "Release hash mismatch: $cudaZip" }
}
if ($TorchRuntimeSha256) {
    if ((Get-FileHash -LiteralPath $torchZip -Algorithm SHA256).Hash -ne $TorchRuntimeSha256) { throw "Release hash mismatch: $torchZip" }
}
if ((Test-Path -LiteralPath $install) -and
    !(Test-Path -LiteralPath (Join-Path $install 'resources\win-nvidia\Verify-LocAvatar-Models.ps1') -PathType Leaf)) {
    throw 'Target directory is occupied by an unrecognized installation; no changes made.'
}
$p = Start-Process -FilePath $installer -ArgumentList "/S /D=$install" -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Windows installer did not finish ($($p.ExitCode))." }

$rtScript = Join-Path $PSScriptRoot 'Install-LocAvatar-NVIDIA-Runtime.ps1'
if ((Test-Path -LiteralPath $cudaZip -PathType Leaf) -and (Test-Path -LiteralPath $torchZip -PathType Leaf)) {
    $a1 = @{ InstallDirectory = $install; Archive = $cudaZip }
    if ($CudaRuntimeSha256) { $a1.ArchiveSha256 = $CudaRuntimeSha256 }
    & $rtScript @a1
    $a2 = @{ InstallDirectory = $install; Archive = $torchZip }
    if ($TorchRuntimeSha256) { $a2.ArchiveSha256 = $TorchRuntimeSha256 }
    & $rtScript @a2
} else {
    $legacy = Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip'
    if (!(Test-Path -LiteralPath $legacy -PathType Leaf)) {
        throw "Missing runtime archives in $PSScriptRoot (expected LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip and LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip)."
    }
    $rtArgs = @{ InstallDirectory = $install; Archive = $legacy }
    if ($RuntimeSha256) { $rtArgs.ArchiveSha256 = $RuntimeSha256 }
    & $rtScript @rtArgs
}
Write-Output 'Installation complete. Launch LocAvatar NVIDIA from Start; the app will guide model provisioning.'
