# Verified one-command installation of LocAvatar NVIDIA v1.0.0 (zero Python).
[CmdletBinding()]
param(
    [ValidatePattern('^[a-fA-F0-9]{64}$')][string]$InstallerSha256 = '',
    [ValidatePattern('^[a-fA-F0-9]{64}$')][string]$RuntimeSha256 = ''
)
$ErrorActionPreference = 'Stop'
$installer = Join-Path $PSScriptRoot 'LocAvatar.NVIDIA_1.0.0_x64-setup.exe'
if (!(Test-Path -LiteralPath $installer -PathType Leaf)) {
    $installer = Join-Path $PSScriptRoot 'LocAvatar NVIDIA_1.0.0_x64-setup.exe'
}
$runtime = Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip'
$install = Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA'
if ($InstallerSha256) {
    if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $InstallerSha256) { throw "Release hash mismatch: $installer" }
}
if ($RuntimeSha256) {
    if ((Get-FileHash -LiteralPath $runtime -Algorithm SHA256).Hash -ne $RuntimeSha256) { throw "Release hash mismatch: $runtime" }
}
if ((Test-Path -LiteralPath $install) -and
    !(Test-Path -LiteralPath (Join-Path $install 'resources\win-nvidia\Verify-LocAvatar-Models.ps1') -PathType Leaf)) {
    throw 'Target directory is occupied by an unrecognized installation; no changes made.'
}
$p = Start-Process -FilePath $installer -ArgumentList "/S /D=$install" -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Windows installer did not finish ($($p.ExitCode))." }
$rtArgs = @{ InstallDirectory = $install; Archive = $runtime }
if ($RuntimeSha256) { $rtArgs.ArchiveSha256 = $RuntimeSha256 }
& (Join-Path $PSScriptRoot 'Install-LocAvatar-NVIDIA-Runtime.ps1') @rtArgs
Write-Output 'Installation complete. Launch LocAvatar NVIDIA from Start; the app will guide model provisioning.'
