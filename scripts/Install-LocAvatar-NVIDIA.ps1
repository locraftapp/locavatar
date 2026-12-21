# Verified one-command installation of a split Windows NVIDIA Beta release.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$InstallerSha256,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$RuntimeSha256
)
$ErrorActionPreference = 'Stop'
$installer = Join-Path $PSScriptRoot 'LocAvatar NVIDIA Beta_0.1.3_x64-setup.exe'
$runtime = Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-cu124.zip'
$install = Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA Beta'
foreach ($a in @(@($installer,$InstallerSha256), @($runtime,$RuntimeSha256))) {
    if ((Get-FileHash -LiteralPath $a[0] -Algorithm SHA256).Hash -ne $a[1]) { throw "Release hash mismatch: $($a[0])" }
}
if ((Test-Path -LiteralPath $install) -and
    !(Test-Path -LiteralPath (Join-Path $install 'resources\win-nvidia\Verify-LocAvatar-Models.ps1') -PathType Leaf)) {
    throw 'Beta target directory is occupied by an unrecognized installation; no changes made.'
}
$p = Start-Process -FilePath $installer -ArgumentList "/S /D=$install" -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Windows installer did not finish ($($p.ExitCode))." }
& (Join-Path $PSScriptRoot 'Install-LocAvatar-NVIDIA-Runtime.ps1') -InstallDirectory $install -Archive $runtime -ArchiveSha256 $RuntimeSha256
Write-Output 'Installation complete. Launch LocAvatar NVIDIA Beta from Start; the app will guide model provisioning.'
