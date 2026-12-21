# Optional cleanup for files installed separately from the Tauri/NSIS installer.
# Run after closing the Beta app and before its uninstaller.
[CmdletBinding(SupportsShouldProcess)]
param([string]$InstallDirectory=(Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA Beta'))
$ErrorActionPreference = 'Stop'
$base=[IO.Path]::GetFullPath($InstallDirectory).TrimEnd('\')
$dir=Join-Path $base 'resources\win-nvidia'
$manifest=Join-Path $dir '.locavatar-runtime-files.json'
if (!(Test-Path -LiteralPath $manifest -PathType Leaf)) { throw 'No installed CUDA runtime receipt found; no files removed.' }
for ($folder = Get-Item -LiteralPath $dir; $folder; $folder = $folder.Parent) {
    if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing to update a redirected install directory.' }
}
$left=0
$record = ConvertFrom-Json -InputObject (Get-Content -LiteralPath $manifest -Raw)
# Windows PowerShell 5.1 sometimes serialized the initial test receipt as {value,Count}.
if ($record -isnot [array] -and $record.PSObject.Properties['value'] -and $record.value -is [array]) {
    $record = $record.value
}
foreach ($f in $record) {
    if (($f.name -notmatch '^[a-zA-Z0-9_.-]+\.dll$' -and $f.name -notin @('ffmpeg.exe','ffprobe.exe','ffmpeg-GPL.txt','ffmpeg-build.txt','runtime-provenance.txt')) -or
       $f.name -ieq 'vidu_worker.dll') { throw 'Unrecognized runtime receipt.' }
    $p=Join-Path $dir $f.name
    if (!(Test-Path -LiteralPath $p -PathType Leaf)) {continue}
    if ((Get-Item -LiteralPath $p).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing to remove a redirected file.' }
    if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $f.sha256) {
        $left++
        Write-Warning "Kept changed file: $p"
        continue
    }
    if ($PSCmdlet.ShouldProcess($p,'Remove verified app-local runtime file')) {Remove-Item -LiteralPath $p}
}
if (!$left -and $PSCmdlet.ShouldProcess($manifest,'Remove installation receipt')) { Remove-Item -LiteralPath $manifest }
