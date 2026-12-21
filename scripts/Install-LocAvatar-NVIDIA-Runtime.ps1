[CmdletBinding()]
param(
    [string]$InstallDirectory = (Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA Beta'),
    [string]$Archive = (Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-cu124.zip'),
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ArchiveSha256
)
$ErrorActionPreference = 'Stop'
$dir = Join-Path ([IO.Path]::GetFullPath($InstallDirectory)) 'resources\win-nvidia'
foreach ($marker in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe','Verify-LocAvatar-Models.ps1')) {
    if (!(Test-Path -LiteralPath (Join-Path $dir $marker) -PathType Leaf)) { throw 'Install LocAvatar NVIDIA Beta first; this is not a recognized Beta installation.' }
}
for ($folder = Get-Item -LiteralPath $dir; $folder; $folder = $folder.Parent) {
    if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing to update a redirected install directory.' }
}
# Do not leave a mix of two runtimes while an app/engine is running.
if (Get-Process -Name 'locavatar-desktop','vidu_generate' -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith([IO.Path]::GetFullPath($InstallDirectory).TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase) }) {
    throw 'Close LocAvatar NVIDIA Beta and its engine before installing the runtime.'
}
if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $ArchiveSha256) {
    throw 'Runtime archive SHA-256 does not match the locally recorded release checksum.'
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).Path)
$tmp = Join-Path $dir ('.runtime-stage-' + [guid]::NewGuid().ToString('N'))
try {
    $manifest = $zip.GetEntry('runtime-files.json')
    if (!$manifest -or $manifest.Length -gt 32768) { throw 'Invalid runtime archive manifest.' }
    $r = [IO.StreamReader]::new($manifest.Open())
    try { $files = ConvertFrom-Json -InputObject $r.ReadToEnd() } finally { $r.Dispose() }
    $allowText = @('ffmpeg-GPL.txt','ffmpeg-build.txt','runtime-provenance.txt')
    $names = @($files | ForEach-Object { $_.name })
    if (@($names | Sort-Object -Unique).Count -ne $names.Count) { throw 'Duplicate runtime filenames.' }
    foreach ($required in @('torch_cpu.dll','torch_cuda.dll','cudart64_12.dll','cudnn64_9.dll','ffmpeg.exe','ffprobe.exe')) {
        if ($names -notcontains $required) { throw "Runtime archive is missing $required." }
    }
    New-Item -Path $tmp -ItemType Directory | Out-Null
    foreach ($f in $files) {
        if ($f.name -notmatch '^[a-zA-Z0-9_.-]+\.dll$' -and $f.name -notin (@('ffmpeg.exe','ffprobe.exe')+$allowText)) { throw 'Unexpected runtime filename.' }
        if ($f.name -ieq 'vidu_worker.dll') { throw 'Runtime may not replace the app engine.' }
        $entry = $zip.GetEntry($f.name)
        if (!$entry -or $entry.Length -ne [long]$f.bytes) { throw "Missing or truncated file: $($f.name)" }
        $dest = Join-Path $dir $f.name
        $existing = Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue
        if ($existing -and ($existing.PSIsContainer -or ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint))) { throw "Unsafe existing destination: $dest" }
        $staged = Join-Path $tmp $f.name
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$staged,$false)
        if ((Get-FileHash -LiteralPath $staged -Algorithm SHA256).Hash -ne $f.sha256) { throw "Runtime file hash mismatch: $($f.name)" }
    }
    foreach ($f in $files) { Move-Item -LiteralPath (Join-Path $tmp $f.name) -Destination (Join-Path $dir $f.name) -Force }
    $receipt = @(foreach ($f in $files) {
        [pscustomobject]@{name=$f.name; bytes=[long]$f.bytes; sha256=$f.sha256}
    })
    [IO.File]::WriteAllText((Join-Path $dir ".locavatar-runtime-files.json"),(ConvertTo-Json -InputObject $receipt),[Text.UTF8Encoding]::new($false))
    Write-Output "Verified and installed $($files.Count) app-local runtime files under $dir"
} finally {
    $zip.Dispose()
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse }
}
