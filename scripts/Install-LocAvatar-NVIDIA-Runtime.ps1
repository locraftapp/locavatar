[CmdletBinding()]
param(
    [string]$InstallDirectory = (Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA'),
    [string[]]$Archive = @(),
    [string]$ArchiveSha256 = ''
)
$ErrorActionPreference = 'Stop'
if ($Archive.Count -eq 0) {
    $cu128 = @(
        (Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip'),
        (Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip')
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
    if ($cu128.Count -gt 0) {
        $Archive = $cu128
    } else {
        $Archive = @(Join-Path $PSScriptRoot 'LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip')
    }
}
$dir = Join-Path ([IO.Path]::GetFullPath($InstallDirectory)) 'resources\win-nvidia'
foreach ($marker in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe','Verify-LocAvatar-Models.ps1')) {
    if (!(Test-Path -LiteralPath (Join-Path $dir $marker) -PathType Leaf)) { throw 'Install LocAvatar NVIDIA first; this is not a recognized installation.' }
}
for ($folder = Get-Item -LiteralPath $dir; $folder; $folder = $folder.Parent) {
    if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing to update a redirected install directory.' }
}
# Do not leave a mix of two runtimes while an app/engine is running.
if (Get-Process -Name 'locavatar-desktop','vidu_generate','h3_stream_daemon','wearact_native','loxi_native' -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith([IO.Path]::GetFullPath($InstallDirectory).TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase) }) {
    throw 'Close LocAvatar NVIDIA and its engines before installing the runtime.'
}
if ($ArchiveSha256 -and $Archive.Count -eq 1 -and (Get-FileHash -LiteralPath $Archive[0] -Algorithm SHA256).Hash -ne $ArchiveSha256) {
    throw 'Runtime archive SHA-256 does not match the recorded release checksum.'
}
Add-Type -AssemblyName System.IO.Compression.FileSystem

$receiptPath = Join-Path $dir '.locavatar-runtime-files.json'
$receiptMap = @{}
if (Test-Path -LiteralPath $receiptPath -PathType Leaf) {
    $prev = ConvertFrom-Json -InputObject (Get-Content -LiteralPath $receiptPath -Raw)
    if ($prev -isnot [array] -and $prev.PSObject.Properties['value'] -and $prev.value -is [array]) { $prev = $prev.value }
    foreach ($item in @($prev)) {
        if ($item -and $item.name) { $receiptMap[$item.name] = $item }
    }
}

$totalInstalled = 0
foreach ($arcPath in $Archive) {
    $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $arcPath).Path)
    $tmp = Join-Path $dir ('.runtime-stage-' + [guid]::NewGuid().ToString('N'))
    try {
        $manifest = $zip.GetEntry('runtime-files.json')
        if (!$manifest -or $manifest.Length -gt 65536) { throw "Invalid runtime archive manifest in $arcPath." }
        $r = [IO.StreamReader]::new($manifest.Open())
        try { $files = ConvertFrom-Json -InputObject $r.ReadToEnd() } finally { $r.Dispose() }
        if ($files -isnot [array] -and $files.PSObject.Properties['value'] -and $files.value -is [array]) { $files = $files.value }
        $allowText = @('ffmpeg-GPL.txt','ffmpeg-build.txt','runtime-provenance.txt')
        $names = @($files | ForEach-Object { $_.name })
        if (@($names | Sort-Object -Unique).Count -ne $names.Count) { throw "Duplicate runtime filenames in $arcPath." }
        $hasCuda = ($names -contains 'cudart64_12.dll') -and ($names -contains 'cudnn64_9.dll')
        $hasTorch = ($names -contains 'torch_cpu.dll') -and ($names -contains 'torch_cuda.dll')
        if (!$hasCuda -and !$hasTorch) { throw "Unrecognized runtime archive contents in $arcPath." }
        New-Item -Path $tmp -ItemType Directory | Out-Null
        foreach ($f in $files) {
            if ($f.name -notmatch '^[a-zA-Z0-9_.-]+\.dll$' -and $f.name -notin (@('ffmpeg.exe','ffprobe.exe')+$allowText)) { throw "Unexpected runtime filename: $($f.name)" }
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
        foreach ($f in $files) {
            Move-Item -LiteralPath (Join-Path $tmp $f.name) -Destination (Join-Path $dir $f.name) -Force
            $receiptMap[$f.name] = [pscustomobject]@{name=$f.name; bytes=[long]$f.bytes; sha256=$f.sha256}
            $totalInstalled++
        }
    } finally {
        $zip.Dispose()
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse }
    }
}
$receipt = @($receiptMap.Keys | Sort-Object | ForEach-Object { $receiptMap[$_] })
[IO.File]::WriteAllText($receiptPath, (ConvertTo-Json -InputObject $receipt), [Text.UTF8Encoding]::new($false))
Write-Output "Verified and installed $totalInstalled app-local runtime files under $dir"
