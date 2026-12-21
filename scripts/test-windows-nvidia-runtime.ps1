# End-to-end file-system contract on a tiny synthetic archive. Never loads any executable/DLL.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$folder = Join-Path ([IO.Path]::GetTempPath()) ('LocAvatarRuntimeTest-' + [guid]::NewGuid().ToString('N'))
$src = Join-Path $folder 'source'
$installed = Join-Path $folder 'installed'
$engine = Join-Path $installed 'resources\win-nvidia'
$zip = Join-Path $folder 'archive.zip'
New-Item $src,$engine -ItemType Directory -Force | Out-Null
try {
    $markers = @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe','Verify-LocAvatar-Models.ps1')
    foreach ($n in $markers) { Set-Content -LiteralPath (Join-Path $engine $n) -Value 'test fixture' }
    Set-Content -LiteralPath (Join-Path $engine 'user-file.txt') -Value 'must persist'
    $names = @('torch_cpu.dll','torch_cuda.dll','cudart64_12.dll','cudnn64_9.dll','ffmpeg.exe','ffprobe.exe')
    $items = foreach ($n in $names) {
        $f = Join-Path $src $n
        Set-Content -LiteralPath $f -Value "$n fake bytes"
        [pscustomobject]@{name=$n;bytes=(Get-Item -LiteralPath $f).Length;sha256=(Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash}
    }
    ConvertTo-Json -InputObject @($items) | Set-Content -LiteralPath (Join-Path $src 'runtime-files.json') -Encoding UTF8
    [IO.Compression.ZipFile]::CreateFromDirectory($src,$zip)
    $install = Join-Path $PSScriptRoot 'Install-LocAvatar-NVIDIA-Runtime.ps1'
    $remove = Join-Path $PSScriptRoot 'Remove-LocAvatar-NVIDIA-Runtime.ps1'
    try {
        & $install -InstallDirectory $installed -Archive $zip -ArchiveSha256 ('0'*64)
        throw 'Unverified ZIP unexpectedly installed.'
    } catch {
        if ($_.Exception.Message -notmatch 'SHA-256 does not match') { throw }
    }
    $sha = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    & $install -InstallDirectory $installed -Archive $zip -ArchiveSha256 $sha
    foreach ($item in $items) {
        $p = Join-Path $engine $item.name
        if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $item.sha256) {throw "Wrong installed file $($item.name)"}
    }
    & $remove -InstallDirectory $installed
    foreach ($name in $names) {if (Test-Path -LiteralPath (Join-Path $engine $name)) {throw "Runtime was not removed: $name"}}
    foreach ($name in $markers + 'user-file.txt') {if (!(Test-Path -LiteralPath (Join-Path $engine $name))) {throw "Removed an unrelated file: $name"}}
    if (Test-Path -LiteralPath (Join-Path $engine '.locavatar-runtime-files.json')) {throw 'Old receipt left behind'}
    Write-Output 'Windows PowerShell runtime install/uninstall contract: PASS'
} finally { Remove-Item -LiteralPath $folder -Recurse }
