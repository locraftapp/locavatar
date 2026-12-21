# Verifies local model assets without writing or executing any model file.
param(
    [string]$ModelRoot = $(if ($env:LOCAVATAR_MODEL_ROOT) {$env:LOCAVATAR_MODEL_ROOT} else {Join-Path $env:APPDATA 'LocAvatar NVIDIA Beta\models'}),
    [string]$Manifest = (Join-Path (Split-Path -Parent $PSScriptRoot) 'model-manifest.json'),
    [switch]$Voice, [switch]$Upscale
)
$ErrorActionPreference = 'Stop'
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
if ($m.revision -notmatch '^[0-9a-f]{40}$') { throw 'Model manifest does not specify a fixed revision.' }
$root = [IO.Path]::GetFullPath($ModelRoot).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
$checked = 0
$invalid = [Collections.Generic.List[string]]::new()
foreach ($c in $m.components) {
    if (!$c.required -and !($Voice -and $c.id -eq "voice_input") -and !($Upscale -and $c.id -eq "upscale")) { continue }
    foreach ($f in $c.files) {
        if ($f.path -match '(^|[/\\])\.\.($|[/\\])' -or [IO.Path]::IsPathRooted($f.path) -or
            $f.sha256 -notmatch '^[0-9a-f]{64}$') { throw "Malformed manifest entry: $($f.path)" }
        $p = Join-Path $root $f.path
        if (!(Test-Path -LiteralPath $p -PathType Leaf) -or
            (Get-Item -LiteralPath $p).Length -ne [long]$f.size -or
            (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $f.sha256) {
            $invalid.Add($f.path)
        } else { $checked++ }
    }
}
if ($invalid.Count) {
    $invalid | Write-Output
    throw "$($invalid.Count) missing or damaged file(s). Move the listed files aside, then download them again from the app. No files were changed."
}
Write-Output "Verified $checked files against $($m.repo)@$($m.revision)"
