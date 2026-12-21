$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
function Require($answer, $message) { if (!$answer) { throw $message } }
$config = Join-Path $root 'apps\desktop\src-tauri\tauri.nvidia.conf.json'
Require (Test-Path -LiteralPath $config -PathType Leaf) 'Missing side-by-side installer configuration'
$j = Get-Content -LiteralPath $config -Raw | ConvertFrom-Json
Require ($j.identifier -eq 'app.locraft.locavatar.nvidia') 'Installer would collide with existing LocAvatar'
Require ($j.bundle.windows.nsis.installMode -eq 'currentUser') 'Installer must not require machine-wide install'
Require ($j.bundle.windows.webviewInstallMode.type -eq 'offlineInstaller') 'WebView2 offline installer is absent'
$r = @($j.bundle.resources.PSObject.Properties.Value)
foreach ($name in @('vidu_generate.exe','vidu_worker.dll','vidu-tokenizer.exe','NOTICE','LICENSE','THIRD_PARTY_NOTICES.md')) {
    Require (@($r | Where-Object { $_ -eq "resources/win-nvidia/$name" }).Count -eq 1) "Required resource absent: $name"
}
$m = Get-Content (Join-Path $root 'apps\desktop\src-tauri\resources\model-manifest.json') -Raw | ConvertFrom-Json
Require ($m.revision -match '^[0-9a-f]{40}$') 'Model manifest uses an unpinned upstream revision'
foreach ($component in $m.components) { foreach ($f in $component.files) {
    Require ($f.sha256 -match '^[0-9a-f]{64}$') "Missing SHA256 for $($f.path)"
} }
Write-Output 'Windows NVIDIA installer contract: PASS'
