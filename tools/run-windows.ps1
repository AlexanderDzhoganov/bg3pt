# Run the Vulkan executable with a private layer search path.
# Usage: .\run-windows.ps1 'D:\SteamLibrary\steamapps\common\Baldurs Gate 3\bin\bg3.exe'
param([string] $Game, [switch] $Check)
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess) { throw 'Use 64-bit PowerShell.' }
if (-not $Game -or [IO.Path]::GetFileName($Game) -ine 'bg3.exe' -or
    -not (Test-Path -LiteralPath $Game -PathType Leaf)) {
    throw 'Pass the full path to the Vulkan game executable, bin\bg3.exe.'
}
$exe = Get-Item -LiteralPath $Game
$dir = $env:BG3PT_BIN
if (-not $dir) {
    $dir = $PSScriptRoot
    if (-not (Test-Path -LiteralPath (Join-Path $dir 'bg3pt.dll'))) {
        $dir = Join-Path $PSScriptRoot '..\build\windows'
    }
}
$dir = (Get-Item -LiteralPath $dir).FullName
if ($dir.Contains(';')) { throw 'The Vulkan layer path cannot contain a semicolon.' }
$shaders = @('resolve', 'refine', 'continuation', 'forward', 'particle', 'indirect', 'gi_prepare', 'gi_finish', 'unpack', 'gather', 'coverage_uv', 'coverage_projected', 'coverage_map', 'albedo_map', 'instances', 'terrain', 'ground', 'ground_array', 'panel', 'foliage', 'stone', 'material',
             'sheet', 'projector', 'sky', 'celestial', 'scene_copy', 'solar_mask', 'meter', 'scatter', 'atmosphere', 'aerial', 'cloud', 'cloud_filter', 'emitters', 'volume_gi', 'volume', 'volume_medium', 'volume_smooth', 'volume_filter',
             'guides', 'inspect', 'probe', 'detail', 'reference', 'transport', 'volume_probe', 'blockers')
$files = @('bg3pt.json', 'bg3pt.dll') + @($shaders | ForEach-Object { "shaders\$_.spv" })
foreach ($name in $files) {
    $item = Get-Item -LiteralPath (Join-Path $dir $name) -ErrorAction SilentlyContinue
    if (-not $item -or $item.PSIsContainer -or $item.Length -eq 0) {
        throw "The BG3PT installation is missing $name."
    }
}
if ($Check) {
    Write-Output "Found $($exe.FullName) and the BG3PT release files in $dir."
    return
}
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Start BG3PT from a regular PowerShell window. Vulkan ignores user layer paths when elevated.'
}
$gameArgs = foreach ($arg in $args) {
    # Preserve whitespace, backslashes preceding quotes and trailing slashes.
    '"' + (([string]$arg -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
}
$info = New-Object System.Diagnostics.ProcessStartInfo
$info.FileName = $exe.FullName
$info.WorkingDirectory = $exe.DirectoryName
$info.UseShellExecute = $false
$info.Arguments = $gameArgs -join ' '
$vars = $info.EnvironmentVariables
$vars['BG3PT_BIN'] = $dir
if (-not $vars['BG3PT_DATA']) { $vars['BG3PT_DATA'] = Join-Path $env:LOCALAPPDATA 'BG3PT' }
foreach ($key in @('BG3PT_RT', 'BG3PT_RR', 'BG3PT_CULL')) {
    if (-not $vars[$key]) { $vars[$key] = '1' }
}
$search = if ($vars['VK_LAYER_PATH']) { 'VK_LAYER_PATH' } else { 'VK_ADD_LAYER_PATH' }
foreach ($entry in @(@($search, $dir), @('VK_INSTANCE_LAYERS', 'VK_LAYER_BG3PT_lighting'))) {
    $key, $value = $entry
    if ($vars[$key]) { $value += ';' + $vars[$key] }
    $vars[$key] = $value
}
$null = [IO.Directory]::CreateDirectory($vars['BG3PT_DATA'])
$process = [Diagnostics.Process]::Start($info)
Write-Output "BG3 ($($process.Id)) launched with BG3PT. Log file $(Join-Path $vars['BG3PT_DATA'] 'bg3pt.log')"
$process.Dispose()
