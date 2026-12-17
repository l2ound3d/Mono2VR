# Build the native Mono2VR window. Rust only: the UI is static HTML.
# Cargo, its registry, and temp files stay under the project .local folder.
# When this repo is D:\_CursorProjects\Mono2VR those folders are:
#   D:\_CursorProjects\Mono2VR\.local\cargo-target
#   D:\_CursorProjects\Mono2VR\.local\cargo-home
#   D:\_CursorProjects\Mono2VR\.local\tmp
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Local = Join-Path $Root ".local"
$CargoTarget = Join-Path $Local "cargo-target"
$CargoHome = Join-Path $Local "cargo-home"
$Temp = Join-Path $Local "tmp"

function Test-SystemDrive([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path)
    if ($full.Length -ge 2 -and $full[1] -eq ':') {
        $system = $env:SystemDrive
        if (-not $system) { $system = ([char]67).ToString() + ":" }
        $drive = $full.Substring(0, 1)
        if ($drive.Equals($system.Substring(0, 1), [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

if (Test-SystemDrive $Local) {
    throw "Refusing to write the desktop build onto the system drive. Move the project off that drive."
}

$Rustc = Get-Command rustc -ErrorAction SilentlyContinue
if (-not $Rustc) {
    throw "Rust is not on PATH. Install Rust 1.89 or newer, then run this script again."
}
$RustcVersion = & rustc --version
if ($RustcVersion -match 'rustc (\d+)\.(\d+)') {
    $Major = [int]$Matches[1]
    $Minor = [int]$Matches[2]
    if ($Major -lt 1 -or ($Major -eq 1 -and $Minor -lt 89)) {
        throw "Rust $RustcVersion is too old. This desktop build needs Rust 1.89 or newer."
    }
}

New-Item -ItemType Directory -Force -Path $CargoTarget, $CargoHome, $Temp | Out-Null
$env:CARGO_TARGET_DIR = $CargoTarget
$env:CARGO_HOME = $CargoHome
$env:TEMP = $Temp
$env:TMP = $Temp

Write-Host "CARGO_TARGET_DIR=$env:CARGO_TARGET_DIR"
Write-Host "CARGO_HOME=$env:CARGO_HOME"
Write-Host "TEMP=$env:TEMP"

Push-Location (Join-Path $Root "desktop\src-tauri")
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
} finally {
    Pop-Location
}

$Built = Join-Path $CargoTarget "release\Mono2VR.exe"
if (-not (Test-Path -LiteralPath $Built)) {
    throw "Build did not produce $Built"
}
Copy-Item -LiteralPath $Built -Destination (Join-Path $Root "Mono2VR.exe") -Force

$Launcher = Join-Path $Root "Mono2VR.bat"
@'
@echo off
set "ROOT=%~dp0"
if exist "%ROOT%Mono2VR.exe" (
  start "" "%ROOT%Mono2VR.exe"
  exit /b 0
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\run-gui.ps1" %*
'@ | Set-Content -LiteralPath $Launcher -Encoding ascii

Write-Host "Wrote $(Join-Path $Root 'Mono2VR.exe')"
