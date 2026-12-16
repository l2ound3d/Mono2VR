$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
$Pointer = Join-Path $Project ".mono2vr-local-root"
if (Test-Path -LiteralPath $Pointer) {
    $Local = (Get-Content -LiteralPath $Pointer -Raw).Trim()
} else {
    $Local = Join-Path $Project ".local"
}
$Python = Join-Path $Local "venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "No Mono2VR venv at $Python. Run scripts\setup.ps1 first."
}
Set-Location $Project
$Mono2vrPython = $Python
$Mono2vrProject = $Project
