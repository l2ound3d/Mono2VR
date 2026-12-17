@echo off
set "ROOT=%~dp0"
if exist "%ROOT%Mono2VR.exe" (
  start "" "%ROOT%Mono2VR.exe"
  exit /b 0
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\run-gui.ps1" %*
