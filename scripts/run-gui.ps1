$ErrorActionPreference = "Stop"
. "$PSScriptRoot\resolve-python.ps1"
& $Mono2vrPython -m mono2vr
exit $LASTEXITCODE
