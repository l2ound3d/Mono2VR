param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\resolve-python.ps1"
& $Mono2vrPython -m mono2vr.cli @CliArgs
exit $LASTEXITCODE
