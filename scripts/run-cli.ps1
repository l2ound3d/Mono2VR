# Pass every argument through verbatim.
# A parameter block would make this an advanced function, and PowerShell would
# then reject -i and -o as ambiguous (-InformationAction/-InformationVariable,
# -OutVariable/-OutBuffer). $args is captured before the helper script runs.
$ErrorActionPreference = "Stop"
$cliArgs = @($args)
. "$PSScriptRoot\resolve-python.ps1"
& $Mono2vrPython -m mono2vr.cli @cliArgs
exit $LASTEXITCODE
