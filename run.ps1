$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$interpreter = $env:LEARNING_AGENT_PYTHON
if (-not $interpreter) {
    if (Test-Path .venv\Scripts\python.exe) { $interpreter = ".venv\Scripts\python.exe" }
    else { $interpreter = "python" }
}
& $interpreter scripts/launch.py @args
exit $LASTEXITCODE
