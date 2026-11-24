$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    Write-Host 'Utworz srodowisko zgodnie z README.md: py -m venv .venv'
    exit 1
}
& $projectPython main.py
exit $LASTEXITCODE
