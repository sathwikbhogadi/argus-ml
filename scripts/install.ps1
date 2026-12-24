param([ValidateSet('cpu', 'cu126')][string]$Device = 'cpu')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
python -m venv .venv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$argusPython = '.\.venv\Scripts\python.exe'
& $argusPython -m pip install torch==2.9.1 --index-url "https://download.pytorch.org/whl/$Device"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $argusPython -m pip install -e '.[core,graph,api,dev]'
exit $LASTEXITCODE
