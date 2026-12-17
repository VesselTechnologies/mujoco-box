# Windows (PowerShell) version of install_piart.sh:  powershell -ExecutionPolicy Bypass -File scripts\install_piart.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$Site = if ($env:PIART_SITE) { $env:PIART_SITE } else { "https://d27t2uy3cz642x.cloudfront.net" }
if (-not (Test-Path .venv)) { uv sync }
uv pip install --python .venv --upgrade `
  "$Site/hackathon/vamscli-2.7.0-py3-none-any.whl" `
  "$Site/hackathon/hackathon_eval-0.1.0-py3-none-any.whl" `
  "$Site/hackathon/piart-0.3.0-py3-none-any.whl"
uv run piart --version
