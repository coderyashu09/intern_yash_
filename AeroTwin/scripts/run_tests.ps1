$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
Set-Location $Root
& "$Root\.venv\Scripts\pytest.exe" -v tests
& "$Root\.venv\Scripts\ruff.exe" check backend ml tests
