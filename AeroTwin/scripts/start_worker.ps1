$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
Set-Location $Root
& "$Root\.venv\Scripts\python.exe" -m backend.workers.training_worker
