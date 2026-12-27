$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
& "$Root\.venv\Scripts\python.exe" -m ml.data.audit
& "$Root\.venv\Scripts\python.exe" -m ml.data.eda
