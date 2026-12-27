$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
& "$Root\.venv\Scripts\python.exe" -m ml.evaluation.nasa_validation
