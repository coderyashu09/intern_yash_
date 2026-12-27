$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
& "$Root\.venv\Scripts\python.exe" -m ml.training.train_burgers standard
& "$Root\.venv\Scripts\python.exe" -m ml.training.train_cylinder standard
& "$Root\.venv\Scripts\python.exe" -m ml.training.train_cavity
