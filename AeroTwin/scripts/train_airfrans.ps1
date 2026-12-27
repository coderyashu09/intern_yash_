$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
$Epochs = if ($args.Count -gt 0) { $args[0] } else { 35 }
& "$Root\.venv\Scripts\python.exe" -m ml.training.train_airfrans $Epochs
