$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"

Write-Host "Starting AeroTwin Backend (http://127.0.0.1:8000), Worker, and Frontend (http://127.0.0.1:3000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy Bypass", "-File `"$Root\scripts\start_backend.ps1`""
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy Bypass", "-File `"$Root\scripts\start_worker.ps1`""
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy Bypass", "-File `"$Root\scripts\start_frontend.ps1`""
Write-Host "All services launched in separate terminals. Docs at http://127.0.0.1:8000/docs" -ForegroundColor Green
