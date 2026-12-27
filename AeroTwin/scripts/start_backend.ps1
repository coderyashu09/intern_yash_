$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
$Port = 8000
$Busy = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
if ($Busy) {
    Write-Host "Port $Port is already in use (PID $($Busy[0].OwningProcess))." -ForegroundColor Yellow
} else {
    Set-Location $Root
    & "$Root\.venv\Scripts\uvicorn.exe" backend.app.main:app --host 127.0.0.1 --port $Port
}
