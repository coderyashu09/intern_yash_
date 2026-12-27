$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$Port = 3000
$Busy = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
if ($Busy) {
    Write-Host "Port $Port is already in use (PID $($Busy[0].OwningProcess))." -ForegroundColor Yellow
} else {
    Set-Location "$Root\frontend"
    npm run start
}
