$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$Db = "$Root\data\aerotwin.db"
$BackupDir = "$Root\data\backups"
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
$Ts = Get-Date -Format "yyyyMMdd_HHmmss"
if (Test-Path $Db) {
    Copy-Item $Db "$BackupDir\aerotwin_backup_$Ts.db"
    Write-Host "Backed up database to $BackupDir\aerotwin_backup_$Ts.db" -ForegroundColor Green
} else {
    Write-Host "Database file not found at $Db" -ForegroundColor Yellow
}
