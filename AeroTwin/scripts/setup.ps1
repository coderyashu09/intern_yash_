# AeroTwin Windows Environment Setup Script
$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
Set-Location $Root

Write-Host "1. Checking Python venv..." -ForegroundColor Cyan
if (-not (Test-Path "$Root\.venv\Scripts\python.exe")) {
    uv venv "$Root\.venv" --python 3.12
}

Write-Host "2. Syncing Python dependencies..." -ForegroundColor Cyan
uv pip install --python "$Root\.venv\Scripts\python.exe" -r "$Root\requirements.txt"

Write-Host "3. Installing Frontend npm packages..." -ForegroundColor Cyan
Push-Location "$Root\frontend"
npm install
Pop-Location

Write-Host "4. Initializing database and syncing dataset/model metadata..." -ForegroundColor Cyan
$env:PYTHONPATH = $Root
& "$Root\.venv\Scripts\python.exe" -c "from backend.database.session import init_db, SessionLocal; from backend.database.seed import ensure_roles, sync_datasets_and_models_from_disk; init_db(); db=SessionLocal(); ensure_roles(db); sync_datasets_and_models_from_disk(db); db.close(); print('DB initialized.')"

Write-Host "Setup complete. Run scripts\start_all.ps1 or initialize admin via: python -m backend.database.seed" -ForegroundColor Green
