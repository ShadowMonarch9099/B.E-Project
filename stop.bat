@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

echo ==========================================
echo   Stopping Sakshya (UI + Backend + DB)
echo ==========================================
echo.

echo [1/2] Stopping Frontend (3000), Backend (8000) and local model (8081)...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 3000,8000,8081 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"

echo [2/2] Stopping database container...
docker compose down >nul 2>&1

echo.
echo All Sakshya servers stopped.
pause
