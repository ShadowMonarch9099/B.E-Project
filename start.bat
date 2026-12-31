@echo off
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
cd /d "%ROOT%"

echo ==========================================
echo   Starting Sakshya (DB + Backend + UI)
echo ==========================================
echo.

:: 1. Ensure Docker daemon is running
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready

echo Docker is not running. Attempting to launch Docker Desktop...
if not exist "C:\Program Files\Docker\Docker\Docker Desktop.exe" (
    echo [ERROR] Please start Docker Desktop manually and run this script again.
    pause
    exit /b 1
)
start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
echo Waiting for Docker Engine to become ready...
set /a DOCKER_TRIES=0

:wait_docker
ping -n 4 127.0.0.1 >nul
docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
set /a DOCKER_TRIES+=1
if !DOCKER_TRIES! GEQ 30 (
    echo [ERROR] Docker Engine did not start in time. Please open Docker Desktop and try again.
    pause
    exit /b 1
)
goto wait_docker

:docker_ready
echo [1/4] Docker is ready.

:: 2. Start PostgreSQL + pgvector container and wait until healthy
echo [2/4] Starting database container...
docker compose up -d db
if errorlevel 1 (
    echo [ERROR] Failed to start the database container.
    pause
    exit /b 1
)

echo Waiting for PostgreSQL to accept connections...
set /a DB_TRIES=0

:wait_db
docker compose exec -T db pg_isready -U sakshya -d sakshya >nul 2>&1
if not errorlevel 1 goto db_ready
ping -n 3 127.0.0.1 >nul
set /a DB_TRIES+=1
if !DB_TRIES! GEQ 30 (
    echo [ERROR] Database did not become ready in time.
    pause
    exit /b 1
)
goto wait_db

:db_ready
echo       Database is ready on 127.0.0.1:5433.

:: 3. Start FastAPI backend
echo [3/4] Launching Backend server (http://localhost:8000)...
start "Sakshya Backend (8000)" /D "%ROOT%backend" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --port 8000"

:: The answer model on this computer, unless backend\.env says SAKSHYA_LOCAL_LLM=off
findstr /r /c:"^SAKSHYA_LOCAL_LLM=off" "%ROOT%backend\.env" >nul 2>&1
if errorlevel 1 (
    echo       Launching the local answer model ^(http://127.0.0.1:8081^)...
    start "Sakshya Local Model (8081)" /D "%ROOT%backend" cmd /k ".venv\Scripts\python.exe -m app.llm serve"
)

:: 4. Start Next.js frontend
echo [4/4] Launching Frontend server (http://localhost:3000)...
start "Sakshya Frontend (3000)" /D "%ROOT%frontend" cmd /k "npm run dev"

echo.
echo All services launched! Opening http://localhost:3000 in 4 seconds...
ping -n 5 127.0.0.1 >nul
start "" "http://localhost:3000"
echo Done. Close the Backend/Frontend windows or run stop.bat to shut down.
exit /b 0
