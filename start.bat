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

:: 4. Start the web app: built once, and again after the code changes
echo [4/4] Preparing the web app (http://localhost:3000)...
cd /d "%ROOT%frontend"
if not exist "node_modules" call npm ci
set "VERSION_NOW="
set "VERSION_BUILT="
for /f %%c in ('git rev-parse HEAD 2^>nul') do set "VERSION_NOW=%%c"
if exist ".next\built-from.txt" set /p VERSION_BUILT=<".next\built-from.txt"
if exist ".next\BUILD_ID" if defined VERSION_NOW if "!VERSION_NOW!"=="!VERSION_BUILT!" goto ui_built
echo       Building it, about half a minute...
call npm run build
if errorlevel 1 (
    echo [ERROR] The web app could not be built. See the message above.
    pause
    exit /b 1
)
>".next\built-from.txt" echo !VERSION_NOW!

:ui_built
start "Sakshya Web App (3000)" /D "%ROOT%frontend" cmd /k "npm run start"
cd /d "%ROOT%"

echo Waiting for Sakshya to answer...
set /a UI_TRIES=0

:wait_ui
curl -s -o nul -m 2 http://localhost:8000/api/health && curl -s -o nul -m 2 http://localhost:3000 && goto ui_ready
ping -n 3 127.0.0.1 >nul
set /a UI_TRIES+=1
if !UI_TRIES! LSS 60 goto wait_ui
echo [WARNING] Sakshya is taking longer than usual. The page will connect by itself when it is ready.

:ui_ready
start "" "http://localhost:3000"
echo Sakshya is open in your browser. Run stop.bat to shut it down.
exit /b 0
