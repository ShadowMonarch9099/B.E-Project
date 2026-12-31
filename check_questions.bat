@echo off
cd /d "%~dp0backend"
.venv\Scripts\python.exe -m app.bench check
if errorlevel 1 pause
