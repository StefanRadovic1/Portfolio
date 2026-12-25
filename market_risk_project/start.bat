@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run install.bat first. & pause & exit /b 1)
if not exist "artifacts\metadata.json" (echo Run install.bat first. & pause & exit /b 1)
start "Market Risk API - close this window to stop" cmd /k ".venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000"
timeout /t 4 /nobreak >nul
".venv\Scripts\python.exe" -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
pause
