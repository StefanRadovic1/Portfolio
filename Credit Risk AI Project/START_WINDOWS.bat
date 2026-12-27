@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Preparing Python environment...
  py -3.12 -m venv .venv
  if errorlevel 1 python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" goto :failed
if not exist ".venv\installed.ok" (
  echo Installing project dependencies. This may take a few minutes.
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :failed
  echo ready> ".venv\installed.ok"
)
".venv\Scripts\python.exe" launch.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Setup or application failed. Send the error message to troubleshooting.
pause
exit /b 1
