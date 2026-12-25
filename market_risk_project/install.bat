@echo off
setlocal
cd /d "%~dp0"
echo === Market Risk Lab ===
python --version || (echo Python is not on PATH. Open Anaconda Prompt and run install.bat there. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" python -m venv .venv || goto fail
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto fail
echo Installing CPU PyTorch. This can take several minutes.
"%PY%" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
if not exist .env copy .env.example .env >nul
echo Training models and generating risk results...
"%PY%" -m riskapp.pipeline || goto fail
"%PY%" -m pytest -q || goto fail
echo.
echo Installation complete. Optional: edit .env to add your OpenAI API key.
echo Run start.bat to launch the app.
pause
exit /b 0
:fail
echo Installation failed. Read the error above or send it to ChatGPT for help.
pause
exit /b 1
