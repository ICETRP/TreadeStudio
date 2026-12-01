@echo off
rem One-time setup for the Trading Agent (no admin rights needed).
setlocal
cd /d "%~dp0"
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>nul
if errorlevel 1 (
  echo [X] Python 3.11 or newer is required ^(python.org, tick "Add python.exe to PATH"^).
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv || goto :fail
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
".venv\Scripts\python.exe" -m copilot download-runtime --in-process
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env - open it and set COPILOT_GITHUB_TOKEN.
)
echo.
echo === Setup finished. Double-click run.bat ===
pause
exit /b 0
:fail
echo Setup failed. Behind a proxy? set HTTPS_PROXY=http://proxy:port and run again.
pause
exit /b 1
