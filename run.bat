@echo off
rem Start the Trading Agent on http://localhost:8020
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Not set up yet. Run setup.bat first.
  pause
  exit /b 1
)
echo Trading Agent: open http://localhost:8020 in your browser. Press Ctrl+C here to stop.
start "" http://localhost:8020
".venv\Scripts\python.exe" -m uvicorn app.main:app --reload --reload-dir app --port 8020
