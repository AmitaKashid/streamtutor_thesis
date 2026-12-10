@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] StreamTutor's .venv Python is missing. Run the existing setup first.
  pause
  exit /b 1
)
if not exist "scripts\start_streamtutor_resume.py" (
  echo [ERROR] The StreamTutor startup script is missing.
  pause
  exit /b 1
)
echo Starting StreamTutor. Keep this window and its service windows open.
".venv\Scripts\python.exe" -u "scripts\start_streamtutor_resume.py"
if errorlevel 1 (
  echo [ERROR] Startup stopped. Check the message above; no cluster jobs were cancelled.
  pause
  exit /b 1
)
endlocal
