@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] The StreamTutor Python environment is missing from this folder.
    pause
    exit /b 1
)
echo Starting StreamTutor. Keep this window and its service windows open.
".venv\Scripts\python.exe" -u "scripts\start_streamtutor_resume.py"
if errorlevel 1 (
    echo [ERROR] StreamTutor could not start. See the message above.
    pause
    exit /b 1
)
exit /b 0
