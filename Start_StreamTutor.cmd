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
if not exist "frontend\package.json" (
  echo [ERROR] The frontend package configuration is missing.
  pause
  exit /b 1
)
where node.exe >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Node.js is required to start the frontend.
  pause
  exit /b 1
)
pushd "frontend"
node -e "try {const p=require('./package.json').dependencies.katex; process.exit(require('katex').version === p && require.resolve('katex/dist/katex.min.css') ? 0 : 1)} catch (_) {process.exit(1)}" >nul 2>&1
if errorlevel 1 (
  echo [SETUP] Installing the missing frontend math-rendering dependency. This may take a minute.
  call npm.cmd install --no-save --no-audit --no-fund
  if errorlevel 1 (
    popd
    echo [ERROR] Frontend dependencies could not be installed. Check the npm output above.
    pause
    exit /b 1
  )
  node -e "try {const p=require('./package.json').dependencies.katex; process.exit(require('katex').version === p && require.resolve('katex/dist/katex.min.css') ? 0 : 1)} catch (_) {process.exit(1)}" >nul 2>&1
  if errorlevel 1 (
    popd
    echo [ERROR] The frontend math-rendering dependency is still unavailable.
    pause
    exit /b 1
  )
)
popd
echo Starting StreamTutor. Keep this window and its service windows open.
".venv\Scripts\python.exe" -u "scripts\start_streamtutor_resume.py"
if errorlevel 1 (
  echo [ERROR] Startup stopped. Check the message above; no cluster jobs were cancelled.
  pause
  exit /b 1
)
endlocal
