@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title Monte Carlo Retirement

where uv >nul 2>&1
if errorlevel 1 (
  echo uv was not found in PATH.
  echo Install it from https://docs.astral.sh/uv/ and try again.
  pause
  exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
  echo npm was not found in PATH.
  echo Install Node.js 18+ and try again.
  pause
  exit /b 1
)

if not exist "frontend\node_modules\" (
  echo Installing frontend dependencies...
  pushd frontend
  call npm install
  if errorlevel 1 (
    echo npm install failed.
    popd
    pause
    exit /b 1
  )
  popd
)

echo Starting API server on http://localhost:8080
start "Monte Carlo API" cmd /k "cd /d "%~dp0" && uv run python backend/server.py"

echo Starting web UI on http://localhost:3000
start "Monte Carlo UI" cmd /k "cd /d "%~dp0frontend" && npm run dev"

timeout /t 2 /nobreak >nul
start "" "http://localhost:3000"

echo.
echo Two windows were opened: API and UI.
echo Close those windows to stop the app.
echo.
