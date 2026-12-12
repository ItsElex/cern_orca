@echo off
setlocal
set "REPO=%~dp0.."
where py >nul 2>&1 && (
  py -3 "%REPO%\install_app.py" %*
) || (
  python "%REPO%\install_app.py" %*
)
if errorlevel 1 (
  echo.
  echo Installation failed. Make sure Python 3 is installed.
  pause
  exit /b 1
)
echo.
pause
