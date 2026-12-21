@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" -B main.py --open
  if errorlevel 1 goto failed
  exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
  call setup.bat
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -B main.py --open
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start TSM Agent V14.
echo If port 8734 is in use, close the other workbench and try again.
echo Run setup.bat to install missing dependencies.
echo Press any key to close this window.
pause >nul
exit /b 1
