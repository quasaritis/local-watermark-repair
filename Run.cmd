@echo off
cd /d "%~dp0"
if not exist ".gpu\Scripts\python.exe" (
  echo Please run Setup.cmd first.
  pause
  exit /b 1
)
".gpu\Scripts\python.exe" invisible.py %*
pause
