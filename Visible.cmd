@echo off
cd /d "%~dp0"
if exist ".gpu\Scripts\python.exe" (
  ".gpu\Scripts\python.exe" visible.py %*
) else (
  python visible.py %*
)
pause
