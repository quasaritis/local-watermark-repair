@echo off
cd /d "%~dp0"
if not exist ".gpu\Scripts\python.exe" python -m venv --system-site-packages .gpu
if errorlevel 1 goto failed
".gpu\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".gpu\Scripts\python.exe" -c "import torch; print(torch.cuda.get_device_name())"
if errorlevel 1 goto failed
".gpu\Scripts\python.exe" download_models.py
if errorlevel 1 goto failed
echo Ready. Open Run.cmd.
pause
exit /b 0
:failed
echo Setup failed. Check the message above and your CUDA-enabled PyTorch installation.
pause
exit /b 1
