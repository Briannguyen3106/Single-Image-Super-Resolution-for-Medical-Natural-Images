@echo off
setlocal
cd /d "%~dp0"
set "PORTRAIT_PY=.venv-portrait\Scripts\python.exe"
if not exist "%PORTRAIT_PY%" if exist ".venv-gfpgan\Scripts\python.exe" set "PORTRAIT_PY=.venv-gfpgan\Scripts\python.exe"
if not exist "%PORTRAIT_PY%" (
  python -m venv --system-site-packages .venv-portrait
  if errorlevel 1 exit /b 1
)
"%PORTRAIT_PY%" -c "import torch, torchvision, cv2, importlib.util; assert importlib.util.find_spec('facexlib'); assert importlib.util.find_spec('basicsr')" >nul 2>&1
if errorlevel 1 (
  "%PORTRAIT_PY%" -m pip install -r requirements-portrait.txt
  if errorlevel 1 exit /b 1
)
"%PORTRAIT_PY%" -X utf8 tools\setup_restoreformer.py
if errorlevel 1 exit /b 1
echo Ready. Restart start_local_web.cmd, then select SRGAN + face restoration.
endlocal
