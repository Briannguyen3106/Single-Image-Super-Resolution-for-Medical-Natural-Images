@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist ".venv-gfpgan\gfpgan-ready.json" (
  echo Hay chay setup_gfpgan.cmd truoc de chuan bi moi truong va can chinh mat.
  pause
  exit /b 1
)
".venv-gfpgan\Scripts\python.exe" tools\setup_codeformer.py
if errorlevel 1 (
  echo Chua cai xong CodeFormer. Xem loi phia tren roi chay lai file nay.
  pause
  exit /b 1
)
echo Da san sang. Dong web cu, mo lai start_local_web.cmd va nhan Ctrl+F5.
pause
