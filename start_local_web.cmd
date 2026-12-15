@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
python -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>nul
if errorlevel 1 (
    py -3.11 -m local_sr
) else (
    python -m local_sr
)
:finished
if errorlevel 1 (
    echo.
    echo Ung dung chua khoi dong duoc. Xem loi phia tren va huong dan local.
    echo Khong tu cai lai PyTorch. Kiem tra requirements-local-web.txt.
    pause
)
