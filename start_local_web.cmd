@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    echo Khong tim thay Python launcher. Can Python 3.11 de chay ung dung.
    pause
    exit /b 1
)
py -3.11 -m local_sr
if errorlevel 1 (
    echo.
    echo Ung dung chua khoi dong duoc. Xem loi phia tren va huong dan local.
    echo Khong tu cai lai PyTorch. Kiem tra requirements-local-web.txt.
    pause
)
