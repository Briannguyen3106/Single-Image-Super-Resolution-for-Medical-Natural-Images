@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Cai bo sung GFPGAN vao moi truong rieng cua project.
echo Tai 3 checkpoint chinh thuc; giu nguyen Torch va CUDA hien co.
python -c "import sys; assert sys.version_info[:2] == (3, 11)" >nul 2>nul
if errorlevel 1 (
    py -3.11 -m tools.setup_gfpgan
) else (
    python -m tools.setup_gfpgan
)
if errorlevel 1 (
    echo.
    echo Cai dat chua hoan tat. Xem loi phia tren. Co the chay lai file nay.
    echo Cac lua chon SRResNet, SRGAN va Bicubic van hoat dong.
) else (
    echo.
    echo Da san sang. Dung web cu, roi mo lai start_local_web.cmd.
)
pause
