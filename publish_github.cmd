@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Publishing this project with Git CLI as Brian Nguyen.
echo GitHub may ask you to sign in before the push.
python -c "import sys; assert sys.version_info >= (3,11)" >nul 2>nul
if errorlevel 1 (
    py -3.11 -X utf8 tools\publish_github.py
) else (
    python -X utf8 tools\publish_github.py
)
if errorlevel 1 (
    echo.
    echo Publication stopped. Read the error above; no force push was used.
) else (
    echo.
    echo Publication completed. The commit belongs to Brian Nguyen.
)
pause
