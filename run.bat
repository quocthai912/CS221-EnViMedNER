@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Chua co moi truong. Xem huong dan cai dat trong README.md.
    pause
    exit /b 1
)
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "GRADIO_ANALYTICS_ENABLED=False"
echo Dang khoi dong EnViMedNER Explorer. Vui long cho trinh duyet mo...
".venv\Scripts\python.exe" -u -m envimedner.app
if errorlevel 1 pause
