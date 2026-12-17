@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "UV_LINK_MODE=copy"
uv sync --locked --inexact --no-install-package torch || goto error
".venv\Scripts\python.exe" -m envimedner.resources --torch || goto error
uv pip check || goto error
".venv\Scripts\python.exe" -m envimedner.resources || goto error
echo Da san sang. Mo run.bat de khoi dong.
exit /b 0
:error
echo Cai dat chua xong. Xem README.md va chay lai setup.bat.
pause
exit /b 1
