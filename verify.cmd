@echo off
setlocal
pushd "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
    python replay.py
) else (
    py -3 replay.py
)
set "result=%errorlevel%"
popd
pause
exit /b %result%
