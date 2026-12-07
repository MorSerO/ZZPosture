@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0watch_logs.ps1" %*
set "BENCH_EXIT=%ERRORLEVEL%"
echo.
pause
exit /b %BENCH_EXIT%
