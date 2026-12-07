@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1" -Stage check -Cpu
set "BENCH_EXIT=%ERRORLEVEL%"
echo.
pause
exit /b %BENCH_EXIT%
