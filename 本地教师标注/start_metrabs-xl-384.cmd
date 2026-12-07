@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0local_teacher.ps1" -Action run -Teacher metrabs-xl-384
pause
