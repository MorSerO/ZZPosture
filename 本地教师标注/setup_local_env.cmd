@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0local_teacher.ps1" -Action setup
pause
