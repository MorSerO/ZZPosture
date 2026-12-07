@echo off
call "%~dp0run_pose_benchmark.cmd" --models vitpose-plus-h-256 --output pose_benchmark/results/h_only_1000 %*
exit /b %ERRORLEVEL%
