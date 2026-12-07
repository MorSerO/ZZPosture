@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=D:\conda_envs\pose-bench\python.exe"
if not exist "%PYTHON_EXE%" (
  echo Missing environment: %PYTHON_EXE%
  exit /b 1
)
"%PYTHON_EXE%" -m pose_benchmark.benchmark run --images 1000 --output pose_benchmark/results/benchmark_1000_with_h %*
set "BENCH_EXIT=%ERRORLEVEL%"
echo.
echo Exit code: %BENCH_EXIT%
pause
exit /b %BENCH_EXIT%
