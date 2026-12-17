@echo off
chcp 65001 >nul
rem 正姿桌面端：双击启动。第一次会安装 Electron（约 370 MB，装在 desktop_app\node_modules）。
cd /d "%~dp0desktop_app"
if not exist "node_modules\electron\dist\electron.exe" (
  echo 第一次启动：正在安装 Electron……
  call npm install --no-audit --no-fund
  if not exist "node_modules\electron\dist\electron.exe" call node node_modules\electron\install.js
)
if not exist "node_modules\electron\dist\electron.exe" (
  echo 安装 Electron 失败，请检查网络后重试。
  pause
  exit /b 1
)
call npm start
exit /b %errorlevel%
