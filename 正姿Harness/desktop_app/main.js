'use strict';
/*
 * 正姿桌面端外壳。
 * 1. 用 wsl.exe 启动 Harness 的本机服务（模型在 WSL 里跑）；
 * 2. 等服务就绪后打开窗口；
 * 3. 关闭窗口时通知服务退出。
 * 令牌每次启动随机生成，只通过环境变量交给服务，网页用它访问接口。
 */
const { app, BrowserWindow, dialog, shell } = require('electron');
const { spawn } = require('child_process');
const crypto = require('crypto');
const fs = require('fs');
const http = require('http');
const path = require('path');

const HARNESS = path.resolve(__dirname, '..');
const PORT = Number(process.env.POSTURE_DESKTOP_PORT || 8765);
const ORIGIN = `http://127.0.0.1:${PORT}`;
const TOKEN = crypto.randomBytes(24).toString('base64url');
let backend = null; let win = null; let quitting = false; const recent = [];

if (!app.requestSingleInstanceLock()) app.quit();
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });

function keyName() {
  // 设置里写的密钥环境变量名；只传名字，让 WSL 能读到 Windows 里设好的同名变量
  try { return JSON.parse(fs.readFileSync(path.join(HARNESS, 'config.json'), 'utf8')).llm.api_key_env || 'POSTURE_API_KEY'; } catch { return 'POSTURE_API_KEY'; }
}

function request(method, route, timeout = 1500) {
  return new Promise(resolve => {
    const req = http.request(ORIGIN + route, { method, timeout, headers: { 'X-Token': TOKEN } }, res => { res.resume(); resolve(res.statusCode); });
    req.on('error', () => resolve(0)); req.on('timeout', () => { req.destroy(); resolve(0); }); req.end();
  });
}

function startBackend() {
  const names = ['POSTURE_DESKTOP_TOKEN', keyName()].filter(n => /^[A-Za-z_][A-Za-z0-9_]*$/.test(n));
  const env = { ...process.env, POSTURE_DESKTOP_TOKEN: TOKEN, WSL_UTF8: '1', WSLENV: [process.env.WSLENV, ...names].filter(Boolean).join(':') };
  backend = spawn('wsl.exe', ['--cd', HARNESS, '-e', '.venv/bin/python', '-B', '-m', 'posture_harness', 'desktop', '--port', String(PORT)], { env, windowsHide: true });
  const keep = chunk => { for (const line of chunk.toString('utf8').split(/\r?\n/)) if (line.trim() && !line.includes('?t=')) { recent.push(line); if (recent.length > 30) recent.shift(); } };
  backend.stdout.on('data', keep); backend.stderr.on('data', keep);
  backend.on('exit', code => {
    backend = null;
    if (!quitting) { dialog.showErrorBox('正姿：服务意外退出', `退出码 ${code}\n\n${recent.slice(-12).join('\n')}`); app.quit(); }
  });
}

async function waitReady(limit = 180000) {
  const start = Date.now();
  while (Date.now() - start < limit) {
    if (!backend) return false;
    const code = await request('GET', '/api/status');
    if (code === 200) return true;
    if (code === 401) { // 端口上是别的正姿服务（令牌不同）
      dialog.showErrorBox('正姿：端口被占用', `端口 ${PORT} 上已经有一个正姿服务在运行。请先关闭它，或设置环境变量 POSTURE_DESKTOP_PORT 换一个端口。`);
      return false;
    }
    await new Promise(r => setTimeout(r, 500));
  }
  return false;
}

const SPLASH = 'data:text/html;charset=utf-8,' + encodeURIComponent(`<!DOCTYPE html><html><body style="margin:0;height:100vh;display:grid;place-items:center;background:#0d0f13;color:#8a92a0;font:15px 'Segoe UI','Microsoft YaHei UI',sans-serif">
<div style="text-align:center"><div style="width:64px;height:64px;margin:0 auto 18px;border-radius:18px;display:grid;place-items:center;font-size:32px;font-weight:700;color:#06221c;background:linear-gradient(140deg,#3dd6b5,#8ff0dc)">正</div>
<div style="color:#e7e9ee;font-size:18px;letter-spacing:6px;margin-bottom:8px">正姿</div>正在启动本机服务…</div></body></html>`);

async function createWindow() {
  win = new BrowserWindow({
    width: 1480, height: 920, minWidth: 1100, minHeight: 700, backgroundColor: '#0d0f13', title: '正姿', autoHideMenuBar: true, show: false,
    icon: path.join(__dirname, 'icon.png'),
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false }
  });
  win.once('ready-to-show', () => win.show());
  // 只允许在本机服务的页面之间跳转；报告里的外部链接用系统浏览器打开
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith(ORIGIN + '/')) e.preventDefault(); });
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith(ORIGIN + '/')) return { action: 'allow', overrideBrowserWindowOptions: { autoHideMenuBar: true, backgroundColor: '#ffffff' } };
    if (/^https:\/\//.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  await win.loadURL(SPLASH);
  if (await waitReady()) await win.loadURL(`${ORIGIN}/?t=${TOKEN}`);
  else if (!quitting) app.quit();
}

app.whenReady().then(() => { startBackend(); createWindow(); });
app.on('window-all-closed', () => app.quit());
app.on('before-quit', async e => {
  if (quitting || !backend) return;
  e.preventDefault(); quitting = true;
  await request('POST', '/api/shutdown');
  const proc = backend; const deadline = Date.now() + 4000;
  while (backend && Date.now() < deadline) await new Promise(r => setTimeout(r, 150));
  if (backend) proc.kill();
  app.quit();
});
