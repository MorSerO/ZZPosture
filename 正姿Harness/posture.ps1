# 在 Windows 上运行正姿 Harness（实际在 WSL 里执行）。用法：.\posture.ps1 <命令> [参数]
#   .\posture.ps1 consent                          阅读并同意用户协议
#   .\posture.ps1 check                            检查环境
#   .\posture.ps1 run 正面.jpg 侧面.jpg --same-person --chat
#   .\posture.ps1 measure 正面.jpg --why           不用 LLM，只看测量
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:WSL_UTF8 = '1'

# 把设置里写的那个环境变量传进 WSL；这里只用到它的名字，不读取也不显示内容
$name = 'POSTURE_API_KEY'
$file = Join-Path $here 'config.json'
if (Test-Path -LiteralPath $file) {
    $cfg = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cfg.llm -and $cfg.llm.api_key_env) { $name = $cfg.llm.api_key_env }
}
$old = $env:WSLENV
if ($old) { $env:WSLENV = "${old}:$name" } else { $env:WSLENV = $name }

# 桌面端的后备方式：不用 Electron，用 Edge 的应用模式打开同一个界面。关掉 Edge 窗口后服务随之退出
if ($args.Count -gt 0 -and $args[0] -eq 'desktop') {
    $port = 8765
    $token = [Convert]::ToBase64String((1..24 | ForEach-Object { Get-Random -Maximum 256 })) -replace '[+/=]', 'x'
    $env:POSTURE_DESKTOP_TOKEN = $token; $env:WSLENV = "$($env:WSLENV):POSTURE_DESKTOP_TOKEN"
    $server = Start-Process wsl.exe -ArgumentList @('--cd', "`"$here`"", '-e', '.venv/bin/python', '-B', '-m', 'posture_harness', 'desktop', '--port', "$port") -WindowStyle Hidden -PassThru
    $headers = @{ 'X-Token' = $token }; $ready = $false
    Write-Host '正在启动本机服务（首次载入模型约十几秒）……'
    for ($i = 0; $i -lt 360 -and -not $server.HasExited; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Headers $headers "http://127.0.0.1:$port/api/status" | Out-Null; $ready = $true; break } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { Write-Host '服务没有启动成功。端口被占用时，先关掉已经打开的正姿窗口。'; if (-not $server.HasExited) { Stop-Process -Id $server.Id }; $env:WSLENV = $old; exit 1 }
    $edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    $edgeProfile = Join-Path $here '.edge-profile'
    Start-Process -FilePath $edge -ArgumentList @("--app=http://127.0.0.1:$port/?t=$token", "--user-data-dir=`"$edgeProfile`"", '--window-size=1480,920', '--no-first-run')
    # 等这个独立资料目录下的 Edge 全部退出（Start-Process -Wait 会连无关的后代进程一起等，不能用）
    Start-Sleep -Seconds 3
    while (@(Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -like "*$edgeProfile*" }).Count -gt 0) { Start-Sleep -Seconds 2 }
    try { Invoke-WebRequest -UseBasicParsing -Method Post -TimeoutSec 3 -Headers $headers "http://127.0.0.1:$port/api/shutdown" | Out-Null } catch { }
    if (-not $server.WaitForExit(5000)) { Stop-Process -Id $server.Id }
    $env:WSLENV = $old; Remove-Item Env:POSTURE_DESKTOP_TOKEN -ErrorAction SilentlyContinue
    exit 0
}

# 照片路径换成 WSL 里的写法
$pass = @()
foreach ($a in $args) {
    $text = [string]$a
    if ($pass.Count -gt 0 -and -not $text.StartsWith('-') -and (Test-Path -LiteralPath $text)) {
        $full = (Resolve-Path -LiteralPath $text).ProviderPath
        if ($full -match '^([A-Za-z]):\\(.*)$') { $text = '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/') }
    }
    $pass += $text
}
try {
    & wsl.exe --cd $here -e .venv/bin/python -B -m posture_harness @pass
    $code = $LASTEXITCODE
} finally {
    $env:WSLENV = $old
}
exit $code
