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
