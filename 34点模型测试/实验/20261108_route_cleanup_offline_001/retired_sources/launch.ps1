param(
    [ValidateSet('full','smoke','pilot','static','prepare','check','tests')]
    [string]$Stage = 'full',
    [switch]$Cpu
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$experimentRoot = $PSScriptRoot
$programRoot = Join-Path $experimentRoot '实验程序'
$settings = Get-Content -LiteralPath (Join-Path $experimentRoot '运行设置.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$recordBase = Join-Path $experimentRoot '启动记录'
New-Item -ItemType Directory -Path $recordBase -Force | Out-Null
$backend = if ($Cpu) { 'native' } else { $settings.default_backend }
if ($Stage -in @('static','prepare','tests')) { $backend = 'offline' }
$prefix = (Get-Date).ToString('yyyyMMdd') + '_' + $Stage + '_' + $backend + '_'
$recordRoot = $null
for ($number = 1; $number -lt 10000; $number++) {
    $candidate = Join-Path $recordBase ($prefix + $number.ToString('000'))
    if (-not (Test-Path -LiteralPath $candidate)) {
        New-Item -ItemType Directory -Path $candidate | Out-Null
        $recordRoot = $candidate
        break
    }
}
if ($null -eq $recordRoot) { throw 'No unused startup record ID' }
$watch = [Diagnostics.Stopwatch]::StartNew()
$record = [ordered]@{ date=(Get-Date).ToString('yyyy-MM-dd'); state='running'; stage=$Stage; backend=$backend }
function Save-StartupRecord {
    [IO.File]::WriteAllText((Join-Path $recordRoot 'startup.json'), ($record | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
}
function Normalize-ConsoleLine([string]$value) {
    if ($value -eq 'System.Management.Automation.RemoteException') { return '' }
    $value = $value -replace '\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?', '[runtime]'
    $value = $value -replace '^[IWEF]\d{4}\s+\d{2}:\d{2}:[\d.]+\s+\d+\s+', ''
    return $value
}
Save-StartupRecord
$exitCode = 1
try {
    if ($backend -notin @('offline','native','wsl')) { throw 'Unknown configured backend; choose native or wsl.' }
    $device = if ($backend -eq 'wsl') { 'gpu' } else { 'cpu' }
    $command = if ($Stage -in @('full','smoke','pilot')) { 'run' } else { $Stage }
    $pythonArgs = @('-u','-m','metrabs_bench.benchmark',$command)
    if ($command -eq 'run') { $pythonArgs += @('--stage',$Stage) }
    if ($Stage -ne 'tests') {
        $pythonArgs += @('--device',$device,'--warmup',[string]$settings.warmup,'--threads',[string]$settings.threads,'--models')
        $pythonArgs += @($settings.models)
    }
    if ($backend -eq 'offline') { $pythonPath = $settings.static_python }
    else { $pythonPath = $settings.native_python }
    if ($backend -eq 'wsl') {
        $distributionArgs = @()
        if ($settings.wsl_distribution) { $distributionArgs = @('--distribution',$settings.wsl_distribution) }
        $shellScript = Join-Path $experimentRoot 'run_benchmark.sh'
        $linuxScript = & wsl.exe @distributionArgs --exec wslpath -u $shellScript
        if ($LASTEXITCODE -ne 0) { throw 'WSL could not be accessed; follow the environment guide.' }
        $linuxScript = ($linuxScript | Out-String).Trim()
        $linuxArgs = $pythonArgs[3..($pythonArgs.Length-1)]
        $record['device'] = 'gpu'
        Save-StartupRecord
        Write-Host 'Running the configured WSL GPU environment. No CPU fallback.'
        $savedPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & wsl.exe @distributionArgs --exec bash $linuxScript $settings.wsl_python @linuxArgs 2>&1 |
                ForEach-Object { Normalize-ConsoleLine $_.ToString() } |
                Tee-Object -FilePath (Join-Path $recordRoot 'console.log')
            $exitCode = $LASTEXITCODE
        } finally { $ErrorActionPreference = $savedPreference }
    } else {
        if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Configured Python is missing; follow the environment guide and update settings.' }
        $record['device'] = $device
        Save-StartupRecord
        Push-Location -LiteralPath $programRoot
        try {
            if ($Stage -eq 'tests') { $pythonArgs = @('-u','-m','unittest','discover','-s','tests','-v') }
            $savedPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & $pythonPath @pythonArgs 2>&1 |
                    ForEach-Object { Normalize-ConsoleLine $_.ToString() } |
                    Tee-Object -FilePath (Join-Path $recordRoot 'console.log')
                $exitCode = $LASTEXITCODE
            } finally { $ErrorActionPreference = $savedPreference }
        } finally { Pop-Location }
    }
    $record.state = if ($exitCode -eq 0) { 'complete' } else { 'failed' }
} catch {
    $record.state = 'failed'
    $record['error_type'] = $_.Exception.GetType().Name
    $record['message'] = Normalize-ConsoleLine $_.Exception.Message
    Write-Host $record.message
    Write-Host ('Guide: ' + (Join-Path $experimentRoot '文档\MeTRAbs环境安装说明.md'))
    $exitCode = 1
} finally {
    $record['elapsed_seconds'] = $watch.Elapsed.TotalSeconds
    $record['exit_code'] = $exitCode
    Save-StartupRecord
    Write-Host ('Startup record: ' + $recordRoot)
}
exit $exitCode
