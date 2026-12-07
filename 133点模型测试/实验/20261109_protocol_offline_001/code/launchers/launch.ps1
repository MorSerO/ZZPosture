param(
    [ValidateSet('check','static','smoke','pilot','full','tests')]
    [string]$Stage = 'full'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$settings = Get-Content -LiteralPath (Join-Path $PSScriptRoot '运行设置.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$recordBase = Join-Path $PSScriptRoot '启动记录'
New-Item -ItemType Directory -Path $recordBase -Force | Out-Null
$prefix = (Get-Date).ToString('yyyyMMdd') + '_' + $Stage + '_windows_'
for ($number = 1; $number -lt 10000; $number++) {
    $recordRoot = Join-Path $recordBase ($prefix + $number.ToString('000'))
    if (-not (Test-Path -LiteralPath $recordRoot)) { New-Item -ItemType Directory -Path $recordRoot | Out-Null; break }
}
$record = [ordered]@{ date=(Get-Date).ToString('yyyy-MM-dd'); state='running'; stage=$Stage; backend='windows_onnx_cuda' }
function Save-Record {
    [IO.File]::WriteAllText((Join-Path $recordRoot 'startup.json'),($record | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
}
function Clean-Line([string]$line) {
    $line = $line.Replace([string][char]0,'') -replace '\x1b\[[0-?]*[ -/]*[@-~]',''
    if ($line -eq 'System.Management.Automation.RemoteException') { return '' }
    return ($line -replace '\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?','[runtime]')
}
Save-Record
$clock = [Diagnostics.Stopwatch]::StartNew()
$exitCode = 1
try {
    if (-not (Test-Path -LiteralPath $settings.python)) { throw 'Configured Python is missing. Follow the environment guide and update settings.' }
    $command = if ($Stage -in @('smoke','pilot','full')) { 'run' } else { $Stage }
    $pythonArgs = @('-u','-m','wholebody_bench.benchmark',$command)
    if ($command -eq 'run') { $pythonArgs += @('--stage',$Stage) }
    if ($Stage -eq 'tests') { $pythonArgs = @('-u','-m','unittest','discover','-s','tests','-v') }
    else {
        $pythonArgs += @('--warmup',[string]$settings.warmup,'--threads',[string]$settings.threads,
                         '--visualizations',[string]$settings.visualizations,'--date',(Get-Date).ToString('yyyy-MM-dd'),'--models')
        $pythonArgs += @($settings.models)
    }
    Push-Location -LiteralPath (Join-Path $PSScriptRoot '实验程序')
    try {
        $savedPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $settings.python @pythonArgs 2>&1 |
                ForEach-Object { Clean-Line $_.ToString() } |
                Tee-Object -FilePath (Join-Path $recordRoot 'console.log')
            $exitCode = $LASTEXITCODE
        } finally { $ErrorActionPreference = $savedPreference }
    } finally { Pop-Location }
    $record.state = if ($exitCode -eq 0) { 'complete' } else { 'failed' }
} catch {
    $record.state = 'failed'
    $record['message'] = Clean-Line $_.Exception.Message
    Write-Host $record.message
} finally {
    $record['elapsed_seconds'] = $clock.Elapsed.TotalSeconds
    $record['exit_code'] = $exitCode
    Save-Record
    Write-Host ('Startup record: ' + $recordRoot)
}
exit $exitCode
