param(
    [ValidateSet('setup','setup-student','prepare','list','run','pause','status','export','import','logs','train')][string]$Action='list',
    [string]$Teacher='', [string]$InputFile='', [int]$Probe=0,
    [ValidateSet('flash','max')][string]$Model='flash',
    [ValidateSet('check','pretrain','warmup','distill','finetune','quality','calibrate','evaluate','export')][string]$Stage='check',
    [switch]$Resume
)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$OutputEncoding=[Console]::OutputEncoding
$env:WSL_UTF8='1'
$settings=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'local_settings.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$linuxRoot=(& wsl.exe --exec wslpath -u $PSScriptRoot | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw 'WSL is unavailable.' }
$parameters=@('-u','-B',"$linuxRoot/teacher_coop.py",$Action)
if ($Action -eq 'setup') {
    & wsl.exe --exec bash "$linuxRoot/setup_local_env.sh" $settings.wsl_python
    exit $LASTEXITCODE
}
if ($Action -eq 'setup-student') {
    & wsl.exe --exec env "PYTHON_BIN=$($settings.wsl_python)" bash "$linuxRoot/setup_env.sh" student
    exit $LASTEXITCODE
}
if ($Action -eq 'train') {
    $stageArgs=@($Model,$Stage)
    $epochs=@{pretrain=50;warmup=5;distill=30;finetune=20;quality=30}
    if ($epochs.ContainsKey($Stage)) { $stageArgs+=@('--epochs',[string]$epochs[$Stage]) }
    if ($Stage -eq 'check') { $stageArgs+='--backward' }
    if ($Resume) { $stageArgs+='--resume' }
    & wsl.exe --exec bash "$linuxRoot/run_stage.sh" @stageArgs
    exit $LASTEXITCODE
}
if ($Action -eq 'prepare') { $parameters=@('-u','-B',"$linuxRoot/prepare_local_index.py") }
if ($Action -eq 'logs') { $parameters=@('-u','-B',"$linuxRoot/train.py",'logs','--model','shared','--follow') }
if ($Action -in @('run','export')) {
    if (-not $Teacher) { throw 'Specify -Teacher, for example dwpose-l-384; use -Action list to show IDs.' }
    $parameters+=@('--teacher',$Teacher)
}
if ($Action -eq 'run' -and $Probe -gt 0) { $parameters+=@('--probe',[string]$Probe) }
if ($Action -eq 'export') { $parameters+=@('--producer',$settings.worker_id) }
if ($Action -eq 'import') {
    if (-not $InputFile) { throw 'Specify -InputFile and place its checksum sidecar beside it.' }
    $chosen=(Resolve-Path -LiteralPath $InputFile).Path
    $linuxInput=(& wsl.exe --exec wslpath -u $chosen | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve the input path.' }
    $parameters+=@('--input',$linuxInput)
}
& wsl.exe --exec $settings.wsl_python @parameters
exit $LASTEXITCODE
