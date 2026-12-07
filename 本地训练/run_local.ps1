param(
    [Parameter(Mandatory=$true, Position=0)]
    [ValidateSet('prepare','ready','check','pretrain','warmup','distill','finetune','quality','resume','calibrate','evaluate','export','predict','storage','logs','progress')]
    [string]$Action,
    [Parameter(Position=1)]
    [ValidateSet('pretrain','warmup','distill','finetune','quality','check','calibrate','evaluate','export','predict')]
    [string]$Stage,
    [string]$Image,
    [ValidateRange(1, 64)]
    [int]$BatchSize,
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$env:WSL_UTF8 = '1'
$forward = @($Action)
if ($Stage) {
    if ($Action -notin @('resume','logs','progress','check')) { throw 'Stage is used with resume, logs, progress and check.' }
    $forward += $Stage
}
if ($Action -eq 'resume' -and -not $Stage) { throw 'Choose the stage to resume, for example: resume pretrain.' }
if ($PSBoundParameters.ContainsKey('BatchSize')) {
    $imageStages = @('pretrain','warmup','distill','finetune')
    $batchAllowed = ($Action -in $imageStages) -or ($Action -eq 'resume' -and $Stage -in $imageStages) -or
                    ($Action -eq 'check' -and (-not $Stage -or $Stage -in $imageStages))
    if (-not $batchAllowed) { throw 'BatchSize is used with flash image training, resume or GPU check.' }
    if ($BatchSize -notin @(1, 2, 4, 8, 16, 32, 64)) { throw 'BatchSize must be one of 1, 2, 4, 8, 16, 32, 64.' }
    $forward += @('--batch-size', $BatchSize.ToString())
}
if ($Once) {
    if ($Action -ne 'logs') { throw 'Once is only available for logs.' }
    $forward += '--once'
}
if ($Action -eq 'predict') {
    if (-not $Image) { throw 'Provide -Image with an existing Windows path.' }
    $resolvedImage = (Resolve-Path -LiteralPath $Image).Path
    $linuxImage = (& wsl.exe --exec wslpath -u $resolvedImage | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $linuxImage) { throw 'Cannot resolve the image path with WSL.' }
    $forward += $linuxImage
}

$linuxRoot = (& wsl.exe --exec wslpath -u $PSScriptRoot | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) { throw 'Cannot resolve the project directory with WSL.' }
& wsl.exe --exec bash "$linuxRoot/run_local.sh" @forward
exit $LASTEXITCODE
