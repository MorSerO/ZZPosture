param([switch]$Once)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$records = @()
$recordBase = Join-Path $PSScriptRoot '启动记录'
if (Test-Path -LiteralPath $recordBase) {
    foreach ($folder in Get-ChildItem -LiteralPath $recordBase -Directory) {
        $statusPath = Join-Path $folder.FullName 'startup.json'
        if (-not (Test-Path -LiteralPath $statusPath)) { continue }
        try { $state = Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json }
        catch { continue }
        if ($state.backend -ne 'windows_onnx_cuda') { continue }
        $logPath = Join-Path $folder.FullName 'console.log'
        if (-not (Test-Path -LiteralPath $logPath)) { continue }
        $records += [pscustomobject]@{
            LogPath = $logPath; State = $state.state
            Running = [int]($state.state -eq 'running')
            Updated = (Get-Item -LiteralPath $statusPath).LastWriteTime
        }
    }
}
$selected = $records | Sort-Object -Property @{Expression='Running';Descending=$true},@{Expression='Updated';Descending=$true} | Select-Object -First 1
if ($null -eq $selected) {
    Write-Host 'No saved experiment log. Start the environment check or an experiment first.'
    exit 1
}
Write-Host ('Log: ' + $selected.LogPath)
Write-Host ('Run state at selection: ' + $selected.State)
Write-Host 'Ctrl+C in this viewer stops viewing only; keep the experiment window open.'
$stream = [IO.File]::OpenRead($selected.LogPath)
try { $first=$stream.ReadByte(); $second=$stream.ReadByte() } finally { $stream.Dispose() }
$encoding = if (($first -eq 255 -and $second -eq 254) -or ($first -eq 254 -and $second -eq 255)) { 'Unicode' } else { 'UTF8' }
if ($Once) { Get-Content -LiteralPath $selected.LogPath -Encoding $encoding -Tail 80 }
else { Get-Content -LiteralPath $selected.LogPath -Encoding $encoding -Tail 80 -Wait }
