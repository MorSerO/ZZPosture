$ErrorActionPreference='Stop'
$basePath=Split-Path -Parent $PSScriptRoot
$docPath=Join-Path $basePath '本地与云端教师标注协作指南.md'
$body=[IO.File]::ReadAllText($docPath,[Text.Encoding]::UTF8)
$docBlocks=[regex]::Matches($body,'(?ms)^```powershell\r?\n(.*?)^```')
$checked=0
foreach ($docBlock in $docBlocks) {
    $parsedTokens=$null
    $parseErrors=$null
    [System.Management.Automation.Language.Parser]::ParseInput($docBlock.Groups[1].Value,[ref]$parsedTokens,[ref]$parseErrors) | Out-Null
    if ($parseErrors.Count -gt 0) { throw ($parseErrors | Out-String) }
    $checked++
}
$result=[ordered]@{date='2026-11-14';state='passed';powershell_code_blocks=$checked;commands_executed=$false}
$target=Join-Path $basePath '验收记录/teacher_command_cards_001/powershell_syntax.json'
[IO.File]::WriteAllText($target,($result | ConvertTo-Json),[Text.UTF8Encoding]::new($false))
$result | ConvertTo-Json -Compress
