param([switch]$Preflight)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$taskRoot = 'D:\project\DCU\automation\dcu_hourly'
$arguments = @("$taskRoot\hourly_runner.py", '--config', "$taskRoot\config.json")
if ($Preflight) { $arguments += '--preflight' }
& 'D:\project\DCU\.venv\Scripts\python.exe' @arguments
exit $LASTEXITCODE
