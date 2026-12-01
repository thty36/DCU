param([switch]$StartNow)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$taskRoot = 'D:\project\DCU\automation\dcu_hourly'
$taskName = 'DCU-Hourly-Train-Validate'
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) { throw "Task already exists; inspect it before changing it: $taskName" }
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$pythonWindowless = 'D:\project\DCU\.venv\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonWindowless)) { throw 'Windowless project Python is missing' }
$arguments = '"D:\project\DCU\automation\dcu_hourly\hourly_runner.py" --config "D:\project\DCU\automation\dcu_hourly\config.json"'
$action = New-ScheduledTaskAction -Execute $pythonWindowless -Argument $arguments -WorkingDirectory $taskRoot
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddHours(1) -RepetitionInterval (New-TimeSpan -Hours 1)
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 3)
$task = Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Hourly: server new-model training; local old-model training and server validation; reports D:\agent对话\DCU. Single instance; preserve source checkpoints.'
$xml = Export-ScheduledTask -TaskName $taskName
$xml = $xml -replace 'encoding="UTF-16"', 'encoding="UTF-8"'
[IO.File]::WriteAllText("$taskRoot\registered_task.xml", $xml, [Text.UTF8Encoding]::new($false))
if ($StartNow) { Start-ScheduledTask -TaskName $taskName }
$info = Get-ScheduledTaskInfo -TaskName $taskName
$result = [ordered]@{TaskName=$taskName;Account=$account;State=(Get-ScheduledTask -TaskName $taskName).State.ToString();Interval='PT1H';MultipleInstances='IgnoreNew';FirstRunTriggered=[bool]$StartNow;NextRunBeijing=([DateTimeOffset]$info.NextRunTime).ToOffset([TimeSpan]::FromHours(8)).ToString('o')}
$json = $result | ConvertTo-Json
[IO.File]::WriteAllText("$taskRoot\registration.json", $json, [Text.UTF8Encoding]::new($false))
$json
