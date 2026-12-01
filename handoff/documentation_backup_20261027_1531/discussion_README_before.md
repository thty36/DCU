# DCU新旧模型每小时训练与讨论

用户要求：服务器训练新模型；本机训练老模型，再传服务器验证。每轮记录表现、问题和优化方向，后续在本目录讨论。频率为每小时。

执行方式是Windows任务计划程序`DCU-Hourly-Train-Validate`，调用已登录的Codex CLI；不是应用内Scheduled。单实例运行，前一轮没结束时不重复开训。首次会立即触发，此后每小时检查并推进。

新分支从服务器15000步模型开始，首轮做原损失/修正损失各500步对照；之后延续修正版。老分支从本机已提取的1500步故障头继续，每轮默认200个优化器更新，稳定正常头保持。12GiB本机GPU用microbatch1、累积8形成有效batch8；实际设置与跨HIP/CUDA差异逐轮记录。两端可以同时训练，服务器上的训练和验证通过同一把锁排队。

先看`调度状态.json`判断执行器状态，查看`训练状态.json`判断真实模型状态。agent_running只说明代理正在执行，不等于已经更新模型。完成轮次见`轮次/`，最近结果见`最新轮次.json`和`训练总览.md`。本次运行细节见`调度记录/`。

在`讨论.md`的用户意见区写新意见；下次执行会先读取。执行器不会覆盖该文件。暂停自动训练：将`控制.json`的enabled改为false，或创建`暂停自动训练.txt`；此操作阻止启动下一轮，已运行的训练应先保存检查点。恢复时enabled改回true并移除暂停标记。

当前机器需开机并保持Windows用户登录；Edge需维持服务器登录及已授权的调试连接，Codex CLI登录需有效。任务默认不在电池供电时新启动；已启动的轮次不因切换电池直接中断。服务器登录失效、资源不足或权限拒绝会如实记录，不能据调度启动推断训练成功。

代码、原数据与大模型文件保留在`D:\project\DCU`；本目录保存报告、小型证据、SHA清单和对应绝对路径。剩余磁盘低于20GiB不启动下一轮。不覆盖原模型，不自动提交比赛。

Windows管理：任务计划程序中查找`DCU-Hourly-Train-Validate`。立即执行：`Start-ScheduledTask -TaskName 'DCU-Hourly-Train-Validate'`。禁用：`Disable-ScheduledTask -TaskName 'DCU-Hourly-Train-Validate'`。实际注册配置见`D:\project\DCU\automation\dcu_hourly\registration.json`。

初始排查记录在`首次排查/`。训练损失修复已经过真实DCU数值检查；它是否提升成功率，必须用本轮对照来判断。2局验证不能当作正式比赛成功率。

执行方式参考官方文档：[Codex非交互执行](https://learn.chatgpt.com/docs/non-interactive-mode)。
