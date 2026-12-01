# 可直接复制的接手任务

请接手DCU新旧模型训练。先读 `D:\agent对话\DCU\训练交接入口.md` 和 `D:\project\DCU\handoff\TRAINING_HANDOFF_20261027\README.md`，再按其中顺序读状态、环境、操作手册和问题证据。本文件状态采集于2026-10-27 15:31，调度状态复核到15:50，操作前必须重新核实。

用户已授权服务器训练新模型，本机训练老模型并上传服务器验证，每小时推进，逐轮记录到 `D:\agent对话\DCU`。本机源码/权重/数据在 `D:\project\DCU`。不要重复请求这些范围内许可，用户讨论.md只读，保留所有来源模型和历史结果。

先协调已有Windows任务 `DCU-Hourly-Train-Validate`；15:50该任务为Ready，上一agent已结束，下次16:25:27。接手时重新查占用，不能另开重复调度、同时覆盖状态或重复训练。`agent_running`不等于模型正在训练；必须核实际state、进程创建时间、锁、已保存优化器step和SHA。

当前轮次 `dual_resume_20261027_1300`：

- 老模型已从本轮完整2400恢复并训练到2500，最新正确目录为 `D:\project\DCU\outputs\hourly_dual_20261026\dual_resume_20261027_1300\followup_20261027_151843_7c4bc7_recovery3\old_training\checkpoints\002500`，adapter SHA `2769786a1aa245d011b09a933122da8b2f55e636a023aa494766d37786a84e6b`。最初2480日志对应的未保存更新已丢失，不重复叠加记数。该recovery3目录已准备候选ZIP、manifest、server_handoff.json和服务器验证脚本。先核是否已上传/启动验证，随后完成source2300/candidate2500配对验证。候选未验证前不开2700。
- 新模型本轮15500→16000；最后服务器直接观测13:02到15600，15:29浏览器调试连接超时。先恢复已授权Edge连接，读取服务器本轮native_state.json、恢复审计、进程与全局锁，核实15750/16000完整产物及source15500/candidate16000初态6/7验证。不能据旧JSON重新训练已经完成的阶段。若只eval失败，续eval而不是重训。
- 服务器HOME为 `/public/home/xdzs2026_b0154`，本轮在 `smolvla_start/document_runs/hourly_dual_20261026/dual_resume_20261027_1300`。共享模型锁为 `dcu_workspace/.dcu_model_task.lock`。本机独立锁为 `D:\project\DCU\automation\dcu_hourly\.local_old_model_task.lock`。

新服务器环境为LeRobot0.4.4/PEFT0.18.0；训练使用已验证的进程内 `native_valid_action_loss`，不修改网络32维。旧本机环境为LeRobot0.6.1/PEFT0.21.2，原生loss已正确，不能套0.4.4补丁；旧服务器验证用activate_dcu.sh和vendor PEFT0.21.2，加载助手必须来自原dcu_workspace/scripts。

完整34轨迹9990帧、固定revision、action7维、state8维保持，不重新安装或下载环境，不更改数据标签。沿用每轮新+500、旧+200的有限策略；根据配对结果选下一轮，不因推理诊断无限阻塞有限续训，也不以相同参数长训替代失败分析。

最近已完成可比较结果为老2300的clean2/2、主缺失1/2、腕缺失2/2；新15500诊断0/2。老2500和新16000结果待当前任务核实，不夸大为正式比赛成功率。latest_trained与best_validated分开，正常头SHA固定。

请优先完成本轮上传/验证/归档和真实总状态更新，再在新目录续训。每轮给出来源/产物SHA、完整恢复情况、实际新增优化器更新、完整闭环结果、失败阶段、问题证据和一个优先优化方向。若服务器连接需要用户允许弹窗，清楚说明具体阻碍，同时完成本地独立核验，禁止伪造“正在服务器训练”或“已验证”。
