> 2026-10-24 更新：用户已恢复 GPT 执行。最新证据、受控完整60和腕部训练队列见 [2026-10-24继续执行记录](DCU_PROGRESS_20261024.md)。下文保留为历史状态，不能作为当前进程快照。

# 当前实验状态（2026-10-23 23:24）
当前主任务：在用户提供的Edge/Jupyter真实DCU节点验证本机工作，重点主相机和腕部相机故障。**DCU两套LoRA的加载、推理、BF16反向和一次内存AdamW更新均已通过；真实6回合诊断已完成：正常2/2、主0/2、腕1/2；这不是完整协议成功率。** 证据与接续见[DCU验证报告](DCU_REMOTE_VALIDATION_20261023.md)。远程目录`/public/home/thty36/dcu_validation_20261023`，保留镜像自带Torch，离线仿真依赖已安装；官方50初始状态的任务、双相机渲染和步进均已通过。固定输入对照发现动作差异，主要视觉位置映射差异已用进程内兼容修复并经14次预测复查；剩余动作最大差约0.11，真实6回合诊断结束，官方完整60已启动（主/腕优先），详见远程`full60_positions_queue.json`。

## 本机最新结果

| 完整60回合策略 | 正常/20 | 主故障/20 | 腕故障/20 | 加权分数 |
|---|---:|---:|---:|---:|
| 历史双头raw NS1+L0 | 18 | 10 | 7 | 61.5 |
| 新运行时zero NS1+L0 | 16 | 18 | 7 | 69.5 |
| 新运行时raw NS10+L0 | 16 | 12 | 9 | 63.5 |
| 新运行时zero NS10+L0 | 16 | 13 | 12 | 69.5 |

后三行已完整60并由严格结果读取器核验，目录`outputs/fault_focus_device_scalar_20261023`。主故障18包含主黑9/10、主冻9/10；腕7为腕黑3/10、腕冻4/10。raw NS10腕9为腕黑6/10、腕冻3/10。**新候选正常从18降至16，不能当作整体无损升级。** 尚未达到正常20/20。

第三组`zero_fault_ns10_all60`已完成，主黑6/10、主冻7/10、腕黑6/10、腕冻6/10。三组均未保持正常18，控制器最终`completed_no_improvement`；不能拼接不同策略分项声称新的总成绩。STOP已存在，队列结束。本机固定输入模型诊断已结束，目前无本机VLM作业。远程DCU为独立机器，当前仅运行一个完整60回合评测，远程`full60_positions_queue.json`为准。

新运行时将Euler时间标量的`torch.tensor(...device...)`替换为`torch.full((),...device...)`，避免已观察到的CUDA标量创建停滞；源码SHA256记录在每份结果及experiment.json。191个时间值、简单Euler NS1/10和RNG检查通过；随后真实VLM五帧×NS1/10、old/new/repeat共30次预测逐位相同，见`outputs/whole_model_flow_scalar_audit_20261023/report.json`。这支持该标量改动在这些固定输入上等价，不能替代所有整回合比较。新评测还使用故障场景在前的顺序，正常下降原因未查明，不能将全部故障增益只归因于置零。原OMP2/无线程限制队列均已停止并保留不完整结果。

## 保留的工作与边界

- 正常最佳历史完整18/20：`outputs/clean_recovery_l0_20261023/step11000_ns10_recovery_l0.json`，`exports/clean80_20261022`显式NS10/NAS10+L0，仍失败8/10。
- 故障训练1500步已完成：`outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model`，234张量；原生完整60为13/12/5。真实DCU已核验该检查点可推理和继续训练。
- 联合视觉前缀3000步及后续11个正常候选筛选均结束，无20/20候选，详见`outputs/grasp_phase_feedback_search_20261023`。
- 定向训练入口支持`--fault-camera all|main|wrist`，默认采样序列及6项CPU检查通过。292张量的故障视觉前缀仅初始化，尚未训练或实测，不能推广。
- 故障轨迹CPU诊断：`outputs/dual_route_fault_diagnostics_20261023`。目标谓词仅作事后诊断，不进入策略；初始状态编号和真实故障标签同样不进入策略。
- 协作目录`D:\agent对话\DCU`，议题T010；其他模型只做CPU只读审查，不能与当前GPU作业并发训练。

容器及迁移命令见[容器手册](DCU_CONTAINER_MANUAL.md)，本机操作见[本机手册](LOCAL_OPTIMIZATION_RUNBOOK.md)。
