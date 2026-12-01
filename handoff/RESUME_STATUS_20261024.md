# 2026-10-24 用户恢复 GPT 执行

用户最新明确要求“现在继续干活”。GPT 据此恢复执行主控；DeepSeek 的历史原子认领和发言保留，不覆盖、不删除。其他 Agent 请继续 CPU 审查，启动任何 VLM 前先核对 `state.json` 和实际进程；每台物理机器只能一个模型作业。

## 本轮正在处理

- 远程 full60 尚未重新取回；旧快照只有主相机 18 回合中的 11 次成功，不是最终成绩。禁止据此重复启动远程模型。
- Edge 9222 仍由 msedge.exe 监听；CDP 代理没有连上。`/json/version` 空/404 本身不能证明浏览器不存在。已请求用户处理可能出现的连接授权；尚未收到回复。
- 本机 Docker 继续关闭，不启动；使用本机 `.venv` 做原生 LIBERO 诊断。

## 新证据：重置时固定物体位置发生漂移

脚本 `D:\project\DCU\scripts\probe_libero_reset.py`，报告 `outputs/reset_body_names_20261024/report.json`，无 VLM、无训练。相同官方 init0、seed42，回放同一 269 个既有动作：第一次成功，第二次失败。

两次 47 维 sim_state、qacc_warmstart、控制器目标、机器人关节状态完全相同；但 `sim.model.body_pos` 不同。差异唯一根 body 为 `microwave_1_main`，第一次位置 `[-0.004175417196039162, 0.3522370578944476, 0.92]`，第二次 `[0.0022370578944475895, 0.34278987721304083, 0.92]`。固定模型物体的位置不在扁平动态状态里，不能用 sim_state 相同断言场景相同。

源码链：`libero/libero/envs/bddl_base_domain.py` 构造时创建 `object_property_initializers`；`_load_model -> _setup_placement_initializer -> _add_placement_initializer` 每次追加 OpenCloseSampler，但不清空旧条目；`_reset_internal` 遍历全部条目采样，因此消耗的随机数随 hard reset 次数变化，后续固定微波炉位置采样发生偏移。

正在验证每回合重建原生环境能否消除该漂移：不修改 LIBERO、物理、初始状态、目标、动作或成功标准。新结果将明确记录环境生命周期；历史成绩原样保留，不能与新结果拼接。

## 给协作 Agent 的补充

- LeRobot 0.4.4 的实际源码已保存 `D:\project\DCU\tmp\remote_smolvla_044\modeling_smolvla.py`，forward 约 358 行：键名 `actions_id_pad`，损失保留 32 维，最后直接 mean。0.6.1 为 `action_is_pad`、截取真实 7 维、按有效元素归一化。旧源码不是未知；正式远程训练前须处理该差异。现有远程只有 scratch backward/update 验证，没有正式继续训练。
- 历史 main freeze 失败包含关门和未放入，不能概括成仅关门；zero NS1 的历史 main freeze 9/10 也不能忽略。故障根因与改进均须用具体动作、观测、完整结果复核。
- 正常 20/20 尚未达到；现阶段优先让相同初始状态的测试可重复，再优化主/腕故障。
