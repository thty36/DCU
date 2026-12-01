# 2026-10-24 继续执行记录

本轮用户最新顺序为先整理工作，后续迁移真正比赛账号、分析未达标原因。**现有远程DCU是非比赛账号的验证环境。** 当前权威汇总与迁移操作见 [工作整理](WORK_SUMMARY_AND_NEXT_20261024.md)、[比赛账号迁移](TRANSFER_TO_COMPETITION_20261024.md)；约627MB可运行基线迁移集已校验，尚未上传比赛账号。

用户明确要求“现在继续干活”，GPT 已恢复执行主控；其他模型原有认领和发言保留。协作入口仍为 `D:\agent对话\DCU\接手先读.md`，本轮新增材料在 `07_交接\20261024_恢复执行`。

## 重置问题已经实测定位

LIBERO 在 hard reset 重建模型时，把关节属性采样器重复追加到 `object_property_initializers`，没有移除上次生成的条目。相同 seed42 每回合消耗不同数量的随机数，使后续采样的微波炉底座位置变化。固定底座属于 `sim.model.body_pos`，不在 47 维扁平动态状态里。

- 原生共享环境：采样器数 3→4，同一 init0、同一269步动作，成功→失败。证据：[增长诊断](../outputs/reset_sampler_growth_20261024/report.json)。
- 详细定位：唯一不同根 body 是 `microwave_1_main`，偏移约6～9mm；双相机和回放也不同。证据：[详细诊断](../outputs/reset_body_names_20261024/report.json)。
- 每回合重建原生环境：3→3→3，全部采集的相机、动态状态、模型位置、控制器和渲染参数逐位相同；同一动作三次成功。证据：[三次回放](../outputs/reset_fresh_environment_20261024/report.json)、[跨版本可移植入口复查](../outputs/reset_portable_fresh_20261024/report.json)。

这证明原生共享环境存在重置次数相关的场景变化；尚不能据此把历史各项差异全部归因于该问题。没有修改 LIBERO 安装包、官方初始状态、物理参数、动作、语言、目标和成功标准。正常/主/腕故障仍使用官方0..19、seed42、最多500控制步；只改变环境生命周期，并在结果中显式记录。

实际 DCU 的镜像0.4.4也已复现：共享环境采样器3→5→7，固定物体位置和图像变化；每回合新建原生环境后3→3→3，全部采集数组逐位一致。该次选定240步回放在两种模式下均3次成功，不能把本机共享回放的失败说成远程也失败。0.4.4终止时自动reset，使共享环境的重建次数还随此前成功次数变化；仅校对init_state编号或47维动态状态不足以确认相同场景。证据在 `outputs/dcu_remote_validation_20261024/progress_1440`。

## 当前评测与训练

1. [重置受控完整60](../outputs/reset_controlled_eval_20261024/experiment.json)：原clean80+fault1500、cleanNS10/NAS10、faultNS1/NAS10、观测健康选择故障相机后置零、L0恢复。`zero_ns1_full60.json` 是逐回合写入的结果，只有 `complete=true` 才是完整60。环境生命周期为 `fresh_native_per_episode`，禁止与历史 `shared_native_hard_reset` 结果直接晋级比较。
2. [腕部优化串行队列](../outputs/wrist_prefix_optimization_20261024/experiment.json)：先等待上项模型退出；用已有故障头实际测腕部NS10；随后审计新增292张量适配器，仅新增的58张量视觉前缀允许更新，旧234张量冻结；审计通过后训练600步，再测腕部NS10。如果实测优于同条件旧头，则独立跑完整60。不会拼接不同策略的分项分数。
3. 腕部训练只使用原34条任务2轨迹，50%正常、25%腕黑、25%腕初始帧冻结；batch16、BF16、视觉前缀范围、学习率5e-5衰减至1e-5、200步保存。基座、状态、动作和语言标签不改。600步为新训练；初始化文件本身仍是未训练，不能称为升级模型。
4. 相机分步候选 `scripts/camera_specific_adapter_policy.py` 只根据健康检测产生的相机键选择主1/腕10。CPU4项测试通过；它不接收评测器的真实故障标签或初始状态编号。收益必须以实际屏幕测试/完整60证明。

正常最终20/20尚未达到。受控完整60已完成：正常15/20，主相机16/20（黑9、冻7），腕部10/20（黑5、冻5），加权69.0；全部60回合固定模型位置SHA相同，采样器数量均为3。历史18/20仍保留为历史，不能冒充本轮成绩。

腕部600步训练已完成，新检查点 `outputs/wrist_prefix_optimization_20261024/train/checkpoints/000600/pretrained_model`，权重SHA `08d16c08dab61e87ec7174b1609bbd17ee6e05db18a2cb07d98cf26a7c0308e7`。保存后审计确认58个允许训练的视觉前缀张量变化，原234张量及4个预处理文件完全未变。同样腕部NS10下旧头7/20、新头9/20，但仍低于旧头NS1的10/20。新头主1/腕10的独立完整60已经结束：正常15、主13（黑6/冻7）、腕9（黑3/冻6），63.0分；不晋级。新头另测腕部NS1为9/20（黑4/冻5），也未超过旧头10/20。

后续串行队列 `outputs/normal_and_wrist_controls_20261024/experiment.json` 等待上述进程退出，再测新头腕部NS1完整20，以及正常NS10/NAS5、NS20/NAS10、四次动作平均三个候选。正常候选遇到第一个实际失败就停止，保留原始未完成结果和独立 `.screen.json`；这种前缀仅能否定20/20，不能估计成功率或拼接总分。

## DCU 迁移的训练损失兼容

实际镜像0.4.4源码在 `tmp/remote_smolvla_044/modeling_smolvla.py`：读取 `actions_id_pad`，保留32维，直接mean。本机0.6.1读取 `action_is_pad`，截取真实7维，按有效元素归一化。补丁 [training_loss_compat.py](remote/training_loss_compat.py) 逐字提取本机forward，只在新的训练进程中使用，安装前严格核验原方法AST，不修改安装包或权重，不改推理。

[CPU审计](../outputs/training_loss_compat_cpu_20261024/report.json) 五项通过，涵盖混合/无/全padding、两个reduction、真实7维/补齐32维的梯度，并检查Python3.11语法。原方法AST `f14f68a11e817120665338dbd59b42af513eba51f334795fe28a900bb8ea8027`；训练方法AST `a7eb306faa2e9891ee7eb7e80e3e1779a910a4a8767cc11a0d72143b773730da`。

实际 DCU 新审计已执行并通过。入口 `handoff/remote/audit_adapters_training_semantics_20261024.py` 对齐视觉位置和训练loss；clean74张量、fault234张量严格加载误差均0，14次预测均有限，全部可训练张量均有有限BF16梯度，临时AdamW更新成功。两套原权重文件未变。这证明真实DCU可执行该训练路径，尚未进行正式长程续训。原报告 `progress_1440/adapter_audit_training_semantics_20261024__report.json`，本地严格验证见 [验证报告](../outputs/dcu_remote_validation_20261024/validated_training_and_initial_arrays.json)。

## 远程状态与容器

远程旧full60已结束并取回，经过60回合、权重、基座与11个源码文件核验：正常17/20、主12/20（黑6、冻6）、腕5/20（黑2、冻3），59.5分；旧共享环境含0.4.4终止自动重置，不能与本轮本机重建环境的69.0分直接做同条件比较。[严格验证](../outputs/dcu_remote_validation_20261024/validated_full60.json)。

新的远程完整60 `fresh60_queue_20261024.json` 已在训练审计结束后串行启动。模型PID21204、队列PID21203，输出 `fresh60_zero_ns1_20261024/result.json`，仍使用原clean80+fault1500，未上传本机新292张量候选。每回合新建原生环境、clean→main→wrist、官方0..19、500步、seed42；正在执行，未完成时无总分。远程脚本未覆盖旧文件，17项源码SHA锁定。

跨平台初始状态对比：固定物体模型位置逐位相同；动态状态最大差6.32e-16；主/腕像素平均绝对差分别1.059/0.789（0..255）。这只是观察到的跨平台差异，不能单独归因于某一个库或硬件，更不能保证推理和任务结果逐位相同。

浏览器代理已连通，后台Jupyter的fetch可能积压；直接在本轮自有页签中导航Contents API再读DOM已验证可取回报告，脚本 `tmp/fetch_dcu_navigation_20261024.ps1`。不要重复启动现有独立作业或操作用户原始页签。本轮临时内核 `cba0cc8c-a661-44d7-8890-739b8e5ac84f` 与队列会话独立，可在最后清理自有资源。

本机 `dcu-smolvla` Docker容器继续停止，镜像与数据保留；当前计算使用本机`.venv`。容器恢复、D盘存储、DCU软件环境和离线迁移手册见原 [容器手册](DCU_CONTAINER_MANUAL.md) 与 [DCU验证报告](DCU_REMOTE_VALIDATION_20261023.md)。不替换镜像自带DTK Torch。
