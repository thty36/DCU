# 本机优化与接续操作手册

**22:34最新：真实DCU已通过两套本地LoRA的加载、推理、BF16反向和内存优化器更新；整回合成功率仍待验证。** 见[DCU实测证据](DCU_REMOTE_VALIDATION_20261023.md)。本机当前目录为`outputs/fault_focus_device_scalar_20261023`，已有完整60结果zero NS1=16/18/7、raw NS10=16/12/9（正常/主/腕，各20）；正常下降，暂不推广。第三组zero NS10已结束，为16/13/12、69.5分；三组均未保持正常18，STOP已设置。真实DCU已通过LIBERO场景重置/双相机渲染/步进，正在处理固定输入视觉编码的跨版本差异。以下旧时间段记录作为历史；实时接续以[当前状态](CURRENT_STATUS_20261023.md)为准。


更新：2026-10-23 20:47。用户现在主要关注两路相机故障。联合3000和正常11候选筛选已结束，正常最佳仍18；当前故障队列`tmp/run_fault_focus_search_omp2_20261023.py`正在`outputs/fault_focus_search_omp2_20261023`串行跑zero NS1/raw NS10/zero NS10各完整60，并固定OMP/MKL/OpenBLAS/NumExpr各2线程。原无显式线程限制的`fault_focus_search_20261023`因单回合耗时异常已停止并保留5回合，未给完整分数。停止后续阶段用`tmp/fault_focus_stage_STOP`；已有输出目录不能重跑覆盖，具体阶段可按下文resume。容器启动、D盘Docker存储和DCU迁移基础命令见[容器手册](DCU_CONTAINER_MANUAL.md)；实时实验入口见[当前状态](CURRENT_STATUS_20261023.md)。此处命令为后续人工接续使用，当前已有GPU作业时不要重复启动。

## 1. 当前可复核的结果

| 策略 | 正常/20 | 主故障/20 | 腕故障/20 | 完整60分数 |
|---|---:|---:|---:|---:|
| 原11000步，NS1/NAS10 | 16 | 0 | 4 | 38 |
| 故障增强1500步，原生NS1/NAS10 | 13 | 12 | 5 | 51.5 |
| 正常头NS10+故障头NS1，输入健康选择+L0 | 18 | 10 | 7 | 61.5 |

正常单头NS10原生为17/20，加入L0为18/20。用户最终要求正常20/20，**尚未达到**。组合策略需要两套LoRA和运行时，不能只复制一个adapter后声称得到61.5。分项与限制见[完整故障对照](../outputs/fault_comparison_20261023.md)。

## 2. 环境与是否在运行

以下在Windows PowerShell、项目根目录执行：

```powershell
Set-Location 'D:\project\DCU'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HOME = 'D:\project\DCU\data\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MUJOCO_GL = 'glfw'
$env:PYTHONIOENCODING = 'utf-8'

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
Get-Content 'outputs\joint_prefix_clean_training_20261023\experiment.json' -Head 12
Get-Content 'outputs\grasp_phase_feedback_search_20261023\experiment.json' -Head 12
Get-Content 'outputs\fault_focus_search_omp2_20261023\experiment.json' -Head 12
```

核对日志更新时间、编号检查点和控制进程是否存活。陈旧`running`不能证明仍在运行；工具沙箱中的空进程列表也不能单独证明已停止。GPU进程列表中的桌面/聊天程序不等同于另一训练。严格只允许一个VLM训练或仿真作业。

历史主控制器`tmp/train_joint_prefix_clean_20261023.py`已完成联合训练132个LoRA张量3000步，B16/BF16、lr5e-5→1e-5、pFault0。旧74张量在之前的前缀单独训练中冻结；**联合训练阶段已更新这74张量**。

`tmp/joint_prefix_stage_STOP`已使其完整保存3000步后停止原验证顺序。后续`tmp/queue_phase_feedback_search_20261023.py`已完成11候选筛选，无20/20结果。旧prefix-strength等待器也已停止；当前只有故障专项队列使用GPU。

## 3. 阶段边界停止

```powershell
# 如需停止整条执行链，先停止后续队列，再让当前训练完整保存后退出。
Set-Content -LiteralPath 'tmp\fault_focus_stage_STOP' -Value 'manual stage-boundary stop'
Set-Content -LiteralPath 'tmp\grasp_phase_feedback_stage_STOP' -Value 'manual stage-boundary stop'
Set-Content -LiteralPath 'tmp\joint_prefix_stage_STOP' -Value 'manual stage-boundary stop'
```

停止文件不在训练中途强杀进程。训练阶段可持续至计划3000步完成，再停在验证边界。接续前确认原进程已结束、检查点已完整保存，再将对应停止文件改名归档；不要直接重跑已有输出目录。控制器会拒绝覆盖实验。

不要编辑当前执行阶段或后续已捕获阶段会校验的源码。训练看`training_source`；评测看当前`pretraining_screen_source`、`validation_source`或`source_sha256`。已经结束的阶段快照是历史证据；新阶段会重新捕获其所用源码。历史副本的存放位置改变了相对根路径，不能直接假设从`outputs/.../source`运行就能正确找到模型/数据。

## 4. 复测正常18/20配置

选择未存在的新输出目录，并确认GPU空闲：

```powershell
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path exports/clean80_20261022 `
  --scenario clean --episodes 20 --max-steps 500 --seed 42 `
  --n-action-steps 10 --num-inference-steps 10 --empty-grasp-recovery `
  --out outputs/manual_clean_l0_new/result.json `
  --record-dir outputs/manual_clean_l0_new/videos
```

L0连续8个正闭合提议且手指gap<.010m时开夹10控制步、清队列后重规划，最多3次，全部计入500步。策略不读取初始ID、物体GT或成功谓词；录像中的目标谓词只作事后诊断。

## 5. 复测故障模型与组合策略

原生故障头的历史13/12/5配置：

```powershell
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model `
  --scenario all --episodes 20 --max-steps 500 --seed 42 `
  --n-action-steps 10 --num-inference-steps 1 `
  --out outputs/manual_fault_native_new/result.json `
  --record-dir outputs/manual_fault_native_new/videos
```

组合策略的历史18/10/7配置：

```powershell
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path exports/clean80_20261022 `
  --fault-adapter-path outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model `
  --adapter-startup clean --fault-input-mode raw `
  --n-action-steps 10 --num-inference-steps 10 `
  --fault-n-action-steps 10 --fault-num-inference-steps 1 `
  --empty-grasp-recovery --scenario all --episodes 20 --max-steps 500 --seed 42 `
  --out outputs/manual_dual_raw_new/result.json `
  --record-dir outputs/manual_dual_raw_new/videos
```

历史报告保留了当时源码哈希；当前新源码复测须产生新报告，不把历史成绩直接视为新版本成绩。`fault-input-mode zero`仅有CPU输入检查，任务效果尚未测试；`adapter-startup fault`候选已在0/2号正常状态失败，不作为升级默认值。

## 6. 中断与结果判定

相同模型、源码、两头哈希、NS/NAS和协议的完整评测中断，可对同一`--out`添加`--resume`。程序检查已有连续前缀，从下一初始状态继续。若源码或模型已变，新建评测；不要修改报告哈希绕过校验。提前淘汰入口本身不支持resume。

正常达标必须是真实完整20/20、官方0..19、seed42、最多500控制步。难例探测和早停前缀只用于淘汰，未测回合不能计作成功，不输出完整成功率。完整60分数为`2*正常成功数 + 1.5*(主故障成功数+腕故障成功数)`。每个故障场景黑屏/冻结各10；当前分配为本地固定顺序。

## 7. 达标后的导出与迁移

只在已选出并完整实测的检查点上执行，替换实际编号路径，新建导出目录：

```powershell
.\.venv\Scripts\python.exe scripts/export_local_adapter.py `
  --checkpoint outputs/实际训练目录/train/checkpoints/实际编号/pretrained_model `
  --output-dir exports/实际达标模型新目录 `
  --n-action-steps 10 --num-inference-steps 10
```

采样设置使用达标报告中的真实值。导出工具仅复制模型/处理器并修正基座路径，**不自动打包L0、选择器、第二套故障头和入口**。整体策略还需复制相应运行时、精确命令、配置、两头SHA、完整报告及源码快照，并对导出副本实际加载核验。

迁移同时带基座、tokenizer/VLM缓存、实际数据快照和LIBERO纯资产；Windows junction不能代替Linux可用的数据目录，不复制Windows虚拟环境。DCU镜像使用DTK Torch2.9与LeRobot0.4.4，本机为CUDA Torch2.11与LeRobot0.6.1，需在目标环境适配并重新验证；保留DTK Torch。正式DCU单卡100小时条件和成功率不能由本机结果代证。
