# 新账号流程与已有成果的整合接续（2026-10-25）

本次已通过用户开启调试的Edge实查当前Jupyter实例、课程配方/推理产物及历史工作区；另已重新读取本地课程说明和ZIP源码。原课程文件未修改。证据保存在本机 `outputs/account_merge_20261025/account_inspection.json`。

当前链接与历史Jupyter会话的实例标识不同，但实查账号仍为b0154，home中的旧工作保留。正常/故障基线及100/200/300步续训权重SHA均匹配历史记录，不需要重新传输整套资源。

本次课程实际配方为两条轨迹 `[2,3]`、100步、batch1、rank8，从官方基座开始；单次推理失败。`inference_checkpoint.txt` 与 `last_experiment_checkpoint.txt` 一致，已排除本轮测错模型。目录名中的时间是服务器所写，不在此擅自解释为北京时间。

**本次接续验证已完成：** 在当前DCU上复用旧稳定双适配器，正常视觉初始状态0于312控制步成功；74/234/74张量加载误差均为0，视频完整解码通过。结果位于 `dcu_workspace/runs/merged_baseline_20261025_01/`，其中 `results_view.ipynb` 已嵌入录像，可直接打开播放。本次只验证1局，不作为正常20局成功率或完整60局成绩；没有重新训练或改动课程检查点指针。

## 1. 为什么照教程跑完，效果仍可能不好

| 核实项 | 课程新账号流程 | 已有项目成果 | 对结果的影响 |
| --- | --- | --- | --- |
| 训练数据 | `episodes_smoke.json=[2,3]`，630帧 | 同一任务的34条轨迹、9990帧 | 两条轨迹只用于快速验证，场景覆盖有限 |
| 训练量 | 100步、batch1、LoRA rank8 | 正常头累计11000步起点，rank64；另有故障匹配训练 | 课程示例本身就记录了单次推理失败，不能预期100步达到稳定成功 |
| 重跑是否续训 | 实际 `train_experiment.sh` 固定 `--policy.path=lerobot/smolvla_base` | 另有显式加载旧适配器的DCU续训脚本 | 改实验名再运行仍从基座开始，之前训练的权重不会自动累计 |
| 评测使用哪个模型 | 训练更新 `last_experiment_checkpoint.txt`，推理默认读 `last_checkpoint.txt` | 已有双适配器严格加载审计和路径记录 | 不显式指定 `CHECKPOINT`，可能评到旧模型 |
| 评测规模 | 正常视觉1局、500步 | 正常/主故障/腕故障各20局 | 单局视频不能代表整体成功率或综合分数 |
| 故障训练 | 课程脚本记录 `training_visual_augmentation=false` | 已有故障增强、相机健康检测、切换适配器、空抓恢复 | 正常视觉训练无法直接证明遮蔽或冻结条件下也能成功 |

以上区别已结合实际服务器配方及推理结果核对。本轮确实使用课程100步模型，未接入旧双适配器。训练覆盖与配置差异是明确存在的限制；不能仅凭单次失败证明唯一根因。

课程外部ZIP的默认轨迹文件是 `episodes_smoke.json`。离线镜像说明则宣称默认全部34条，两者需要以实际部署代码核对。教程还混有 b0131、b0154 的示例路径，不能整段照搬账号目录。

## 2. 之前哪些成果可以直接结合

优先复用已经验证的环境、完整数据和稳定策略；保留课程流程中环境检查、独立保存及视频查看步骤。

本次实查账号home：`/public/home/xdzs2026_b0154`。其中已有：

- `activate_dcu.sh`：激活持久化环境；避免重复安装或替换定制Torch。
- `smolvla/`：home中的环境及官方基座、视觉模型资源。
- `dcu_workspace/data/libero/`：已传输并逐文件校验的34条目标轨迹，9990帧。
- `dcu_workspace/payload/clean/`：正常头，74个LoRA张量，rank64。
- `dcu_workspace/payload/fault/`：稳定故障头，234个LoRA张量，rank64。
- `dcu_workspace/scripts/`：双头加载、预处理、视觉位置及训练损失兼容、健康检测、恢复和评测代码。
- `dcu_baseline_test_20261024/results/`：完整60局原始结果与失败证据。
- `dcu_workspace/runs/fault_continuation_20261024/`：DCU新增100/200/300步检查点、优化器状态及候选评测。

稳定策略实测：正常16/20，主故障17/20，腕故障5/20，内部加权65.0分。原始结果SHA为 `f13ec53bfe1bed5cba63aafcafe9c824e3a99ae478308a8b46f07f716e2a0977`。它使用正常头10次积分、故障头1次积分，每次执行10步动作；基于实际观测检测故障、置零坏视图并切头，包含空抓恢复。

正常失败已经CPU逐步回放：状态5、6、12没有满足放入判据，状态7满足放入但未关门。腕故障只有5/20成功，是当前主要短板。这些证据支持优先改善定位、放置和关门，而非重复重装环境。目标谓词只用于事后诊断，不作为策略输入。

已有兼容文件须随权重一起保留：本机训练环境与镜像的LeRobot/Transformers版本不同。仅复制一个LoRA文件或改目录名，不能保证预处理、视觉位置、动作归一化及训练损失语义保持一致。

## 3. 先查实际状态，再决定是否启动工作

新的只读脚本：`D:\project\DCU\scripts\inspect_smolvla_account.py`。只使用Python标准库；不联网、不导入Torch、不分配DCU、不安装依赖、不启动模型、不修改原文件。指定 `--out` 时仅创建一个不存在的新报告。

本次已确认账号为b0154；脚本放在已有工作区的scripts中：

```bash
python3 /public/home/xdzs2026_b0154/dcu_workspace/scripts/inspect_smolvla_account.py \
  --home /public/home/xdzs2026_b0154 \
  --course-root /root/smolvla
```

如果 `/root/smolvla` 不存在，省略 `--course-root`。检查内容包括：

1. 课程轨迹列表、最近训练配方和两个检查点指针是否一致，以及实际单次推理使用的模型。
2. 已有正常/故障头的SHA、配置及预处理状态文件；候选检查点与保存记录是否匹配。
3. 300步续训的保存状态、完整60局文件或部分进度。
4. 可能存在的训练/评测进程。进程名检查只是线索，不代表已经确认DCU空闲。

报告中的训练manifest只表示清单声明；本脚本不再次校验全部视频。其60局汇总只核对布尔结果数和关键协议元数据，不代替原有独立加载/场景/源码审计。

以后换成真正的新账号时，先检查挂载资源，再使用 `handoff/COMPETITION_TRANSFER_20261024` 迁移集和独立目录完成校验。不要把旧账号脚本的硬编码路径直接替换后就启动训练；模型、tokenizer、数据及持久化入口都需要核对。本次无需重新迁移。

## 4. 300步候选先收尾，不能直接当成更好的模型

本次服务器实查：训练300步已完成，评测停在 **48/60局：正常19/20、主故障15/20、腕故障5/8**，`complete=false`。状态文件仍写running，但当前没有对应模型任务进程；按中断记录，不能称仍在评测或计算完整综合分数。原始状态、日志和部分结果保留。

新增300步从旧fault1500权重继续，优化器重新初始化，使用batch8、BF16、学习率1e-5衰减至2e-6，训练输入按25%正常、25%主黑、50%腕黑混合。没有改原正常头或原故障头。300步权重SHA为 `ddc47f3e68fe7588aa61429589f7891589d70d079ff693fdf92ab4e0dbc77f16`。

本次已读取下列文件：

```text
dcu_workspace/fault_continuation_20261024_state.json
dcu_workspace/runs/fault_continuation_20261024/results/final_full60.json
dcu_workspace/runs/fault_continuation_20261024/evaluation.log
```

该候选仍未晋级；后续如恢复或重测，须检查源文件、权重、协议、物体位置、三组分项和失败录像。正常头未改，因此16→19不能直接解释为故障续训收益；需复核相同运行时的重复性。已有结果不应按不同候选的最好分项拼接。

## 5. 后续推理与训练入口

仅演示课程新模型时，务必显式传入本次训练的路径：

```bash
cd "$START_ROOT"
CHECKPOINT="$(cat last_experiment_checkpoint.txt)" bash eval_smoke.sh
python show_result.py
```

这个入口仍只是课程正常单局演示。它不会自动接入已有的双头策略。

本次另提供 `smolvla_start/run_previous_baseline.sh`，用于显式调用之前的稳定正常/故障头和现有兼容代码，在全新目录运行正常视觉初始状态0并生成录像Notebook。每次运行均另建目录，不会覆盖课程100步模型或更新其指针：

```bash
bash /public/home/xdzs2026_b0154/smolvla_start/run_previous_baseline.sh
```

此入口不重新训练、不安装依赖；默认单局接续验证，不能据此报告正常20局成功率。原60局证据继续作为稳定策略的历史成绩。

恢复已验证策略时，在实际确认旧home存在、现有任务结束后使用 `activate_dcu.sh` 和已有完整60局入口；可执行命令见 `handoff/TEST_ACCOUNT_B0154_20261024.md` 的“在测试账号终端中查看和复测”。所有新输出另建目录，保留原报告及原权重。

真正继续训练已有模型时，需显式加载已有适配器、保持rank及作用层一致、使用完整34条轨迹，并保留处理器及兼容代码。现有300步控制器有固定账号、固定输出目录和防重复机制，已经执行过的同名入口不可再启动。下一实验应在本轮最终结果核实后另建配置和输出，针对腕相机缺失及正常放置/关门失败设计对照。

不需要再按课程100步流程从基座重复训练来“叠加”历史工作；这种运行不会接续旧权重。正常20/20仍未达到，所有当前分数均为内部自测，尚非官方比赛成绩。

## 6. 本机保底与证据

已有完整本机镜像：`dcu-smolvla-local:backup-20261025-step300`；归档约10.34GB，包含环境、完整允许训练数据、旧基线和三份新检查点。恢复说明在 `backups/local_image_20261024/README.md`。本次无需为了查问题启动或重建Docker。

本次依据：

- `D:\实验室\DCU\校内赛环境配置-实力流程2\新账号实操流程.md`
- 同目录的 `离线镜像使用流程--蔡.md` 和 `smolvla_course_code.zip`
- `outputs/dcu_test_b0154_20261024/artifacts/results/baseline_fresh_full60.json`
- `outputs/dcu_test_b0154_20261024/independently_validated_round.json`
- `handoff/B0154_DIAGNOSIS_20261024.md`
- `outputs/dcu_wrist_train_20261024/latest_snapshot.json`
- `handoff/remote/train_dcu_fault_continuation_20261024.py`
- `backups/local_image_20261024/backup_summary.json`
