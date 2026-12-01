**2026-10-27训练接手入口：** [新旧模型训练交接](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/README.md)。老2500已完整保存待验证；新16000状态需重连核实。后续训练先读本入口，下方2026-10-23～25内容为历史。

# DCU 竞赛任务二 — SmolVLA 视觉故障鲁棒性 本地复现环境

**2026-10-25真实续训至2000步已完成：** 从课程001000恢复模型、优化器、调度器和RNG，新增1000次更新，独立保存001500/002000；恢复及最终优化器计数、权重有限值、源检查点不变均核验通过。002000按课程流程单局推理仍为0/1，视频完整解码通过。两份完整检查点已备份本机，见[续训记录](handoff/DOCUMENT_RESUME_2000_20261025.md)。

**2026-10-25按用户文档的新训练已完成：** 保持课程原入口，完整34轨迹/9990帧，从官方基座新训练1000步（rank8、batch1），保存并显式重载本轮检查点，单局500控制步失败0/1，500帧录像解码通过。源码、原始数据、74张量有限值及1000步优化器状态核验通过，完整产物已存本机。见[本轮文档流程记录](handoff/DOCUMENT_FULL34_1000_20261025.md)。这是本轮新训练结果，与下方旧稳定模型单局成功的演示分开记录。

**2026-10-25新账号流程实查：** 当前b0154的新实例保留全部旧模型及数据。本轮课程实际只训练两条轨迹/100步，正确加载该新模型后单局失败；已新增复用旧稳定双适配器的独立推理入口，当前DCU正常单局312步成功，视频解码及原始报告/Notebook校验通过，未重训、未覆盖课程模型。整合说明见[新账号接续流程](handoff/MERGED_NEW_ACCOUNT_RUNBOOK_20261025.md)，本次证据见[接续结果](outputs/account_merge_20261025/README.md)。旧300步候选评测实际中断于48/60局（正常19/20、主15/20、腕5/8），状态文件的running已失实，不能算完整分数或自动晋级。

**2026-10-25：DCU续训300步已完成，并已保存本机新镜像及完整Docker归档。** 标签 `dcu-smolvla-local:backup-20261025-step300`，归档约10.34GB；包含三份检查点、优化器状态、完整允许训练数据及运行代码，离线文件/依赖/数据核验通过，原镜像保留。加载命令见[本地镜像备份说明](backups/local_image_20261024/README.md)，状态及校验值见[完成记录](backups/local_image_20261024/backup_summary.json)。候选评测后来中断，未晋级；下文60局16/17/5是续训前稳定基线。新提供的课程配置核对见[课程配置说明](handoff/COURSE_CONFIG_REVIEW_20261024.md)。

**2026-10-24 b0154测试账号：完整60局已结束并独立复核，正常16/20、主相机故障17/20、腕相机故障5/20，内部加权65.0分。** home环境的真实DCU计算与500步仿真回放均通过。后续直接使用 `/public/home/xdzs2026_b0154/` 内现有目录，无需重新搭建。先读[持久化与统一评测说明](handoff/PERSISTENT_HOME_AND_EVALUATION_20261024.md)、[测试账号操作说明](handoff/TEST_ACCOUNT_B0154_20261024.md)和[失败诊断](handoff/B0154_DIAGNOSIS_20261024.md)。正常100%尚未达到，未进行比赛提交；下文为历史记录。

**2026-10-24最新：当前远程DCU属于非比赛账号的验证环境。** 用户现阶段先整理工作，后续把可运行基线迁移到真正比赛账号并分析未达标原因。请先读[工作整理与后续任务](handoff/WORK_SUMMARY_AND_NEXT_20261024.md)、[比赛账号迁移说明](handoff/TRANSFER_TO_COMPETITION_20261024.md)及[实时快照](handoff/LIVE_PROGRESS_20261024.md)。迁移集在`handoff/COMPETITION_TRANSFER_20261024`，约627MB，已逐文件校验和ZIP完整性验证，尚未上传比赛账号。受控基线正常/主/腕为15/16/10、69.0分；新600步候选15/13/9、63.0分，不晋级。正常20/20尚未达到。下方旧时间记录均为历史。

**22:34最新：真实DCU已通过两套本地LoRA的加载、推理、BF16反向和内存优化器更新；整回合成功率仍待验证。** 见[DCU实测证据](handoff/DCU_REMOTE_VALIDATION_20261023.md)。本机当前目录为`outputs/fault_focus_device_scalar_20261023`，已有完整60结果zero NS1=16/18/7、raw NS10=16/12/9（正常/主/腕，各20）；正常下降，暂不推广。第三组zero NS10已结束，为16/13/12、69.5分；三组均未保持正常18，STOP已设置。真实DCU已通过LIBERO场景重置/双相机渲染/步进，正在处理固定输入视觉编码的跨版本差异。以下旧时间段记录作为历史；实时接续以[当前状态](handoff/CURRENT_STATUS_20261023.md)为准。


基于海光 DCU 平台的 VLA 具身模型视觉故障条件下机器人操作能力优化 —— 本机（Windows + RTX 5070 Ti Laptop GPU，12 GB 显存）训练/评测环境。

交接入口（2026-10-23）：[直接转发给后续Agent的任务](handoff/FORWARD_TO_AGENT.md)、[容器操作与迁移手册](handoff/DCU_CONTAINER_MANUAL.md)、[任务要求与验收清单](handoff/NEXT_AGENT_TASKS.md)。交接时Docker引擎未运行，上一轮训练已中断，详情见交接快照；不要依据历史`running`字段判断仍在训练。

## 当前任务（2026-10-23）

用户将正常视觉目标提高到 **20/20（100%）**，并要求继续改善其他故障。可靠起点是累计11000步的16/20模型，20/20尚未达到。`outputs/clean100_20261023/experiment.json` 记录batch16、workers0、BF16、chunk10、执行间隔10、采样1的续训；在1000步检查点完整保存后，主控主动结束原计划2000步阶段的后半段，先比较推理设置。日志最后1003步，额外3步未保存；保存端点累计12000更新，不能写成计划2000步已完成。

原生VLA的完整正常最佳 **17/20（85%）**：原11000步权重、chunk10、执行间隔10、积分步数10，失败8/10/12；文件`outputs/clean_inference_controls_20261023/step11000_nas10_ns10.json`。权重未改，使用`exports/clean80_20261022`时需显式加`--num-inference-steps 10`才能复现此结果，不能沿用目录默认1步并声称85%。加入空夹恢复后的整体策略已到18/20，见下文；不能将整体策略成绩称为单独LoRA权重的成绩。

原推理对照已在阶段边界停止，见`outputs/clean_inference_controls_20261023/experiment.json`和`report.md`；剩余计划不代表已经执行。中间积分步数5对照为15/20，见`outputs/clean_ns5_20261023`。目标仍是20/20。

扩大LoRA训练已完成：`outputs/expanded_expert_training_20261023`。专家LoRA从约2.97M扩至14.05M，新增分支初始贡献为零、旧74张量完全保留；实际234张量加载误差0，5个训练帧初始预测与原模型差0。采用lr1e-4→2e-5、batch32/workers1/BF16训练1500步。完整clean20分别为500步13/20、1000步14/20、1500步NS1为17/20、1500步NS10为15/20。新模型单步采样可达到17/20，但未超过原模型10步采样的最佳成功数；20/20尚未达到。

空夹恢复L0已完成：`outputs/clean_recovery_l0_20261023`，整体正常 **18/20（90%）**，修复12号，8/10仍失败；原17个成功回合结果和控制步数均保持一致。连续8个正闭合提议且手指gap<.010m时，原位零笛卡尔运动、开夹10控制步、清预测队列后重规划，最多3次，所有动作计入500步。

后续对照均已完成：`outputs/clean_recovery_l1_20261023`返回本回合自己记录的预抓取姿态上方2cm，18/20；`outputs/clean_recovery_sampling_20261023`返回原高度并在空夹后统一改为1步积分，18/20；`outputs/clean_gripper_hysteresis_20261023`的三组全局夹爪闭合阈值.25/.5/.1、开夹阈值-.1全部18/20，均仍失败8/10。返回动作实际完成、无超时；恢复只读机器人自身状态/动作，不读取物体GT、成功谓词或评测ID，不重置环境或种子，所有动作计入500控制步。

`outputs/grasp_phase_clean_20261023`零噪声NS10+L0已完整测得14/20，不采用。抓取阶段加权训练已**完整完成新增1000步**，B16/workers1/BF16、lr1e-4→2e-5，250/500/750/1000编号检查点均保存；原34轨迹各自首次正闭合前后20帧抽样权重3，其余1，动作/状态/语言标签不变。1394/9990原始帧属于加权窗口，预期抽样概率约32.7%。该控制器在训练完成后的评测阶段边界主动停止以调整验证次序，不是训练中断。

`outputs/normal_feedback_weighted_controls_20261023`完整结果：原权重NAS5/NS10+L0为17/20；加权250步NS10+L0为12/20。该控制器在阶段边界停止，其他原计划候选没有在此目录执行。

视觉前缀分支：`outputs/visual_prefix_clean_training_20261023`已完整训练1000步，冻结旧74个动作适配器张量，仅训练58个新增视觉/文本前缀LoRA张量（约371万参数）。132张量初始加载/5帧预测等价及GPU真实反向审计均通过；四检查点旧74张量保持完全一致。250/500步NS10首次失败2号，1000步NS10首次失败8号，1000步NS1首次失败0号；都是提前淘汰前缀，未测部分不估分。

第一版组合策略完整60：`outputs/dual_route_evaluation_20261023/raw_route_all60.json`，**正常18/20、主10/20、腕7/20，分数61.5**。正常结果与步数和原L0逐项一致、误切换0；四故障9/1/3/4（各/10），相对原生故障头主冻结下降2、腕冻结上升2，故障合计仍17/40。后续fault-first候选随对话中断只完成正常0..3，0/2已失败，保留部分结果并淘汰，不能称为完整60。

20:47最新：当前故障专项已因耗时异常切至限制CPU线程的新目录`outputs/fault_focus_search_omp2_20261023`，原目录只保留5回合部分结果，不估分。联合132张量3000步已于20:08完整完成；后续`grasp_phase_feedback_search_20261023`的11候选均未通过正常100%目标，正常最佳仍18/20。用户最新要求主要关注两路相机故障，当前唯一GPU为`outputs/fault_focus_search_omp2_20261023`，串行完整60比较故障检测后置零/原图与故障头NS1/NS10，第一组zero NS1正在运行，尚无新成绩。运行时源码冻结，阶段边界停止标记`tmp/fault_focus_stage_STOP`。操作与接续见`handoff/LOCAL_OPTIMIZATION_RUNBOOK.md`，实时状态见`handoff/CURRENT_STATUS_20261023.md`。

故障匹配训练1500步已完成，见`outputs/matched_fault_training_20261023`。完整60回合`outputs/matched_fault_evaluation_20261023/native_step1500_all60.json`为 **正常13/20、主相机12/20、腕部5/20，分数51.5**；原60回合基线16/0/4、38。分项主黑9/10、主冻3/10、腕黑3/10、腕冻2/10。主故障提升，但正常下降、腕黑屏由4降至3，尚不满足最终正常20/20接纳条件。普通expanded对照未测完整60，不能宣称完整匹配消融已完成。输入健康选择适配器仍待真实双权重加载审计和整回合验证。

CPU静态图像校准已完成：`outputs/official_grasp_calibration_20261023_v3`。31/34条原始轨迹可提取特征，留一验证XY中位误差约18mm、P90约35mm，方向中位约10度，精度不足，未接入策略。异常图片与分析均保留，没有引入额外机器人轨迹。详细最新记录见`outputs/optimization_progress_20261023.md`。

原60回合故障逐步记录的CPU诊断在`outputs/fault_trace_diagnostics_20261023`；主冻10/10从未发闭夹指令、主黑平均19.6次夹爪符号切换。诊断和目标谓词只用于事后分析，不作为策略输入。协作正式议题和结论在`D:\agent对话\DCU\01_议题`、`03_结论`，按`00_协议.md`及`state.json`协调。

其他模型协作目录：`D:\agent对话\DCU`，按话题追加署名和时间，开始GPU工作前协调。当前主执行负责GPU实验，其他模型可先只读分析失败录像、相机健康包装器和故障训练方案。正常失败基线ID为4、12、13、18，不能按ID选择策略。后续故障模型最终接纳条件也提高到正常20/20；原80%条件只作为历史阶段记录。

## 正常视觉能力历史进度（2026-10-22）

此前已达到80%阶段目标：同一赛题前20个官方初始状态，正常视觉**16/20（80%）**，固定seed42、每回合最多500步。累计11000次更新模型已完成评测，作为本轮100%目标的可靠起点。

推荐使用已核验的迁移副本 `exports/clean80_20261022`，保留实测配置：预测长度10、执行间隔10、采样1。模型说明及本机复现命令见该目录的 `README.md`；完整报告见 `outputs/clean_continue10k_20261022/final_report.md`，原始逐回合结果为 `round_02_step1000_clean20.json`。导出权重加载74个张量零误差，归一化文件与达标检查点完全一致。

累计9000次更新的短预测模型（chunk_size=10）取得13/20；在同一权重上分别调整执行间隔和采样次数，两项完整对照也都是13/20。对照结果、全部回合录像和参数见 `outputs/clean_controls_20261022/report.md`，原始模型在 `outputs/clean_shortchunk_20261022/round_01/checkpoints/002000/pretrained_model`。之后每1000次更新做一次完整评测，记录见 `outputs/clean_continue10k_20261022/report.md`。

累计10000次更新取得14/20（70%），再续训1000次更新达到16/20（80%）。达标检查点为 `outputs/clean_continue10k_20261022/round_02/checkpoints/001000/pretrained_model`，20个回合的录像保存在 `outputs/clean_continue10k_20261022/round_02_step1000_clean20_videos`。

这些初始状态被重复用于选择模型，结果是本地开发基准，不是独立泛化测试或三场景比赛总分。80%基线阶段仅训练正常视觉，目标DCU上的兼容性与成功率仍需迁移后验证。下文早期300步/3000步实验和导出目录保留作历史记录。

## 相机遮蔽和冻结测试（基线已测，待继续优化）

已对上述80%导出模型完成本地完整60回合基线：正常16/20、主相机故障0/20、腕部相机故障4/20，本地加权分数38。主/腕故障各包含10次整路黑屏和10次同一回合首帧冻结；腕部4次成功均来自黑屏，冻结为0/10。正常视觉达标不能直接视为相机故障下也有同等能力。

原对照计划从同一80%模型分别普通续训和故障增强续训，采用相同1000步、batch32、BF16、LoRA64及推理配置，各自再做完整60回合。故障增强仅改变视觉输入，正常/四类故障按50%/各12.5%的概率抽样。后续仍以正常至少16/20、故障平均成功率及加权分数提高为选择条件。完整参数、各故障类型成功数和阶段进度见 `outputs/fault_robustness_20261022/report.md` 及 `optimization.json`，原模型保持可用。

上述对照计划实际中断于普通训练451/1000步，没有保存的编号检查点，故障增强尚未执行。相关状态已改为`interrupted`并保留原JSON；不能把计划、部分训练或相机健康检测的CPU单元检查当作已有优化效果。后续Agent应按交接文档新建实验继续。

## 赛题要点

| 项 | 内容 |
|---|---|
| 基础模型 | `lerobot/smolvla_base`（SmolVLA ~450M，参数高效微调） |
| 训练数据 | `lerobot/libero` 中 `task_index=2`："put the yellow and white mug in the microwave and close it"（34 episodes / 9990 帧） |
| LIBERO 任务 | `libero_10` suite，**task_id=9**（KITCHEN_SCENE6），官方 50 个初始状态 |
| 评测协议 | 3 场景 × 20 episodes；故障场景 = 10 次整路黑屏 + 10 次首帧冻结；policy_seed=42；每 episode ≤500 步 |
| 评分 | `Score = 100×(0.4×SR_clean + 0.6×(SR主相机故障+SR腕部故障)/2)` |
| 硬件 | 比赛在海光 DCU-BW1000（torch_dtu，ROCm-HIP 生态）；本地用 NVIDIA 开发，代码保持设备无关（`cuda` 字符串、无编译型 CUDA 扩展） |

## 环境总览（已验证可用）

- Windows 11 + Python 3.12.10（`D:\project\DCU\.venv`，uv 创建）
- torch 2.11.0+cu130（RTX 5070 sm_120 必须用 cu128+；驱动 ≥580）
- lerobot 0.6.1（含 PEFT/LoRA 官方集成）+ peft 0.21.2
- hf-libero 0.1.4（HuggingFace 维护的 LIBERO 分发，mujoco 3.8 新绑定）+ robosuite 1.4.0
- LIBERO 仿真在**原生 Windows 用 `MUJOCO_GL=glfw` 渲染**（EGL/osmesa 仅 Linux；无需 WSL）

## 目录结构

```
D:\project\DCU\
├── .venv\                      # Python 环境
├── models\smolvla_base\        # 基座模型（906MB，已校验）
├── data\
│   ├── hf\                     # HF 缓存（HF_HOME；含 SmolVLM2 骨干、数据集缓存）
│   ├── libero_local\           # → 数据集快照的 junction（meta/data/videos）
│   └── meta\                   # tasks/episodes 元数据 + task2 episode 列表
├── scripts\
│   ├── patch_windows_env.py    # ★ Windows 补丁（重装依赖后必须重跑）
│   ├── download_task2_dataset.py / download_libero_assets.py / download_smolvlm2.py
│   ├── train_smoke.sh          # LoRA 冒烟训练（30 步）
│   ├── train_full.sh           # 正式 LoRA 训练
│   ├── eval_libero_faults.py   # ★ 竞赛协议故障注入评测
│   └── test_libero_windows.py  # LIBERO 环境 sanity check
├── outputs\                    # 训练 checkpoint 与评测结果
├── logs\
└── tmp\
```

## 快速上手

```bash
# 0) 激活环境（Git Bash）
cd D:/project/DCU
export HF_HOME="D:/project/DCU/data/hf" HF_HUB_OFFLINE=1

# 1) LIBERO 环境 sanity check（应打印 SUCCESS）
MUJOCO_GL=glfw .venv/Scripts/python.exe scripts/test_libero_windows.py

# 2) LoRA 冒烟训练（30 步，验证流水线）
bash scripts/train_smoke.sh

# 3) 竞赛评测（3 场景 × 20 episodes，含黑屏/首帧冻结注入）
MUJOCO_GL=glfw .venv/Scripts/python.exe scripts/eval_libero_faults.py \
  --policy.path outputs/smoke_lora/checkpoints/000030/pretrained_model

# 单场景快速验证
MUJOCO_GL=glfw .venv/Scripts/python.exe scripts/eval_libero_faults.py \
  --policy.path <checkpoint> --scenario image --episodes 4 --max-steps 100
```

## 关键技术细节（踩坑记录）

### 网络（国内）
- HF 主站间歇可达；**Xet CDN（cas-server.xethub.hf.co）不可达** → 必须 `HF_HUB_DISABLE_XET=1`
- 下载走 `HF_ENDPOINT=https://hf-mirror.com`，大文件用 `tmp/robust_fetch.sh`（断点续传 + 重试 + 双端点）
- 坑：hf-mirror 偶发对 `resolve/main` 返回 **404 HTML 页（约 58KB）且 HTTP 200**，下载后必须校验文件头（safetensors 以二进制 header 开头，HTML 以 `<` 开头）
- pip 用阿里云镜像：`-i https://mirrors.aliyun.com/pypi/simple/`；torch 用 `--find-links https://mirrors.aliyun.com/pytorch-wheels/cu130/`

### LIBERO on Windows（`scripts/patch_windows_env.py` 一键修复）
1. `robosuite/utils/binding_utils.py`：Windows 下无条件 `WinDLL("mujoco.dll")` → 包 try/except（`import mujoco` 已加载原生库）
2. `robosuite/macros.py`：`MUJOCO_GPU_RENDERING=True` 会把 `MUJOCO_GL` 强改为 egl（Windows 无 EGL）→ 改为 False，保留 glfw
3. `~/.libero/config.yaml`：预生成，避免首次 import 交互式提问
4. LIBERO 3D 资产（406MB）下载到 `site-packages/libero/libero/assets/`（场景代码硬编码读包内路径）
5. `robosuite/utils/log_utils.py`：日志路径改用 `tempfile.gettempdir()`，避免 Linux `/tmp/robosuite.log` 在 Windows 解析成项目之外的 `D:\tmp\robosuite.log`。

### 观测/动作映射（lerobot 官方 LiberoProcessorStep 逻辑）
- 相机：`agentview_image` → `observation.images.image`（主）；`robot0_eye_in_hand_image` → `image2`（腕）
- **图像需 180° 翻转**（H、W 双翻转）才与训练数据分布一致
- 状态 8 维 = eef_pos(3) + eef_quat→axisangle(3) + gripper_qpos(2)
- 动作 7 维 OSC_POSE（relative/delta 模式，`control_mode=relative`）
- 基座模型预训练配置是 6 维动作/3 相机（camera1/2/3）；微调时用数据集特征覆盖（7 维/2 相机），并用 `--rename_map` 把 `image→camera1、image2→camera2`（策略允许相机超集）

### 训练配置
- `--peft.method_type LORA --peft.r 32 --peft.lora_alpha 32`（默认作用于 VLM expert 的 q/v 投影等）
- `--policy.push_to_hub false`（基座配置自带 push_to_hub=true 会报 repo_id 缺失）
- `--dataset.root D:/project/DCU/data/libero_local` 显式本地路径（否则触发 HF 在线版本检查）
- 冒烟训练实测：batch 4、~2.6 step/s（RTX 5070，30 步 35 秒），显存充裕

### 赛题策略备忘（后续优化方向）
- 赛规允许训练时对官方观测做整路屏蔽/首帧冻结增强（不许改动作/状态/语言标签）→ 在 dataloader 加故障增强是提分关键
- 双向目标：clean 0.4 权重 + fault 0.6 权重 → 故障增强比例 ~40-50% 可能较优
- 评测脚本支持赛题的 3×20 协议和评分公式，可用于本地对照；正式成绩以比赛平台为准

## 从零重建环境（备忘）

```bash
uv venv -p 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -i https://mirrors.aliyun.com/pypi/simple/ \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu130/ \
  "torch==2.11.0+cu130" "torchvision==0.26.0+cu130"
uv pip install --python .venv/Scripts/python.exe -i https://mirrors.aliyun.com/pypi/simple/ \
  "lerobot[smolvla,dataset,training]" peft av pyarrow pandas
uv pip install --python .venv/Scripts/python.exe --no-deps -i https://mirrors.aliyun.com/pypi/simple/ hf-libero
uv pip install --python .venv/Scripts/python.exe -i https://mirrors.aliyun.com/pypi/simple/ \
  bddl==1.0.1 easydict glfw h5py "hydra-core==1.3.2" imageio imageio-ffmpeg matplotlib \
  "mujoco==3.8.1" numba opencv-python pyopengl scipy tensorboard tensorboardx thop future protobuf
uv pip install --python .venv/Scripts/python.exe --no-deps -i https://mirrors.aliyun.com/pypi/simple/ "robomimic==0.2.0"
.venv/Scripts/python.exe scripts/patch_windows_env.py      # ★ Windows 补丁
.venv/Scripts/python.exe scripts/download_libero_assets.py # LIBERO 3D 资产
# 数据集/模型：scripts/download_task2_dataset.py、download_smolvlm2.py、tmp/robust_fetch.sh
# 注意：robomimic/hf-libero 的 egl-probe 依赖被故意跳过（Windows 无意义且编译失败）
```

## DCU Docker 工作环境（2026-10-21）

目标镜像：

```text
appstore.scnet.cn:5000/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel
```

镜像已完整拉取，包含 63 层，压缩总量约 7.61 GB，Docker 报告大小约 32.37 GB。镜像摘要为 `sha256:983774ba95ed0a302eb384f4fdf9dcabb9cc6273fb51ac93b7395f066ac0f875`。

Docker 镜像、容器和卷的数据磁盘已迁移到 `D:\DockerData\docker-desktop\disk\docker_data.vhdx`。原路径 `C:\Users\fanchengpeng\AppData\Local\Docker\wsl\disk` 通过目录联接指向 D 盘。迁移时已校验完整副本的 SHA-256，Docker 重启后原有 3 个容器和 4 个镜像可正常读取。D 盘的这个目录是 Docker 持久化数据，请按 Docker 存储管理。

后续 Linux/DTK 相关开发可使用已配置的 `dcu-smolvla` 容器；先核对当前Docker引擎及容器状态，以下为历史配置：

| 项目 | 容器配置 |
|---|---|
| 工作目录 | `/workspace/DCU`，读写挂载本机 `D:\project\DCU` |
| 默认 Python | `/root/smolvla/venv/bin/python`，Python 3.11.9 |
| PyTorch | 包版本 `2.9.0+das.opt1.dtk2604`，运行时版本 `2.9.0`，HIP 6.3.26093 |
| SmolVLA 环境 | LeRobot 0.4.4、torchvision 0.24.0、transformers 4.57.6 |
| 数据集 | `/datasets/libero`，由 `DCU_DATASET_ROOT` 指定，映射至项目中的实际快照目录 |
| 共享内存 | 8 GiB |
| 模型联网设置 | 默认 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` |

```powershell
# Docker Desktop 已运行时，启动此前停止的工作容器
docker start dcu-smolvla

# 进入容器，python 默认指向镜像自带 SmolVLA 虚拟环境
docker exec -it dcu-smolvla bash

# 从宿主机直接执行项目代码
docker exec dcu-smolvla python scripts/check_dcu_environment.py --output logs/dcu_container_environment.json
```

容器使用 Bash 工作入口，镜像原有的超算平台账户初始化和 SSH/Jupyter 入口已覆盖。默认环境已配置 DTK 隐藏 HYHAL 库目录，解决本机启动时 `librocm_smi64.so.2` 的搜索路径问题。Windows 的 `data/libero_local` junction 在容器中不可用，Linux 代码请使用 `/datasets/libero` 或读取 `DCU_DATASET_ROOT`。

已验证 PyTorch 导入、CPU 矩阵运算、SmolVLA 模块导入，以及模型目录和数据集元数据访问。当前容器无 `/dev/kfd`，加速设备数量为 0；这是本机基础环境和 CPU 检查结果。实际 DCU 加速需要宿主机提供海光 DCU 设备及驱动，再按目标主机配置设备透传。

该镜像内为最小推理环境，尚未安装 PEFT、MuJoCo、robosuite 或 LIBERO；训练和仿真依赖需按后续任务适配。现有 `scripts/train_smoke.sh`、`scripts/train_full.sh` 使用 Windows Python 路径，不能直接作为容器训练入口。已有 Windows 环境使用 LeRobot 0.6.1，容器使用 0.4.4，后续移植时需检查接口兼容性。

记录文件：`logs/docker_disk_migration.json` 保存迁移校验结果；`logs/dcu_image_metadata.json` 保存镜像信息；`logs/dcu_container_setup.json` 保存容器配置；`logs/dcu_container_environment.json` 保存环境检查结果。

## 本机赛题测试验证（2026-10-22）

本机 NVIDIA 环境可以运行赛题的模型推理、LIBERO 仿真和相机故障注入，不依赖 Docker Desktop。DCU 镜像用于后续 DCU 环境适配；当前本机测试使用项目 `.venv` 中的 CUDA 版 PyTorch。

本次使用已有 30 步 LoRA checkpoint，在 RTX 5070 Ti Laptop GPU 上完成 3 场景 × 2 回合、每回合 10 步的检查：正常视觉、主相机黑屏/首帧冻结、腕部相机黑屏/首帧冻结。模型加载、GPU 推理和环境交互全部完成，退出码为 0。结果及运行参数保存在 `outputs/local_capability_smoke_20261022.json`。

该检查只验证流程。6 个回合均未在 10 步内完成任务；截短回合计算出的 0 分不代表完整赛题成绩，也不能用于判断故障鲁棒性。正式比较需按项目评测协议使用每场景 20 回合、每回合最多 500 步，并固定相同初始状态和种子。

本次 10 步检查使用的旧 checkpoint 仅用于冒烟检查。后续开发已接入故障增强，并为新的训练入口修复保存问题，见下节。旧训练日志中的 `checkpoints/last` 符号链接权限错误不影响已经保存的 `000030` 模型。

## 本机训练与对照实验

以下入口使用本机 `.venv` 的 LeRobot 0.6.1 / CUDA 环境；DCU 镜像中的 LeRobot 0.4.4 需要另行适配和验证。

- `scripts/fault_training.py`：训练观测故障增强。默认 50% 正常；其余均分主相机黑屏、主相机首帧冻结、腕部黑屏、腕部首帧冻结。冻结帧取自同一训练轨迹的第 0 帧，不取打乱后 batch 的首帧。只替换一个相机张量，保留动作、状态和语言标签。
- `scripts/train_fault_lora.py`：普通/故障增强 LoRA 统一入口，校验实际加载数据仅包含 `task_index=2`，保存运行参数及依赖版本。
- `scripts/run_local_pilot.py`：相同基座、训练步数、batch、种子和 LoRA 配置下分别训练两个模型，再以相同初始状态进行仿真评测，保存逐回合结果和对照报告。

```powershell
# 首轮小规模对照。输出目录必须不存在，避免覆盖既有实验。
.\.venv\Scripts\python.exe scripts/run_local_pilot.py `
  --output-dir outputs/local_pilot_new --steps 300 --episodes 2 --max-steps 500

# 单独训练：故障概率设为 0 即普通 LoRA；默认 0.5 为故障增强。
.\.venv\Scripts\python.exe scripts/train_fault_lora.py `
  --output-dir outputs/fault_lora_new --steps 1000 --fault-probability 0.5

# 完整本地协议评测：正常/主相机故障/腕部故障各 20 回合。
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path outputs/fault_lora_new/checkpoints/001000/pretrained_model `
  --scenario all --episodes 20 --max-steps 500 --seed 42 `
  --out outputs/fault_lora_new_full_eval.json

# 核对训练增强的标签不变、同轨迹首帧、随机种子和检查点更新。
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_fault_training.py -v
```

新训练入口不创建 `checkpoints/last` 符号链接，而是原子更新 `checkpoints/last_checkpoint.json`，其中记录最新编号。加载模型请使用编号目录；该方式无需管理员权限，也不会复制或删除旧检查点。`train_smoke.sh`、`train_full.sh` 已转用此入口。默认 `num_workers=0` 时，运行记录会保存实际抽样的各类故障数量；多进程加载时不将主进程计数误报为全量统计。

评测结果包含策略路径、每回合初始状态、故障模式、控制步数、运行种子、设备和是否使用完整协议。每个回合重新固定 policy seed；中断时保留已完成回合，未跑齐时不计算完整分数。`full_protocol=false` 的结果只用于快速实验，不作为正式比赛成绩；即使协议完整，本机 NVIDIA 与最终海光 DCU 仍可能有数值和性能差异。

2026-10-22 首轮已完成：`outputs/local_pilot_20261022/report.md`。普通与故障增强 LoRA 各训练 300 步，检查点保存及后续加载均成功；两模型各完成 6 个、最多 500 步的回合，均为 0/6 成功。该结果验证了本地训练到评测的流程，尚未观察到操作能力提升。下一轮应先诊断正常任务失败行为、扩大基础训练，再比较故障增强比例。两组模型、原始日志、逐回合结果及源代码快照均保留在实验目录中。

失败诊断保存在 `outputs/policy_diagnosis_20261022/diagnosis.md`：实际状态 8 维、两路相机正常输入，动作归一化往返误差小于 `1e-7`，74 个 LoRA 张量加载无差异。旧模型在应闭合夹爪的专家帧上仍预测打开夹爪；正常回放也未稳定抓取杯子。将视觉反馈间隔从 50 个动作缩短到 10 个动作，旧模型在初始状态 0 仍失败。因此先训练正常任务能力，再开展故障增强。

当前训练入口从真实数据推导输入特征（8 维状态、两路相机），默认 LoRA 学习率为 `1e-3`、末端学习率 `1e-4`，执行 10 个动作后重新观察。重新训练正常视觉模型的示例：

```powershell
.\.venv\Scripts\python.exe scripts/train_fault_lora.py `
  --output-dir outputs/clean_local_new --steps 3000 --batch-size 8 --num-workers 2 `
  --fault-probability 0 --lora-r 64 --learning-rate 0.001 `
  --decay-learning-rate 0.0001 --save-freq 500 --n-action-steps 10

# 评测时可记录两路相机回放、关键帧，以及逐步动作与状态。
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path outputs/clean_local_new/checkpoints/003000/pretrained_model `
  --scenario clean --episodes 20 --record-dir outputs/clean_local_new_videos `
  --out outputs/clean_local_new_eval.json
```

训练损失降低和训练帧动作拟合只用于诊断；操作能力以固定初始状态的完整仿真回合为准。`scripts/diagnose_local_policy.py` 可复核归一化往返、适配器加载、真实输入形状，并导出 5 个训练帧的动作比较和图像。

2026-10-22 早期正常任务训练已取得实际成功：`outputs/clean_local_v2_20261022/report.md`。第2000步模型在前20个官方初始状态成功6/20（30%），第3000步成功9/20（45%），seed42、每回合最多500步。该轮正常基线为第3000步。训练量、学习率、LoRA秩和反馈间隔同时调整，不能将提升单独归因于其中一项。故障鲁棒性须另行比较。

中断评测可添加 `--resume` 继续同一JSON；程序会核对模型、初始状态、种子、动作反馈间隔等参数，并从连续的已完成回合之后继续。该恢复逻辑的4项检查见 `tests/test_eval_resume.py`。本机同时执行多路仿真和训练曾导致内存不足，后续按单个GPU任务顺序运行。

`scripts/export_local_adapter.py` 可复制适配器并移除配置中的本机绝对路径，保留原始检查点；已导出 `exports/clean_step3000_20261022`，迁移说明和校验值在该目录。该副本还依赖项目中的基座、相关缓存和兼容运行环境，实际DCU加载及成功率需在目标机器验证。

在已有正常任务能力的相同检查点上追加对照训练，可使用下列入口；两组都追加相同更新数，分别使用0和50%相机故障增强，训练及评测按顺序执行：

```powershell
.\.venv\Scripts\python.exe scripts/run_local_pilot.py `
  --output-dir outputs/fault_continuation_next `
  --policy-path exports/clean_step3000_20261022 `
  --steps 1000 --batch-size 8 --num-workers 2 --lora-r 64 `
  --learning-rate 0.0003 --decay-learning-rate 0.0001 `
  --episodes 2 --max-steps 500
```

`--episodes 2` 仅用于快速比较，正常回合可能恰好都失败，即使模型在完整20回合中已有成功。确认故障鲁棒性需要使用更完整的评测；不能用少量回合的加权分数估计代替正式比赛成绩。

本轮追加对照已完成，见 `outputs/fault_continuation_serial_20261022/report.md`：普通/故障增强各追加1000步后，两组均为正常1/2、主相机故障0/2、腕部故障0/2，未观察到故障增强提升。检查点、训练参数、原始日志、源代码快照和校验结果均保存；故障候选迁移副本为 `exports/fault_step4000_20261022`，不作为已经优化成功的模型。

赛题要求在 DCU-BW1000 单卡及 100 小时内完成参数高效微调。本机 NVIDIA 实验用于方法研发和本地验证，不作为满足该算力条件的证明；正式参赛训练及验收需按赛题要求在目标平台完成。

## 正常视觉至少 80% 的后续优化

`scripts/improve_clean_baseline.py` 顺序运行普通 LoRA 续训和完整正常视觉评测。每轮从最新训练分支端点加载权重，另行保留成绩最佳的检查点，重新初始化优化器与调度器；只使用 task_index=2、双相机正常和原始标签。每隔一定步数保存检查点，之后按初始状态 0..19、seed=42、最多 500 步评测，达到 16/20 后停止安排后续轮次。训练与评测使用同一张 GPU，按顺序执行。

```powershell
# baselines.json 是列表，记录已有完整正常评测结果和该模型沿其训练分支累计更新步数：
# [{"report":"D:/project/DCU/outputs/.../clean20.json","total_training_updates":3000}]
.\.venv\Scripts\python.exe scripts/improve_clean_baseline.py `
  --output-dir outputs/clean_majority_new --baselines tmp/baselines.json `
  --target-successes 16 --round-steps 4000 --checkpoint-interval 2000 `
  --max-rounds 4 --learning-rate 0.0003 --decay-learning-rate 0.00005
```

本次运行记录为 `outputs/clean_majority_20261022/experiment.json`，报告为同目录 `report.md`。报告只收录完整且协议一致的 20 回合结果；详细录像、动作和状态保存在对应 `_videos` 目录中。用于选择检查点的这 20 个状态不是独立泛化测试。`needs_more_work` 表示本批训练预算用尽仍未达标，不能当作成功完成。

自动续训入口默认使用 BF16 混合精度；可用 `--precision float32` 切换。单独训练入口默认仍为 float32，可显式传入 `--precision bfloat16`；程序检查 CUDA 的 BF16 支持后，设置训练 autocast 并将精度记录到运行参数。保存的适配器参数保持 float32，本项目仿真评测入口按原来的推理路径运行。

结果接纳规则的测试：`.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_improve_clean_baseline.py -v`。

历史阶段记录：原预测长度 50 的续训模型累计 5000 步为 8/20、7000 步为 7/20；将采样积分步数设为 1 后，7000 步为 9/20，而原 3000 步模型仅为 2/20。采样设置对不同权重的效果不同，详细对照见 `outputs/clean_sampling_20261022/report.md`。随后短预测训练保存在 `outputs/clean_shortchunk_20261022`，采用预测长度 10、batch 32；最终累计11000步已达到16/20，见本页顶部和 `outputs/clean_continue10k_20261022/final_report.md`。

新增参数：训练入口的 `--chunk-size` 控制预测动作序列长度，`--num-inference-steps` 控制流匹配积分次数；评测入口也支持 `--num-inference-steps`，并在 JSON 和恢复校验中记录它。导出入口支持将选定的采样/动作执行次数写入副本配置，并在 `inference_overrides` 中记录；原始权重不变。

续训调度将“继续训练的最新权重”与“评测成功率最高的权重”分开记录，避免成绩不提高时重复从相同起点训练。`--training-parent-report` 可从已完成评测的特定检查点接着训练，同时保留历史最佳模型；`--stop-file` 指定的文件出现时，会完成当前阶段后停止安排下一个阶段，便于调整配置。回归测试覆盖成绩不提升时训练分支仍继续累积更新。
