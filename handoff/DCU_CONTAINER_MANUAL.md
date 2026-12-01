# DCU 容器操作与迁移手册

> 2026-10-24更新：本机容器按用户要求保持关闭，计算使用Windows `.venv` 和远程真实DCU。训练语义对齐后的真实DCU检查已通过；远程旧完整60为17/12/5、59.5分，新环境重复性对照正在跑。请先读 [本轮DCU运行说明](DCU_REMOTE_VALIDATION_20261024.md) 和 [当前持续记录](DCU_PROGRESS_20261024.md)。以下原始状态表和旧成绩保留为历史，容器命令不代表当前需要启动Docker。

> 实验进度已于2026-10-23下午更新：[当前状态](CURRENT_STATUS_20261023.md)。正常最佳18/20；故障训练1500步和完整60已完成（13/12/5）。本手册第1节的“未发现训练/故障尚未执行”是原交接时的历史快照，当前作业请查看对应experiment.json。容器操作命令仍供迁移使用。

整理日期：2026-10-23。项目根目录：`D:\project\DCU`。配套阅读：`NEXT_AGENT_TASKS.md`、`FORWARD_TO_AGENT.md` 和 `handoff_snapshot_20261023.json`。

## 1. 先看交接状态

| 项目 | 已核验情况 |
|---|---|
| 镜像 | 已拉取并有历史完整校验记录；当前 Docker 引擎未启动，尚未重新查询镜像清单 |
| Docker 存储 | `D:\DockerData\docker-desktop\disk\docker_data.vhdx` 存在，C 盘旧目录通过 junction 指向 D 盘 |
| 工作容器 | 历史名称 `dcu-smolvla`；不能用旧记录的 `Running=true` 断言目前仍运行 |
| 当前 Docker API | `dockerDesktopLinuxEngine` 命名管道不存在，需要先启动 Docker Desktop |
| 当前训练 | 未发现活动训练进程，旧训练中断于普通对照 451/1000 步，没有保存的编号检查点 |
| 已完成模型 | `exports/clean80_20261022`：正常视觉 16/20，累计 11000 次更新，已导出并实际加载核验 |
| 已完成故障基线 | 正常 16/20、主相机故障 0/20、腕部故障 4/20；故障平均 10%，本地加权分数 38 |
| 尚未完成 | 新一轮故障增强训练、两组训练后的完整对照、DCU 目标硬件验证 |

本手册没有重新启动容器或训练。交接时的机器记录见配套 JSON。历史环境报告产生于 2026-10-21，应在 Docker 恢复后重新运行检查。

## 2. 区分两套环境

| 用途 | Windows 本机研发 | DCU 镜像 |
|---|---|---|
| Python | `D:\project\DCU\.venv\Scripts\python.exe`，3.12.10 | `/root/smolvla/venv/bin/python`，3.11.9 |
| PyTorch | 2.11.0+cu130 | 包版本 2.9.0+das.opt1.dtk2604；运行时 2.9.0，HIP 6.3.26093 |
| LeRobot | 0.6.1 | 0.4.4 |
| transformers | 5.5.4 | 4.57.6 |
| 计算设备 | RTX 5070 Ti Laptop，12GB 显存 | 本机容器历史检查没有 DCU 设备，设备数为 0 |
| 已验证能力 | 训练、LIBERO 仿真、完整相机故障测试 | PyTorch/SmolVLA 导入、CPU 运算、模型/数据元信息访问 |

容器历史检查中 PEFT、MuJoCo、robosuite、LIBERO/hf-libero 均未安装。现有训练脚本使用 LeRobot 0.6.1 的接口，不能把它们在 0.4.4 镜像中直接运行视为已经兼容。

本机有 NVIDIA GPU，并不表示这个 DCU/DTK 镜像能使用它训练。需要本机 GPU 时使用 Windows `.venv`；需要 DCU 时在提供海光设备和驱动的目标节点验证设备透传。不能用添加 `--gpus all` 来替代 DCU 硬件。

## 3. 路径和数据位置

| 内容 | 本机路径 | 容器路径或说明 |
|---|---|---|
| 项目 | `D:\project\DCU` | `/workspace/DCU`，读写挂载 |
| 基座 | `models\smolvla_base` | `/workspace/DCU/models/smolvla_base` |
| 已验证适配器 | `exports\clean80_20261022` | `/workspace/DCU/exports/clean80_20261022` |
| HF 缓存 | `data\hf` | 建议 `HF_HOME=/workspace/DCU/data/hf` |
| 训练数据入口 | `data\libero_local` | Windows junction，不能直接当 Linux 数据路径使用 |
| Linux 数据入口 | 实际数据快照目录 | `/datasets/libero`，由 `DCU_DATASET_ROOT` 指定 |
| 赛题训练 episode 列表 | `data\meta\episodes_task2.txt` | 同项目相对路径，34 条，9990 帧 |
| LIBERO 场景资产 | `.venv\Lib\site-packages\libero\libero\assets` | 目标 Linux 另行安装/复制纯数据资产，不能复制 Windows 虚拟环境 |

当前实际数据快照：

```text
D:\project\DCU\data\hf\lerobot\hub\datasets--lerobot--libero\snapshots\a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
```

数据集总元信息可能显示 1693 条轨迹、273465 帧，这不是赛题允许的训练子集。训练必须显式过滤 `task_index=2` 的 34 条轨迹。

## 4. 启动和进入已有容器

以下代码在 **Windows PowerShell** 执行。

```powershell
Set-Location 'D:\project\DCU'

# 本机已核验的 Docker Desktop 路径
Start-Process -FilePath 'C:\Users\fanchengpeng\AppData\Local\Programs\DockerDesktop\Docker Desktop.exe' -WindowStyle Hidden

# 等待 Docker Desktop 就绪；此命令成功后再继续
docker version
docker context show
docker ps -a --filter 'name=dcu-smolvla'

docker start dcu-smolvla
docker exec -it -w /workspace/DCU dcu-smolvla /bin/bash
```

不要仅因启动需要等待就重复拉取大镜像或重新迁移 VHDX。如果 `docker ps -a` 找不到容器，先检查 Docker context 和镜像；确实需要新建时按下一节使用新名称。

日常命令：

```powershell
docker ps --filter 'name=dcu-smolvla'
docker logs --tail 30 dcu-smolvla
docker exec -w /workspace/DCU dcu-smolvla /root/smolvla/venv/bin/python --version

# 只检查挂载，不输出镜像原有的账户/Jupyter 启动参数
docker inspect dcu-smolvla --format '{{json .Mounts}}'
docker inspect dcu-smolvla --format '{{.HostConfig.ShmSize}}'

# 确认无训练需要继续后，再停止容器
docker stop --time 30 dcu-smolvla
```

退出 `docker exec` 打开的交互 shell 使用 `exit`，不会删除容器。对项目挂载目录的修改会写回 D 盘；容器内临时安装的依赖保存在容器可写层，不会自动修改原镜像。

## 5. 缺少容器时的新建模板

这一步只用于容器确实不存在或需要隔离开发的情况。使用新名称 `dcu-smolvla-work`，保留原容器。模板覆盖镜像原有的云平台账户/SSH/Jupyter 启动入口，不开放网络端口。

```powershell
Set-Location 'D:\project\DCU'
$dcuImage = 'appstore.scnet.cn:5000/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel'
$dcuProject = 'D:\project\DCU'
$dcuDatasetRoot = 'D:\project\DCU\data\hf\lerobot\hub\datasets--lerobot--libero\snapshots\a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4'
if (-not (Test-Path -LiteralPath "$dcuDatasetRoot\meta\info.json")) { throw '请先核对实际数据快照路径' }

# 已有镜像时只检查，不重复下载
docker image inspect $dcuImage --format '{{.Id}} {{json .RepoDigests}}'

# 只在目标机器缺少镜像时执行；需要认证时由用户使用自己的账户登录
# docker pull $dcuImage

# 保留镜像的原有运行库路径，并补充 DTK 隐藏 HYHAL 路径
# 镜像环境仅存入变量，不将全部环境/默认启动参数输出到聊天或手册
$dcuImageEnv = docker image inspect $dcuImage --format '{{json .Config.Env}}' | ConvertFrom-Json
$dcuBasePath = (($dcuImageEnv | Where-Object { $_ -like 'PATH=*' } | Select-Object -First 1) -replace '^PATH=', '')
$dcuBaseLd = (($dcuImageEnv | Where-Object { $_ -like 'LD_LIBRARY_PATH=*' } | Select-Object -First 1) -replace '^LD_LIBRARY_PATH=', '')
$dcuExecPath = "/root/smolvla/venv/bin:$dcuBasePath"
$dcuExecLd = "/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/rocm_smi/lib:$dcuBaseLd"

docker run -d --name dcu-smolvla-work --shm-size 8g `
  --mount "type=bind,source=$dcuProject,target=/workspace/DCU" `
  --mount "type=bind,source=$dcuDatasetRoot,target=/datasets/libero,readonly" `
  -w /workspace/DCU `
  -e "PATH=$dcuExecPath" -e "LD_LIBRARY_PATH=$dcuExecLd" `
  -e HF_HOME=/workspace/DCU/data/hf -e DCU_DATASET_ROOT=/datasets/libero `
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 `
  --entrypoint /bin/bash $dcuImage -lc 'exec sleep infinity'

docker exec -it -w /workspace/DCU dcu-smolvla-work /bin/bash
```

历史镜像 ID/RepoDigest 均记录为 `sha256:983774ba95ed0a302eb384f4fdf9dcabb9cc6273fb51ac93b7395f066ac0f875`；其他机器应分别核对 `Id` 和 `RepoDigests`。完整记录在 `logs/dcu_image_metadata.json`。

如果不能拉取，先检查仓库连通性、认证和平台提供的镜像访问配置；不要在脚本或交接消息中写入账户密码。这里没有提供或验证任何远端服务器账户。

## 6. 容器内检查

以下代码在 **容器 Bash** 执行。

```bash
cd /workspace/DCU
export PATH="/root/smolvla/venv/bin:$PATH"
export HF_HOME=/workspace/DCU/data/hf
export DCU_DATASET_ROOT=/datasets/libero
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH"

python -c 'import sys; print(sys.executable)'
test -f "$DCU_DATASET_ROOT/meta/info.json"
test -f models/smolvla_base/config.json
RUN_TAG=$(date +%Y%m%d_%H%M%S)
python scripts/check_dcu_environment.py --output "logs/dcu_environment_$RUN_TAG.json"
python -m pip freeze > "logs/dcu_packages_$RUN_TAG.txt"
```

本机容器的 `accelerator_available=false` 是历史预期；它可以完成 CPU 检查，但不能证明 DCU 训练就绪。目标 DCU 节点必须实际确认设备可用、设备数和名称，并执行真实设备张量运算。

若出现 `librocm_smi64.so.2` 加载问题，先核对上述隐藏库路径，不要先重装普通 CUDA 版 torch。环境检查脚本退出成功也不代表一定有加速卡，必须查看报告中的设备字段。

当前依赖安装/版本适配尚未完成。优先保留镜像自带 DTK PyTorch，检查依赖约束后再选择升级 LeRobot 或移植脚本；不能盲目 `pip install -U` 导致 DTK torch 被替换。本机 LeRobot0.6.1 的包约束允许 torch>=2.7,<2.12，但这不等同于整条训练/仿真链已经兼容 DTK2.9。

## 7. Windows 本机继续研发

本节调用本机 NVIDIA 环境，不通过上述 DCU 容器。确认没有其他 Agent 占用同一 GPU，再启动一个 GPU 作业。批量32曾经可用，但本轮出现系统资源错误和训练变慢；新对照建议先用较小 batch，并监测 RAM/VRAM。

完整重测正常/主相机故障/腕部故障：

```powershell
Set-Location 'D:\project\DCU'
$dcuRunTag = Get-Date -Format 'yyyyMMdd_HHmmss'
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path exports/clean80_20261022 --scenario all --episodes 20 `
  --max-steps 500 --seed 42 `
  --out "outputs/full_eval_$dcuRunTag.json" `
  --record-dir "outputs/full_eval_${dcuRunTag}_videos"
```

新建一轮普通/故障增强匹配对照的示例：

```powershell
Set-Location 'D:\project\DCU'
$dcuRunTag = Get-Date -Format 'yyyyMMdd_HHmmss'
.\.venv\Scripts\python.exe scripts/run_local_pilot.py `
  --output-dir "outputs/fault_next_$dcuRunTag" `
  --policy-path exports/clean80_20261022 `
  --steps 2000 --batch-size 16 --num-workers 1 --lora-r 64 `
  --precision bfloat16 --chunk-size 10 --n-action-steps 10 `
  --num-inference-steps 1 --fault-probability 0.5 `
  --learning-rate 0.0003 --decay-learning-rate 0.00005 `
  --episodes 20 --max-steps 500 --seed 42
```

这个例子每组采样32000帧，与旧计划1000步×batch32的帧采样量相同，但优化器更新次数不同，必须按实际参数记录。若继续降低 batch 或改变步数，对照两组应使用相同设置。仍不足时可降低 workers，避免同时进行重型依赖加载或启动额外仿真。

`run_local_pilot.py` 顺序训练两模型，再依次评测，两组始终从同一起点独立开始；不是先普通训练再在其上追加故障训练。所有输出目录必须新建，不能覆盖有效模型。

评测中断可在原命令末尾添加 `--resume`，前提是模型、参数、状态集合和已有结果完全一致；它只恢复评测，不是训练优化器恢复。训练新入口从 `--policy-path` 加载权重，但会重置优化器与调度器。

## 8. 迁移到 Linux/DCU 的资产清单

至少迁移以下内容，并保留相对目录结构：

- `scripts/`、必要的 `tests/`、本交接材料、赛题说明及训练参数/源码记录。
- `models/smolvla_base/` 与要使用的 `exports/clean80_20261022/` 或后续合格适配器。
- `data/hf/` 中实际使用的 tokenizer/VLM 缓存；适配器不是独立模型。
- `data/meta/episodes_task2.txt` 以及实际 task2 数据文件和相应元信息。Linux 重建路径或挂载到 `/datasets/libero`，不要复制 Windows junction 当作数据。
- LIBERO 的 XML、网格、纹理、场景等纯数据资产。本机位于 `.venv/Lib/site-packages/libero/libero/assets`，下载来源记录在 `scripts/download_libero_assets.py`；不能只传HF模型缓存就假设仿真资产齐备。
- 完整结果 JSON、模型校验值、依赖版本、训练耗时记录和关键录像，用于核对迁移前后行为。

不要把 Windows `.venv` 当 Linux 环境使用，也不要把 NVIDIA CUDA torch 二进制装入 DCU 运行环境。依赖安装完成后，创建 Linux 仿真冒烟检查：构造任务9、读取两路256×256图像、执行一步并关闭环境。根据目标节点实际图形支持选择 EGL 或 OSMesa，不能直接沿用 Windows 的 GLFW/DLL 补丁。

`train_smoke.sh`、`train_full.sh` 当前调用 `.venv/Scripts/python.exe`，不能直接用作容器训练入口。Linux 适配完成后使用 `/root/smolvla/venv/bin/python scripts/...`，先验证导入、加载和一步推理，再执行长训练。

## 9. DCU 目标节点的附加要求

- 先确认是海光 DCU 节点，再使用平台提供的设备透传模板；本手册没有验证该节点的设备参数。
- 可只读检查 `/dev/kfd`、`/dev/dri` 是否存在，并核对驱动和镜像支持。不要把 Windows Docker 模板直接当作目标节点的 GPU 启动模板。
- 不能仅凭 PyTorch 导入成功认定有卡；设备张量运算、模型加载、一步推理和仿真渲染都需实际通过。
- 验证 BF16 是否支持；本机使用BF16不保证目标卡同样可用。不支持时使用经过验证的精度和更小batch，保存权重仍为float32。
- 赛题要求在DCU-BW1000单卡、100小时内完成参数高效微调。本机结果用于方法研发，不能作为满足正式算力条件的证明。正式训练起点和热启动是否允许应核对原赛规，不自行声称已有RTX训练满足DCU要求。

## 10. 常见问题

| 现象 | 处理 |
|---|---|
| Docker命名管道不存在 | 启动Docker Desktop，等待`docker version`的服务端信息可读，再操作容器 |
| 找不到`dcu-smolvla` | 检查context与历史VHDX位置，再决定是否新建隔离容器；不要先删除存储 |
| 容器读不到`data/libero_local` | 使用实际快照挂载和`DCU_DATASET_ROOT=/datasets/libero` |
| `librocm_smi64.so.2`缺失 | 检查DTK隐藏库路径及原镜像运行库，保留现有DTK torch |
| 0.4.4找不到新API/PEFT入口 | 完成版本与脚本适配，不以导入成功代替训练兼容性 |
| GPU/系统内存不足、错误1450、速度骤降 | 核对本项目进程，保留已保存检查点，串行运行并缩小batch/workers；不要终止不属于本项目的进程 |
| JSON显示running但没有训练进程 | 联合检查进程、日志进展、编号检查点；交接中断记录已保留原JSON副本，不要据旧状态等待或算作完成 |
| 想复用451步中断训练 | 该轮没有500/1000步检查点，不能恢复未保存的内存权重；从已验证clean80重新开新实验 |

Docker的D盘VHDX和旧C盘junction属于持久化存储，不在引擎运行时搬动或删除。历史迁移证据位于`logs/docker_disk_migration.json`。不要运行镜像/卷清理命令来解决API未启动问题。


## 2026-10-23 真实DCU节点实测补充

本地训练的正常74张量和故障234张量已在用户提供的Jupyter镜像中通过加载、推理和BF16训练检查；完整任务成功率尚待仿真。使用镜像`/root/smolvla/venv/bin/python`和原生DTK Torch，独立依赖目录`/public/home/thty36/dcu_validation_20261023/vendor`。详细路径、证据和接续见[真实DCU验证报告](DCU_REMOTE_VALIDATION_20261023.md)。

### 已运行远程容器的操作

在用户提供的JupyterLab中打开Terminal。该会话已经位于运行中的容器，不需要再次`docker pull`或嵌套启动Docker。

```bash
cd /public/home/thty36/dcu_validation_20261023
export PYTHONPATH="$PWD/sim_vendor:$PWD/vendor:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export LIBERO_CONFIG_PATH="$PWD/libero_config"

cat positions_validation_chain.json
tail -n 20 adapter_audit_positions.log
tail -n 20 pilot_positions.log
```

`vendor`是PEFT；`sim_vendor`是MuJoCo/Numba/SciPy及LIBERO资产等独立仿真依赖。镜像原Torch不变。EGL桥接仅替换上下文创建接口，使用Mesa llvmpipe渲染；模型仍在真实DCU上运行。已有`simulation_bridge_probe.json`记录官方场景重置、双相机和步进通过。

**先检查当前作业。** `positions_validation_chain.json`为当前串行控制器，模型复查结束后才启动6回合诊断。`running`需结合日志进展与PID核对；禁止并发启动第二个DCU模型作业。

### 兼容入口与完整60回合

镜像Transformers4.57.6和本机训练版5.5.4的视觉位置映射不同。使用`eval_libero_image_positions.py`会先校验旧函数源码，再仅在本进程使用训练版位置映射；不修改已安装包或模型权重。单帧固定输入已显著缩小差异，完整固定输入检查和整回合成绩以报告实际状态为准。

确认当前串行任务已结束后，选择一个**尚不存在**的新报告路径执行完整评测：

```bash
/root/smolvla/venv/bin/python -u scripts/eval_libero_image_positions.py \
  --policy.path payload/clean --fault-adapter-path payload/fault \
  --num-inference-steps 10 --n-action-steps 10 \
  --fault-num-inference-steps 1 --fault-input-mode zero \
  --empty-grasp-recovery --scenario all --episodes 20 --max-steps 500 --seed 42 \
  --out manual_full60_new/result.json --record-dir manual_full60_new/videos \
  > manual_full60_new.log 2>&1
```

该命令是后续人工接续入口，不代表已完成完整DCU60回合。中断接续只有在配置、权重、运行时代码都一致时才在同一命令加`--resume`，不得直接覆盖已有结果。正常20、主20、腕20全部完成后才能给正式协议分数。6回合诊断的每类仅2初始状态，不按完整赛题成功率解释。

镜像旧LeRobot0.4.4的训练loss存在动作padding字段、有效动作维度及归一化处理差异；进一步正式训练前要对齐本机训练目标。`adapter_audit`的一次BF16更新只是能力检查，不能代替完整训练验证。
