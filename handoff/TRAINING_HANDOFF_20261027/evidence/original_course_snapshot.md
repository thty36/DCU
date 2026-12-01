# SmolVLA 新账号操作流程（本流程基于账号xdzs2026_b0131，下面流程的相关代码路径记得改为自己账号）

账号：`xdzs2026_b0131`。基础镜像：`jupyterlab-pytorch:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel`。
/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel
所有命令在 **JupyterLab → Terminal → Bash** 执行。每一步成功后再继续。正式测评暂不操作。

本实例已完成：环境安装 → 模型/数据下载 → 100 步 LoRA 训练 → 保存并重载新模型 → 500 步单次推理 → 视频播放。单次任务未成功，正式测评暂不操作。

## 1. 上传代码

JupyterLab 左侧进入 `/public/home/xdzs2026_b0131`，点击上传，选择 `smolvla_course_code.zip`。

**预期：** 文件列表出现 `smolvla_course_code.zip`。

## 2. 解压并检查单卡

**输入：**

```bash
cd /public/home/xdzs2026_b0154
export START_ROOT="$PWD/smolvla_start"
mkdir -p "$START_ROOT"
python3 -m zipfile -e smolvla_course_code.zip "$START_ROOT"
cd "$START_ROOT"
python3 check_env.py
```

**关键输出（本实例已实测）：**

```text
Python: 3.11.9
HIP: 6.3.26093
Visible accelerators: 1
Device: BW
Device memory GiB: 63.984375
DCU forward/backward OK
```

此时 `No module named 'torchvision'` 正常，下一步安装。若 DCU 不可用，先修正实例设备分配。

## 3. 加载当前账号官方代理（这一步如果出现了问题后续下载可以先下载到本地再从本地传送到服务器）

**输入：**

```bash
source /public/home/xdzs2026_b0131/.ai_user_info/ai_proxy
export START_PROXY="${http_proxy:-${HTTP_PROXY:-}}"
export HTTP_PROXY="$START_PROXY" HTTPS_PROXY="$START_PROXY"
export http_proxy="$START_PROXY" https_proxy="$START_PROXY"
python3 - <<'PY'
import urllib.request
with urllib.request.urlopen('https://pypi.tuna.tsinghua.edu.cn/simple/peft/',timeout=15) as r:
    print('HTTP_STATUS:',r.status)
PY
```

**本实例已实测输出：**

```text
HTTP_STATUS: 200
```

不要显示或复制 `ai_proxy` 文件内容；它包含当前账号的代理凭据。不要用网页登录账号代替代理用户名。

## 4. 安装运行环境

**输入：**

```bash
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
python3 setup_server.py
source env.sh
python check_env.py
python - <<'PY'
import importlib.metadata as m
for name in ['torch','torchvision','lerobot','peft','hf-libero','mujoco']:
    print(name,m.version(name))
PY
```

**关键输出（本次实测）：**

```text
Setup complete
DCU forward/backward OK
torch 2.9.0+das.opt1.dtk2604
torchvision 0.24.0+cpu
lerobot 0.4.4
peft 0.18.0
hf-libero 0.1.3
mujoco 3.3.2
```

海光 Torch 保留原版。失败查看 `logs/setup.log`，不要继续。

## 5. 下载模型和目标数据

**输入：**

```bash
printf '%s\n' a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 > dataset_revision.txt
python prepare_data.py
cat episodes_smoke.json
python prepare_training_subset.py episodes_smoke.json
```

**关键输出（本次实测）：**

```text
task_index=2: put the yellow and white mug in the microwave and close it
observation.images.image (3, 256, 256)
observation.images.image2 (3, 256, 256)
observation.state (8,)
action (7,)
[2, 3]
TRAINING_SUBSET_OK episodes: [2, 3] frames: 630 task_index=2
```

下载 SmolVLA、其 SmolVLM2 骨干及两条目标轨迹对应文件。`[2,3]` 是轨迹编号，共 630 帧。

## 6. 训练新模型并保存

**输入：**

```bash
STEPS=100 WARMUP_STEPS=10 LR=0.0001 LORA_R=8 BATCH_SIZE=1 \
EPISODES_FILE=episodes_smoke.json EXPERIMENT_NAME=recording_new \
bash train_experiment.sh

cat last_experiment_checkpoint.txt
ls -lh "$(cat last_experiment_checkpoint.txt)"
```

**关键输出（本次实测）：**

```text
step:100 ... loss:0.604
End of training
Adapter, processors and training recipe OK
EXPERIMENT_CHECKPOINT: .../pretrained_model
```

本次 loss=0.604，重跑数值可变化。保存目录须保留 adapter 权重、adapter/config、两份 policy processor 配置及引用状态文件。

## 7. 准备仿真场景

**输入：**

```bash
python prepare_sim.py
```

**关键输出（本次实测）：**

```text
All 586 LIBERO assets passed size and content hash validation
Initial states: 50
Main camera: (1, 256, 256, 3)
Wrist camera: (1, 256, 256, 3)
LIBERO reset/render/step OK
```

任务：`libero_10/task_id=9`。模型使用 DCU，OSMesa 使用 CPU 渲染。遇到 HTTP 429 时脚本自动等待重试；若最终失败，重新执行本步，会复用已校验文件。

## 8. 用新模型实际推理

**输入：**

```bash
CHECKPOINT="$(cat last_experiment_checkpoint.txt)" bash eval_smoke.sh
python show_result.py
cat last_inference_result.txt
```

**关键输出（本次实测）：**

```text
INFERENCE_CHECKPOINT: 本次新模型路径
End of eval
完整 episode 数: 1
成功率: 0.0
视频字节数: 83670
视频完整解码通过
在 JupyterLab 打开并运行: .../results_view.ipynb
```

必须指定 CHECKPOINT。一次推理使用两路图像、状态和任务指令生成动作，seed=42，最多 500 控制步。本次完整输出 500 帧；未完成任务，已验证新模型重载和推理。

## 9. 播放结果

左侧进入 `smolvla_start`，刷新，打开 `results_view.ipynb`，运行单元格，点击视频播放。

**实测：** 显示本次新模型路径，视频可播放：H.264、256×256、500 帧、80 fps、6.25 秒。视频编码时长不等于推理耗时。

## 重开终端

```bash
export START_ROOT=/public/home/xdzs2026_b0131/smolvla_start
cd "$START_ROOT"
source env.sh
```

联网下载时先重新执行第 3 步加载当前账号代理。个人保存本次训练日志、完整 checkpoint、推理 JSON/视频；这些输出不默认进入公共环境镜像。

