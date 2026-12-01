# SmolVLA：海光 BW 离线推理示例

项目固定安装在镜像内部 `/root/smolvla`，不依赖某位参赛者的 `/public/home` 路径。

## 快速运行

使用相同架构、带 BW 卡的容器执行：

```bash
cd /root/smolvla
bash run_smoke.sh
```

必须看到 `SMOLVLA BW OFFLINE INFERENCE: PASS`，并且命令退出码为 0。
报告保存到 `reports/smoke_result.json`，日志在 `reports/smoke.log`。

如需交互使用本环境：

```bash
source /root/smolvla/env.sh
source /root/smolvla/venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 验证范围

- LeRobot v0.4.4 + 原始官方 `lerobot/smolvla_base`。
- 原始模型配置为三路相机、6 维 state 和 6 维 action。
- batch=2 的合成输入，动作序列输出 `[2,50,6]`，单步输出 `[2,6]`。
- 严格匹配 checkpoint，并检查输出是否含 NaN/Inf。
- 本地模型和 tokenizer，Hugging Face 离线模式；不需要输入账号或代理凭据。
- 没有训练、没有数据集、没有运行 LIBERO；不能把本测试视为机器人任务成功率。

## 目录

```text
/root/smolvla/
  venv/          已在此路径重新创建的虚拟环境
  models/        SmolVLA 权重、配置、tokenizer、processors
  code/          torchvision 官方源码
  downloads/     安装包和适配当前环境的 torchvision wheel
  reports/       本镜像准备及验证报告
  env.sh         DTK/HYHAL 运行库路径与离线设置
  run_smoke.sh   一键推理测试
  smoke_smolvla.py
  manifest.json
  SHA256SUMS
```

SmolVLM2 配套目录只包含配置和 tokenizer：完整 SmolVLA checkpoint 已包含所需 VLM 权重。
脚本使用 `load_vlm_weights=False` 初始化结构后以 `strict=True` 加载原始 SmolVLA，任何缺失权重都会失败，不接受随机模型冒充预训练模型。

## 版本和使用边界

平台基础环境：Python3.11、torch 包版本 `2.9.0+das.opt1.dtk2604`、DTK26.04、HIP6.3.26093。
虚拟环境复用镜像中的平台 torch；torch 运行时打印 `2.9.0` 属正常情况，定制后缀以包元数据为准。
NumPy1.26.4，torchvision0.24.0，transformers4.57.6，huggingface-hub0.35.3。

这是最小推理环境，未安装 pynput、rerun-sdk、torchcodec、wandb。`pip check` 因这些未安装的 LeRobot 声明依赖返回非零，不代表当前推理测试失败，也不代表其他 LeRobot 功能已经可用。
不要直接升级 torch、NumPy 或执行 `pip install -U lerobot`；训练、可视化、视频解码与机器人硬件需要单独适配和验收。

## 镜像重新保存

原先导出的镜像不会随本目录新增而自动更新。准备完成后须在平台重新保存镜像版本，再用另一个账号克隆并运行上面的 smoke test。
镜像分享不能代替隐私清理；平台注入的 SSH 授权与主机密钥是否在克隆时重置，应向平台确认。
