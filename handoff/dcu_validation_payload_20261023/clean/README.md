# 本机训练适配器迁移副本

权重和归一化参数保持原样，配置移除了本机绝对路径。若指定采样或动作执行步数，也已写入配置，见 migration_manifest.json 的 inference_overrides。请从项目根目录执行加载命令。

该目录不是独立模型：目标机器还需要 `models/smolvla_base`、所用 tokenizer/VLM 的 Hugging Face 缓存、数据集元信息及相容的 LeRobot/PEFT/transformers 运行环境。可以随项目目录一起迁移。

本机使用 LeRobot 0.6.1，现有 DCU 镜像使用 0.4.4。目标环境的加载兼容性、预测数值和成功率尚需实际验证。本机 CUDA 版 PyTorch 二进制不能直接作为 DCU 运行环境。

来源及校验值见 `migration_manifest.json`，原始检查点未修改。
