# 正常视觉80%适配器

达标检查点在本机正常视觉评测中成功 **16/20（80%）**：LIBERO任务libero_10/task9，官方初始状态0..19，seed42，每回合最多500步，relative控制。成功同时要求杯子放入微波炉和关门；未将模拟器目标谓词或初始状态编号输入策略。

累计训练11000次更新，仅使用lerobot/libero中task_index=2的34条官方轨迹。预测长度10、执行间隔10、流匹配采样1；这些实测参数已经写入config.json。采用SmolVLA基座与LoRA r64，近期续训使用BF16，参考评测使用FP32；各阶段参数见local_validation.json。

原始结果：`outputs/clean_continue10k_20261022/round_02_step1000_clean20.json`；完整报告和录像索引见该目录的`final_report.md`。这些状态反复用于模型选择，80%是本地开发基准，不能替代独立泛化测试、故障场景测试或比赛总分。

后续完整故障基线：同一导出模型正常16/20、主相机故障0/20、腕部相机故障4/20，本地加权分数38。故障增强优化另行保存在`outputs/fault_robustness_20261022`，不会覆盖本目录权重。

## 本机复现

从项目根目录运行，输出文件使用新名称。脚本会读取已写入模型的推理参数，无需再覆盖。

```powershell
Set-Location D:\project\DCU
.\.venv\Scripts\python.exe scripts/eval_libero_faults.py `
  --policy.path exports/clean80_20261022 --scenario clean --episodes 20 `
  --max-steps 500 --seed 42 --out outputs/clean80_recheck_new.json `
  --record-dir outputs/clean80_recheck_new_videos
```

## 校验和迁移

适配器及预处理/后处理文件与达标检查点逐字节一致。导出副本已实际加载，74个张量加载误差为0；5个训练帧仅用于输入与归一化往返审计，不作为额外成功率测试。原始检查点未修改。

配置中的基座地址改为相对项目根目录的`models/smolvla_base`，来源和校验值见`migration_manifest.json`。`local_validation.json`记录本机版本、完整结果、配置和训练来源。目标机器还需基座、tokenizer/VLM缓存、数据集元信息及相容的代码与运行环境，可随项目一起迁移；适配器目录本身不包含全部依赖。

本机使用LeRobot0.6.1，现有DCU镜像使用0.4.4，迁移时需要处理版本兼容。DCU上的加载、数值和成功率尚未验证；本机CUDA版PyTorch二进制不能用作DCU运行环境。
