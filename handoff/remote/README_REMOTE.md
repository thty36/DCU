# DCU 验证工作区

两套本地微调权重已在本机分配的真实BW DCU上通过加载、推理、BF16反向和一次内存优化器更新，检查点未改。

已完成6回合诊断：正常2/2、主相机0/2、腕部1/2。这不是完整比赛成功率，尚未复现本机全部表现。视觉位置映射的跨版本差异已通过进程内兼容大幅缩小，仍有数值与重复性问题待查。

当前完整60回合已在后台运行，主/腕/正常顺序；每组官方0..19，故障前10黑屏后10冻结，seed42，最多500控制步。

在Jupyter Terminal查看：

```bash
cd /public/home/thty36/dcu_validation_20261023
cat full60_positions_queue.json
tail -n 20 full60_positions_zero_ns1.log
cat full60_positions_zero_ns1/result.json
```

三组各20回合且`complete=true`才是完整结果。不要并发启动第二个模型进程；不要编辑正在执行的`scripts`文件。后台作业不依赖浏览器页签保持前台。

适配器：`payload/clean`、`payload/fault`；基座使用镜像原`/root/smolvla/models/smolvla_base`。
保留镜像DTK Torch；额外包仅在`vendor`、`sim_vendor`。模型设备仍写`cuda`，实际是HIP/DCU。

命令环境：

```bash
export PYTHONPATH="$PWD/sim_vendor:$PWD/vendor:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export LIBERO_CONFIG_PATH="$PWD/libero_config"
```

已有评测中断后，只在核对PID、配置、权重、源码一致时用同一入口和完整参数加`--resume`接续；不得不带resume覆盖已有报告。原0.4.4训练loss与本机有差异，正式续训前需对齐动作padding、有效动作维度和loss归一化。

本地项目和更完整手册位于Windows `D:\project\DCU\handoff`，`DCU_REMOTE_VALIDATION_20261023.md`记录证据、限制和本机对照。
