# 本地镜像备份与接续

2026-10-25后续实查：新实例中的home数据和全部备份检查点保留，但原候选评测已停在48/60局（正常19/20、主15/20、腕5/8），当前无对应模型进程。下文“仍在运行”描述的是备份时状态。接续入口及本次课程100步失败原因见 `MERGED_NEW_ACCOUNT_RUNBOOK_20261025.md`。

用户最新要求先把服务器工作保存到本机镜像。**本机镜像、导出和校验已于2026-10-25 00:19完成。** 备份目录为 `D:\project\DCU\backups\local_image_20261024`，标签为 `dcu-smolvla-local:backup-20261025-step300`，完整归档 `dcu-smolvla-local_backup-20261025-step300.docker.tar` 为10337188864字节（约10.34GB）。加载命令见该目录 `README.md`。

镜像ID：`sha256:a1c47cadc55cd54b14a5479ee2adf27b1887ad7cfc1fec568663f10163ff1b08`。归档SHA：`acf1ba3b70058c9a8c5d6f971e0022331269490fb2d3b872962fa2fc22e47d2f`。离线文件/依赖/张量/真实数据帧验证及OCI归档对应关系检查通过，结果见 `backup_summary.json`。

本地原始镜像标签保留，Docker数据盘仍为 `D:\DockerData\docker-desktop\disk\docker_data.vhdx`。服务器原项目和原基线未覆盖。

## 已经完成并进入备份的内容

- DCU上的300步低学习率故障适配器续训完成，batch8、BF16、seed42，2400个实际样本槽。优化器新建，沿用原fault1500权重，不称完整优化器恢复。
- 全部34条允许轨迹、9990帧已传入服务器home；56个原始引用文件逐个校验。五个旧训练样本的图像、语言、状态、动作和padding与原归档完全一致。
- 100、200、300步检查点均通过234张量精确加载与有限值检查；保存优化器和随机数状态。300步权重SHA为 `ddc47f3e68fe7588aa61429589f7891589d70d079ff693fdf92ab4e0dbc77f16`。
- 服务器运行环境、模型配置、训练/评测代码、三份新检查点、原clean/fault稳定权重及旧评测证据打包为 `runtime_snapshot.tar.gz`，1444136729字节，SHA为 `a1e801328d5f6f71327e67dfd0e9c5c07ebd5d9ee05240819693e08c2dbee254`。此归档已完整下载到本机并验证SHA。
- 基座权重从已验证的原镜像复用；训练数据由本机原始文件重建入镜像，未重复下载。构建清单为 `image_snapshot_manifest.json`，含17333项文件/链接。

## 仍在运行的服务器任务

控制器：`/public/home/xdzs2026_b0154/dcu_workspace/fault_continuation_20261024_state.json`。
实验：`/public/home/xdzs2026_b0154/dcu_workspace/runs/fault_continuation_20261024`。
当前续训已经结束，控制器串行评测最终300步候选，尚无完整60局最终成绩。不要重复启动VLM、重跑同名控制器或更改其运行时源码。

2026-10-25最近采集：正常19/20，主故障5/7，腕组未完成，精确采集时间见配套 `latest_snapshot.json`。只能视为该次运行的部分结果，不能合并其他模型分项或报告总分。正常头文件未改，因此正常16→19的差异不能直接归为故障头续训收益，仍需核查运行时重复性。原稳定基线完整结果为正常16/20、主故障17/20、腕故障5/20，内部65分；新候选未自动晋级。

镜像快照不包含仍在变化的候选评测视频/日志。完成后可从实验 `results/final_full60.json` 和 `results/videos/` 另行收取。归档中的PID和进度是历史快照，不表示重载镜像后有任务运行。

## 配置资料核对

详见 `COURSE_CONFIG_REVIEW_20261024.md`。用户提供的课程离线镜像和最初smolvla_hdu是不同镜像；课程包不提供正式完整测评代码，单次eval_smoke不等于60局成绩。当前复用已验证home环境，不新建服务器容器或重装Torch。
