**2026-10-27最新训练交接：** [完整说明与接手任务](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/README.md)，讨论目录入口为[训练交接入口](D:/agent对话/DCU/训练交接入口.md)。以下旧交接保留作历史，不据其旧路径重复训练。

# 交接文件索引

2026-10-25最新：[本地镜像备份与接续](LOCAL_IMAGE_BACKUP_20261025.md)、[加载操作](../backups/local_image_20261024/README.md)、[课程配置核对](COURSE_CONFIG_REVIEW_20261024.md)。300步DCU续训完成，三份检查点和完整允许训练数据已进入本机新镜像及10.34GB导出归档，所有备份校验通过；新候选60局评测仍进行，不要重复启动VLM。

本轮b0154测试账号入口：[持久化与统一评测说明](PERSISTENT_HOME_AND_EVALUATION_20261024.md)、[操作说明](TEST_ACCOUNT_B0154_20261024.md)、[最终快照](TEST_ACCOUNT_B0154_LIVE_20261024.md)、[失败回放诊断](B0154_DIAGNOSIS_20261024.md)。完整60局已验证：正常16/20，主相机故障17/20，腕部5/20，内部65.0分。home环境模型计算和仿真回放通过，直接使用现有目录，无需重复迁移。比赛账号迁移仍是后续独立任务。

2026-10-24最新入口：[工作整理、优化原因与后续任务](WORK_SUMMARY_AND_NEXT_20261024.md)、[比赛账号迁移](TRANSFER_TO_COMPETITION_20261024.md)、[实时快照](LIVE_PROGRESS_20261024.md)。当前DCU是非比赛账号验证环境。`COMPETITION_TRANSFER_20261024/`是已校验的可运行基线迁移集，未上传真正比赛账号，未达到正常20/20；以下2026-10-23说明保留为历史。

2026-10-23最新目标已提高到正常20/20并继续故障优化，允许在`D:\agent对话\DCU`与其他模型交换本地消息。原ZIP和JSON是历史快照；当前进度以根README和`outputs/clean100_20261023/experiment.json`为准。

1. `FORWARD_TO_AGENT.md`：可直接复制粘贴给后续Agent的任务说明。
2. `DCU_CONTAINER_MANUAL.md`：容器启停、挂载、环境检查、本机研发与DCU迁移操作。
3. `NEXT_AGENT_TASKS.md`：当前结果、未完成工作、硬性约束、任务优先级和验收清单。
4. `handoff_snapshot_20261023.json`：交接核对的环境、指标、版本、哈希和中断证据。

本交接包只含说明和状态快照，不包含镜像、模型权重、HF数据/缓存或LIBERO资产。接收方若在其他机器，还需按操作手册的资产清单另行传输项目并映射路径。
