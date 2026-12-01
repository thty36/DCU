<!-- b0154-current-task -->
> 当前任务已转入用户指定的 b0154 测试账号，先部署环境并跑完整60局。最新状态见 [TEST_ACCOUNT_B0154_LIVE_20261024.md](TEST_ACCOUNT_B0154_LIVE_20261024.md)，操作说明见 [TEST_ACCOUNT_B0154_20261024.md](TEST_ACCOUNT_B0154_20261024.md)。下文旧账号PID和队列为历史快照，需重新采集后才能判断当前状态；测试账号结果不代表比赛提交成绩。

# 当前执行快照（2026-10-24T15:18:39+08:00）

GPT执行主控，T011的现有轮次和其他Agent发言保留。本机Docker保持关闭，每台机器仅一个VLM，等待中的队列不加载模型。不要改运行中SHA锁定源码。

用户最新要求先整理工作，后续迁移真正比赛账号；当前DCU是非比赛账号验证环境。迁移集 `D:\project\DCU\handoff\COMPETITION_TRANSFER_20261024` 约627MB已校验，尚未上传比赛账号，未达正常100%。先读 `WORK_SUMMARY_AND_NEXT_20261024.md` 和 `TRANSFER_TO_COMPETITION_20261024.md`。

本机受控基线：正常15/20、主16/20、腕10/20，完整69.0分。新腕部600步视觉前缀完成，原234张量及预处理文件未变。腕部NS10同设置旧7/20、新9/20，仍低于旧NS1的10/20，因此不晋级。

本机队列：
```json
[
  {
    "queue": "D:\\project\\DCU\\outputs\\wrist_prefix_optimization_20261024\\experiment.json",
    "status": "completed",
    "active_stage": null,
    "launcher_pid": null
  },
  {
    "queue": "D:\\project\\DCU\\outputs\\normal_and_wrist_controls_20261024\\experiment.json",
    "status": "completed",
    "active_stage": null,
    "launcher_pid": null
  },
  {
    "queue": "D:\\project\\DCU\\outputs\\camera_feedback_controls_20261024\\experiment.json",
    "status": "image_old_head_ns1_fault_nas5",
    "active_stage": "image_old_head_ns1_fault_nas5",
    "launcher_pid": 2296
  }
]
```

新头完整60当前快照：`{"report": "D:\\project\\DCU\\outputs\\wrist_prefix_optimization_20261024\\trained_camera_specific_full60.json", "complete": true, "counts_observed": {"clean": {"successes": 15, "completed": 20}, "image": {"successes": 13, "completed": 20}, "image2": {"successes": 9, "completed": 20}}, "score": 63.000000000000014}`。正常20/20未达到。后续队列测新头腕NS1完整20，再测正常更短执行间隔/更多积分步/四次平均；正常前缀出现首次失败即可否定20/20，不能以此报告成功率。

DCU历史旧共享环境完整60严格验证：正常17/20、主12/20、腕5/20，59.5分，与新的环境生命周期不可直接晋级比较。证据 `outputs/dcu_remote_validation_20261024/validated_full60.json`。

真实DCU训练语义审计已通过：clean74/fault234严格加载误差0，14次前向有限，全部张量BF16梯度有限，临时AdamW更新成功；原权重未变，未正式长程续训。验证 `outputs/dcu_remote_validation_20261024/validated_training_and_initial_arrays.json`。

远程新完整60：队列PID21203，模型PID21204，状态 `running`，原clean80+fault1500、cleanNS10/faultNS1、NAS10、zero、L0、每回合新建原生环境。快照 `{"report": "D:\\project\\DCU\\outputs\\dcu_remote_validation_20261024\\progress_151838\\fresh60_zero_ns1_20261024__result.json", "complete": false, "counts_observed": {"clean": {"successes": 15, "completed": 20}, "image": {"successes": 12, "completed": 20}, "image2": {"successes": 2, "completed": 4}}, "score": null}`，未完成无总分。报告相对远程根目录 `fresh60_zero_ns1_20261024/result.json`，队列 `fresh60_queue_20261024.json`。所有作业独立于临时kernel会话运行，禁止重复启动。

浏览器后台fetch积压时，用 `tmp/fetch_dcu_navigation_20261024.ps1` 在自有页签直接导航Contents API读取；不操作用户原始页签。真实DCU共享采样器3→5→7，fresh3→3→3全部采集数组逐位一致。跨平台固定模型位置完全相同，图像仍有小幅差异，不能承诺推理/成功率逐位一致。

详细持续记录：`D:\project\DCU\handoff\DCU_PROGRESS_20261024.md`。其他Agent仍可CPU审查T011 R2；未看到新R2回覆，继续独立执行。
