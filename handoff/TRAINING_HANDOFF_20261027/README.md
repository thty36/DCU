# DCU 新旧模型训练交接入口

整理日期：2026-10-27，时区 Asia/Shanghai。此包供另一位 agent 在同一台电脑接手；包含说明和小型证据，模型、数据和完整优化器仍在原目录。

**接手先核对状态，再执行续训。当前最先需要做的是服务器验证和本轮收尾。**

| 分支 | 本次已核实事实 | 接手第一件事 |
|---|---|---|
| 老模型，本机训练 | 已完成并保存 **2500** 步，adapter SHA 和 ZIP CRC 已复核；本轮服务器验证待确认 | 读取当前任务记录，核对是否已上传；完成 source2300/candidate2500 配对验证 |
| 新模型，服务器训练 | 本轮目标16000；最后一次服务器观测是 **13:02 的15600**。15:29浏览器调试连接超时，当前状态未知 | 重连后读取 native_state.json、resume_audit.json、真实进程与锁，确认16000检查点和配对验证状态 |
| 每小时执行器 | 15:50核实上次接管已结束、任务Ready，下次16:25:27；本次没有改频率、停任务或启动模型 | 接手时重新核占用，禁止再建一个调度或重复开同一候选 |

不要把13:02的“两个模型正在训练”当作现在的事实。老模型最早一次进程记录到2480后退出，实际可恢复检查点为2400；已有定时 agent 续训2400→2500并完成保存。不要再重跑2300→2500。

按以下顺序读取：

1. [接手说明、最新状态和检查点](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/01_接手与当前状态.md)
2. [续训、上传和验证操作](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/02_续训与验证手册.md)
3. [已知问题与优化方向](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/03_问题与证据索引.md)
4. [可直接交给下一位agent的说明](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/给下一位agent的任务.md)

机器可读事实在[交接快照](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/交接快照.json)，原始证据和来源SHA在[evidence清单](D:/project/DCU/handoff/TRAINING_HANDOFF_20261027/evidence/source_manifest.json)。快照有采集时间，实时状态可能已前进。

日常记录统一放在 `D:\agent对话\DCU`；源码、数据、大文件放在 `D:\project\DCU`。用户编辑的 `D:\agent对话\DCU\讨论.md` 保持原文。原来的2026-10-23～25交接文档继续保留，属于历史上下文；不要按其旧的当前目录直接开训。
