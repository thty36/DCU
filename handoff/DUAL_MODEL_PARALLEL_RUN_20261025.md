# 新老模型双分支实验执行记录

当前状态：已完成训练、评测、录像校验和本地备份。用户已确认执行差异化训练方案，并要求新老模型一起运行；单张BW DCU上已观察到两个训练进程同时更新。最终老分支使用原PEFT0.21.2环境重新生成的300步候选，新模型累计5000步；原稳定头与课程指针保持不变。

新模型3000、4000、5000步的正常初始状态0检查均未完成任务；保留状态2、3的2000步与5000步配对复核也均为0/2，仿真初态完全一致。本轮未达到候选晋级条件。

## 最终结果

| 对照范围 | 稳定/来源模型 | 本轮候选 |
| --- | --- | --- |
| 老分支正常视觉，状态0、10 | 1/2 | 2/2 |
| 老分支主相机故障，状态0黑屏、10冻结 | 1/2 | 1/2 |
| 老分支腕相机故障，相同状态与模式 | 1/2 | 0/2 |
| 新分支保留状态2、3 | 2000步0/2 | 5000步0/2 |

老分支六局的仿真初态逐项一致。腕故障未改善，未触发后续老分支状态1、11复核；没有自动替换稳定策略。小样本结果不代表完整20局成功率。

较早的另一份300步候选（权重SHA以`ddc47f3e`开头）已在复制报告中从48/60补完到60/60：正常19/20、主故障15/20、腕故障7/20，内部加权71.0分。原48局结果和详情逐条保持不变；两类故障合计22/40，与原稳定基线的17+5相同。它与本轮最终300步候选是不同权重，不能混作同一个实验。

## 验收和备份

- 老分支100/200/300步均为234个有限LoRA张量，234个优化器计数分别准确对应步数。
- 新分支2500/3000/3500/4000/4500/5000步均为74个有限LoRA张量，74个优化器计数准确对应步数；原处理器状态与2000步来源相同。
- 本轮35段视频完整解码通过；按原生成代码哈希执行Notebook的两个展示单元格，10个嵌入视频输出与原视频逐项SHA一致。
- 最终老候选权重SHA：`3367a25a97b06101fdee066d16995f97dcb8c8ec35f2c0f5ded9c0bfb0404435`。
- 最终新5000步权重SHA：`2ac597610ca772cf95362dd91b9e6721b78fb6f69a8cf9c7212f67d6df571deb`。
- [本地最终检查点备份](D:/project/DCU/outputs/dual_training_20261025/artifacts/final_checkpoints_and_evidence.zip)：171107619字节，66个文件，包含旧正常头、旧故障头最终候选、新5000步完整检查点、优化器/RNG状态及相关证据与运行代码。整包与成员SHA均通过；SHA为`1ae129f668365cb777b211b9fc4454f2e6826683892cfc4e8d1d469589fe5e1c`。本轮中间权重和全部录像保留在服务器实验目录。
- [最终结果摘要](D:/project/DCU/outputs/dual_training_20261025/experiment_summary.json)
- [独立检查点审计](D:/project/DCU/outputs/dual_training_20261025/independent_final_checkpoint_audit.json)
- [本地复核](D:/project/DCU/outputs/dual_training_20261025/local_final_validation.json)
- [Notebook展示验证](D:/project/DCU/outputs/dual_training_20261025/display_validation.json)

专用控制内核`c02595f1-0a3c-40ab-97a8-b9800942fb29`已在确认没有绑定用户Notebook后删除；自建控制页已关闭。训练和评测进程均已结束，用户原页面保留。

执行中已处理两处问题：首轮保存后校验错误地以点号查找优化器计数字段，实际键为`state/.../step`；独立检查确认2500/3000步的74个计数全部正确，随后直接从3000接续。其后旧双适配器评测暴露出环境混用：旧流程的`activate_dcu.sh`使用vendor PEFT0.21.2，课程`env.sh`使用PEFT0.18.0，较旧版本未能精确加载新增故障模块。旧分支已切回原环境，另建`old_training_verified`重新训练300步；最初的`old_training`结果保留，最终评测采用复核环境的候选。新模型无需重训。

## 服务器入口

- [实验进度和录像Notebook](https://zzhpc.scnet.cn:65051/jupyter-forward/9ec52a137cf54d6db7ef7ac61da2bcfd/lab/tree/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01/results_view.ipynb)：运行对应单元格读取当前状态或展示已完成的录像。
- 实验根目录：`/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01`。
- 持久状态：根目录下 `state.json`；任务独立于浏览器，关闭控制页不停止训练。

## 已核实

- 002000模型在初始状态0、1的50步/10步执行对照均为0/2。74个LoRA张量加载完全一致；同一初始状态的物体位置、仿真状态和两路相机哈希配对一致。
- 对照没有证明10步优于50步。按预先声明的平局规则，后续新模型内部推理使用每10步重新观察；预测长度仍为50，训练配置结构保持不变。
- 两份训练数据的112个文件与原始允许数据manifest一致；均为同一34条轨迹、9990帧。
- 新模型从002000恢复模型、优化器、调度器及RNG。batch4首批更新预检通过，记录的分配峰值约1.7GiB；足够空闲显存后才放行旧模型进程。
- 本轮已观察到原生新模型训练PID88301与老故障头训练PID97125同时更新；父控制器PID88300。观测时新模型当前段新增450次更新、老模型新增150步，老模型分配峰值约2.6GiB。
- 两个子进程继承同一父控制器的设备锁；外部任务仍受同一锁排斥。训练分支不共享优化器或随机数状态。

## 本轮执行范围

- 老分支：从稳定fault适配器初始化，rank64、234个训练张量；300步、batch8、学习率5e-6衰减到1e-6。正常/主视图缺失/腕视图缺失配比25%/25%/50%；新建AdamW状态。每100步保存。
- 新分支：从002000真实恢复，rank8、74个训练张量；batch4、实际学习率1e-5。分三个1000步阶段续训至5000步，每500步保存。每个阶段重建DataLoader，框架没有保存epoch内游标。
- 并发只发生于旧300步和新2000→3000阶段。旧分支先完成后，新分支继续到5000步；随后评测依次运行。
- 各1000步新阶段后进行初始状态0的正常单局检查。
- 复制旧300步候选的48/60报告，在原有脚本严格协议检查通过后补完12局；原始报告保留。
- 老分支以官方初始状态0、10做正常/主故障/腕故障的小规模配对检查，保持0为黑屏、10为冻结。只有腕故障改善且其他分项不退步才进一步检查状态1、11。
- 新5000步与原2000步以相同控制间隔在保留的评测初始状态2、3上配对复核。
- 最后在CPU上完整解码本轮全部视频并生成校验清单。内部小规模试验不作完整成功率声明；不自动替换原稳定模型或课程指针，不提交比赛。

新模型名义训练样本槽为原2000加新增3000×4，合计约14000。原生日志按当前batch乘全局step显示样本数，不能把最终日志的5000×4解释为从头累计实际采样量。

## 目录说明

- `/public/home/xdzs2026_b0154/smolvla/` 主要是环境和基础模型资源；基础模型位于其中 `models/smolvla_base`。
- 老稳定权重来源为 `dcu_workspace/payload/clean`、`dcu_workspace/payload/fault`，本轮不覆盖它们。
- 原课程新2000步权重来源为 `smolvla_start/runs/experiment_document_resume2000_20261025_01/checkpoints/002000/pretrained_model`。
- 本次最终老分支新产物在实验根目录的 `old_training_verified/checkpoints/`，最初课程环境的试验保留在`old_training/checkpoints/`；新分支在 `new_training/step3000`、`step4000`、`step5000`，都与来源模型分开保存。

## 本机证据与接续

- `D:\project\DCU\outputs\dual_training_20261025\session.json`：自建浏览器页及专用控制内核记录。
- [当前状态快照](D:/project/DCU/outputs/dual_training_20261025/latest_state.json)
- [动作频率对照](D:/project/DCU/outputs/dual_training_20261025/ablation_state.json)
- [部署清单](D:/project/DCU/outputs/dual_training_20261025/parallel_deployment.json)
- [控制器](D:/project/DCU/scripts/run_dual_parallel_20261025.py)
- [原生恢复入口](D:/project/DCU/scripts/dual_native_resume_20261025.py)

只读状态可运行 `D:\project\DCU\outputs\dual_training_20261025\read_status.py`；它只操作会话记录中的自建页。若该页被关闭，会自建新页。启动标记 `dual_strategy_20261025_01.parallel.launch.json` 已存在，勿重复启动控制器或覆盖旧输出目录。
