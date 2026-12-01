# 第四阶段：10000/900步继续训练

用户再次明确要求继续训练；在核实第三阶段实际已完成后启动本阶段，延续新旧分支分别使用原环境、全状态恢复和并发授权。

本轮服务器根目录：`/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_continue_20261025_04`；父控制器PID1550940。唯一启动标记为同级`dual_continue_20261025_04.launch.json`。不要重复启动。

## 策略与来源

- 新模型：从第三阶段`new_training/step10000/checkpoints/010000`恢复，权重SHA`6221d449e52a77ed3300197edc6b59fd2b760be23b5f24e594abc24412f39214`。rank8、batch由4增至8、实际lr保持1e-5，目标15000步；每500步保存，按1000步阶段恢复，预测长度50。增加batch使本轮新增样本槽40000，原始累计约74000，原生控制台的15000×8不是历史真实累计采样量。
- 老故障头：从第三阶段`old_training/checkpoints/000900`恢复，权重SHA`8b63cb45f2eefaaea1482e0309fb35c72ef75ac9f35cefb3b73d4da285b7a30c`。rank64、batch8、lr1e-6，900→1500步。采样比例正常12.5%、主故障37.5%、腕故障50%，增加主相机故障回放。本轮老分支已完成，1000/1100/1200/1300/1400/1500完整检查点均已保存。
- 新分支恢复222个优化器张量、8个随机状态张量及调度器，首批batch8实际更新通过。老分支恢复702个优化器张量和PCG64/Torch CPU/DCU随机状态，并新增校验234个训练参数名称与来源顺序完全相同。均在首个更新之前核验。两分支已观察到同时更新。
- 完整34条轨迹9990帧，两个数据副本112个文件与原manifest一致。原始稳定头、来源检查点及课程指针按SHA保护。没有自动晋级或比赛提交。

新环境为`smolvla_start/env.sh`/PEFT0.18.0，旧环境为`activate_dcu.sh`/vendor PEFT0.21.2。不要升级或混用。旧版加载器必须来自原`dcu_workspace/scripts`，否则其相对models路径会改变；旧训练明确将该目录放在sys.path首位，训练前验证基模型路径，旧评测直接执行原目录脚本。

## 自动后续流程

父控制器完成15000步后，在初态0检查11000/13000/15000；在初态6、7对照来源10000与15000；在初态1、11比较旧900与1500的正常/主故障/腕故障。旧1是黑屏、11是冻结。共7局新、12局旧，生成19段录像。小样本不作为完整60局成功率。

专用内核596da1fa-219c-48d1-8922-7101451ea038已安排`phase4_wait_finalize`，等待训练和推理完成后执行CPU独立检查16个检查点、完整解码19段视频、核验Notebook全部源代码后执行两格并验证10个嵌入视频，最后保存并签名Notebook、生成完整ZIP及SHA。状态为根目录`postprocess/status.json`。任务在函数闭包内用隔离exec作用域运行，避免上一阶段IPython共享全局变量p误写状态位置的问题。

[本轮进度与录像](https://zzhpc.scnet.cn:65051/jupyter-forward/9ec52a137cf54d6db7ef7ac61da2bcfd/lab/tree/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_continue_20261025_04/results_view.ipynb)。目前Notebook可运行查看实时进度；最终会自动保存嵌入录像输出。

本地一次性备份进程已启动：启动器PID19552，实际Python子进程29372，脚本`outputs/dual_continue_20261025_04/complete_local_backup.py`，四小时上限，仅等待/下载/验证，不启动训练。它使用自己的只读浏览器标签，完成后自动下载ZIP、核对整包与每个成员、核对全部起始模型/优化器/RNG与第三阶段本地ZIP、提取小型证据与Notebook，写入`local_final_validation.json`；随后只清理未绑定用户Notebook且idle的本任务内核和自建标签。不要再启动第二个本地备份进程。查看`local_backup_worker_status.json`及stdout/stderr日志。默认沙箱Get-Process可能看不到该进程，应在已授权的提升命令中按本脚本路径过滤CIM，不要误判它停止。

## 接续与文件

本地会话与脚本目录：`D:\project\DCU\outputs\dual_continue_20261025_04`。`session.json`控制页，`status_session.json`只读进度页，`worker_reader_session.json`供后台备份独立使用。不要让并行读取脚本共用同一浏览器标签导航。

新控制页使用独立命名Jupyter工作区`lab/workspaces/dcu-owncontrol04`，等待LabShell就绪后附加内核，避免默认Lab工作区自动跳转丢失window元数据。后台标签长期闲置仍可能冻结WebSocket；检查bufferedAmount与消息日期，必要时运行refresh_control.py，复用已有内核，不重复create。模型任务不依赖浏览器控制连接。

关键代码：`scripts/run_continue_phase4_20261025.py`、`continue_native_phase4_20261025.py`、`continue_old_phase4_20261025.py`、`show_continue_phase4_20261025.py`、`finalize_continue_phase4_20261025.py`。后台worker只做本次有限任务的结果交付，没有设置周期自动化或发送外部消息。

第三阶段已完成并备份：176799437字节、116文件，SHA`b4a875195dc9cf415312522d07c57a5ae16890b7db9cb4b61ad8a4a8524b4fe6`；详见DUAL_MODEL_CONTINUE_20261025.md。新10000步仍0/2；旧900步相对旧300步的正常1/2→2/2、主2/2→1/2、腕0/2→1/2。正常头未改，正常结果变化不能归因于故障头训练。这是本轮增加新模型样本量、平衡主/腕回放的依据，尚未证明这些改变会提升正式成功率。

## 最终完成状态

训练及评测已完成。北京时间2026-10-25 22:42评测结束，22:46完成CPU复核、本地备份及资源清理。新模型15000步，老故障头1500步。

本轮配对：新10000→15000步在初态6、7均0/2；旧900→1500步在初态1、11的正常、主故障、腕故障分别均2/2、2/2、1/2。没有新增成功案例；各项仅2局，不等于完整比赛成功率。不要与上一轮不同初态的结果直接比较。

完整备份：D:/project/DCU/outputs/dual_continue_20261025_04/artifacts/final_checkpoints_and_evidence.zip，175249928字节，106文件；SHA39db89972077b1b9ae3721a0638204fe2a33c6d063de6ee5fbdde5ed2f16bb02。16个检查点、19段视频完整解码、10个嵌入视频及跨轮模型/优化器/RNG来源链全部复核通过。

原摘要旧计数字典误沿用source300/candidate900键名，实际source_step=900、target_step=1500、原始报告模型路径和权重对应正确；已按原始报告生成corrected_experiment_summary.json并修正本地finalizer后续命名。原ZIP保持原样以保留校验链。Notebook直接读取状态，阶段标签正确。

备份worker已完成，专用内核596da1fa在idle且无Notebook绑定时删除成功，自建控制标签已清理。仅状态查询时读取local_final_validation.json即可，不要重建内核或再启动训练。
