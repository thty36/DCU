# 新老模型继续训练：本轮接续记录

状态：训练、配对推理、16个检查点CPU复核、19段视频完整解码、10个Notebook嵌入视频校验以及本地完整备份均已完成。用户明确要求继续训练，延续此前双分支差异策略和并发授权。

实际服务器目录：`/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_continue_20261025_03`。父控制器PID736301，日志`controller.origin_verified.log`。

新模型从上一轮005000完整恢复，rank8、batch4、实际lr1e-5，分5个1000步阶段续训到10000，每500步保存。训练沿用完整34条轨迹9990帧。每阶段严格比较74个模型张量、222个优化器张量、8个随机状态张量及调度器；原生迭代器位置未保存。

老故障头从上一轮old_training_verified/000300完整恢复到900，rank64、234张量、batch8、固定lr1e-6，相机样本配比正常12.5%/主缺失12.5%/腕缺失75%。702个优化器张量、PCG64及Torch CPU/DCU随机状态逐项一致。老分支已完成，400/500/600/700/800/900均保存完整模型和优化器。两条分支已观测到同时更新。

老环境`activate_dcu.sh`/PEFT0.21.2，新环境`smolvla_start/env.sh`/PEFT0.18.0。不要混用，不升级依赖。旧加载器相对路径`models/smolvla_base`以其脚本父目录为根，必须使用原`dcu_workspace/scripts/dual_adapter_loading.py`。训练脚本显式将该目录放到sys.path首位，训练前调用validate_adapter_pair确认真实基础模型目录。旧评测直接执行原目录的dual_legacy_eval_20261025.py。

本轮失败尝试02保留：复制旧加载器到实验目录导致400步保存时相对模型路径检查失败；400只存了权重，没有优化器，不可作为完整恢复来源。新分支当时只更新400次尚无5500检查点。因此03从未改动的旧300和新5000重新接续，未使用不完整检查点。03还保留了启动前旧根路径配置的CPU失败日志于prelaunch_snapshot；修复后使用launch.origin_verified.json唯一标记启动。

计划自动运行：完成新10000后，分别在初态0检查6000/8000/10000；在未参与本轮筛选的初态4、5比较5000/10000。旧300与900均在初态0、10做正常/主故障/腕故障各2局比较。共7局新、12局旧，预计19段视频。不重复历史full60，不自动替换稳定模型或课程指针。

本地控制：`D:\project\DCU\outputs\dual_continue_20261025_03\session.json`，专用内核596da1fa-219c-48d1-8922-7101451ea038。状态只读标签为status_session.json，可用read_status.py；后台训练不依赖浏览器。隐藏控制页会冻结WebSocket，bufferedAmount>0时先检查持久化标记和状态，再运行refresh_control.py复用内核重建专用页。不要重复create新内核。

只读Notebook：实验根目录results_view.ipynb，目前可运行两格查看进度，源代码和辅助脚本均有本地记录。

本轮结束流程已完成。原流程：运行本地prepare_finish.py生成finish_verified_run.py，再通过专用IPython内核提交。该脚本在CPU独立审查16个检查点、逐项配对物理初态、完整解码19段录像，校验固定Notebook全部源代码后执行两格、保存10段嵌入视频并签名，最后打包。随后使用read_status.py读取bundle_manifest.json，并用download_continue_bundle_20261025.py分块下载、核对整包及所有成员SHA；同步关键JSON/Notebook、写最终handoff和本地复核，清理本轮专用内核与自建标签。

原稳定头与上一轮所有来源检查点均受SHA保护。不要把课程根目录或环境目录当成最终检查点目录。

## 最终结果与备份

新模型5000和10000步在固定初态4、5均0/2，6000/8000/10000步在初态0也均未成功。老故障头300→900步的初态0、10对照：正常1/2→2/2，主故障2/2→1/2，腕故障0/2→1/2。两次对照初态逐项一致；正常头相同，正常差异不能归因于故障头训练。均是小样本，不自动替换稳定模型。

[本地完整备份](D:/project/DCU/outputs/dual_continue_20261025_03/artifacts/final_checkpoints_and_evidence.zip)：176799437字节，116文件，SHA `b4a875195dc9cf415312522d07c57a5ae16890b7db9cb4b61ad8a4a8524b4fe6`。整包、全部成员与前一轮源模型/优化器/RNG逐文件匹配复核通过。

[本地复核](D:/project/DCU/outputs/dual_continue_20261025_03/local_final_validation.json)；[已嵌入实际录像的Notebook](D:/project/DCU/outputs/dual_continue_20261025_03/downloads/results_view.ipynb)。

后台结束后发现完成状态误写入resolved_incident.json：原因是IPython exec共享全局变量p，覆盖了状态文件变量。已从核验过的ZIP恢复原事件JSON，将真实完成状态写回postprocess/status.json；模型和备份未改动。第四阶段使用函数闭包加隔离exec作用域避免该问题。专用内核596da1fa复用于第四阶段，结束后由一次性本地备份任务按绑定/idle状态安全清理。

用户再次要求继续训练后已启动第四阶段，详见DUAL_MODEL_PHASE4_20261025.md；不要重复运行第三阶段控制器。
