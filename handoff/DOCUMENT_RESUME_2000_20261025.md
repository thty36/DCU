# 课程模型真实续训至2000步（2026-10-25）

用户要求“继续训练”。本轮从上一轮001000检查点恢复，再执行1000次更新，累计2000步；训练及随后课程单局推理、视频解码均完成，阶段返回码全部为0。

## 配置和结果

| 项目 | 本轮实测 |
| --- | --- |
| 数据 | 同一官方34条轨迹、9990帧，task_index仅2 |
| 训练范围 | 1000→2000；新增1000次更新，batch1、rank8、371328个可训练参数 |
| 学习率 | 保留原调度器终点状态，新增阶段为1e-5，无重新warmup |
| 保存 | 独立目录保存001500和002000，原001000全部文件SHA保持不变 |
| 参数 | 两个新检查点各74个LoRA张量，全部有限，均相对001000发生变化 |
| 真实优化器计数 | 001500的74个计数均为1500；002000均为2000 |
| 单局结果 | 显式重载002000，成功0/1，仍未完成任务 |
| 录像 | 500帧，H.264，256×256，80fps，6.25秒，完整解码通过 |

本轮没有升级课程依赖或修改安装源码，未执行正式测评。正常单局失败不能推断完整20局或故障成功率；累计2000个样本槽约为9990帧数据的0.20轮遍历。

## 恢复审计

安装的LeRobot源码中，`make_policy` 已加载PEFT模型，训练函数随后还会调用 `wrap_with_peft`。本轮使用独立进程入口 `resume_document_peft_20261025.py`：保留已加载的适配器，启用原74个LoRA参数训练，并跳过重复封装。实际优化更新、训练状态加载及保存仍使用原课程LeRobot训练器。

首个更新前已核对：

- 74个模型张量与001000完全一致，最大加载误差0。
- 222个优化器状态张量与原文件逐项一致，参数组相同。
- 8个随机数状态张量与原文件逐项一致。
- 调度器状态完全一致，恢复步数1000，当前及下一步学习率均为1e-5。
- 10个安装源码文件SHA受到入口保护；最终审计确认安装源码未改。

原生框架没有保存DataLoader在epoch内的迭代器位置，重启后会重新创建迭代器。这里证明模型、优化器、调度器和RNG恢复正确，不声称逐样本无缝衔接。

## 当前模型和录像

新模型：

```text
/public/home/xdzs2026_b0154/smolvla_start/runs/experiment_document_resume2000_20261025_01/checkpoints/002000/pretrained_model
```

权重SHA：`03eb4e991f003c19560b9186801bec68d141d5c675375107bfb10fa29c43deed`。

当前 `smolvla_start/last_experiment_checkpoint.txt` 已指向该002000检查点；此前100步、1000步模型及旧基线文件保留。另有001500中间检查点，未对它单独评测。

本轮记录目录：

```text
/public/home/xdzs2026_b0154/smolvla_start/document_runs/document_resume2000_20261025_01/
```

包含 `state.json`、`resume_audit/resume_audit.json`、各阶段日志、`eval_info.json`、`results_view.ipynb`、`final_artifact_audit.json` 和完整检查点ZIP。

[本轮2000步模型录像Notebook](https://zzhpc.scnet.cn:65051/jupyter-forward/9ec52a137cf54d6db7ef7ac61da2bcfd/lab/tree/public/home/xdzs2026_b0154/smolvla_start/document_runs/document_resume2000_20261025_01/results_view.ipynb)

本机备份：`D:\project\DCU\outputs\document_resume_2000_20261025\artifacts`。完整ZIP `checkpoints_1500_2000_complete.zip` 为8379737字节，含两份模型、优化器、调度器和RNG状态，28个文件逐项SHA通过；整包SHA为 `848354a684c96b25b395a3796a5c820c1dc23fb25d910d55c41464624d4f9b91`。

## 后续接续注意

本轮入口固定为001000→002000，包含防重复和新目录保护，不能原样再执行来获得3000步。下一轮应把恢复源明确指向上述002000，并设置新的目标和独立输出目录；继续沿用相同恢复审计。框架日志把步数取整为1K/2K，不能据中间日志标签认定已完成，应以精确训练状态文件和优化器计数为准。
