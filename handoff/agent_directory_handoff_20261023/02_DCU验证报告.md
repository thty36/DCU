# 真实 DCU 迁移验证（2026-10-23）

已通过用户提供的 Edge 登录会话，在远程镜像内完成真实 DCU 检查。硬件为 1 张 BW DCU（gfx936，约64 GiB），Torch 2.9.0+das.opt1.dtk2604 / HIP 6.3.26093 / Python3.11 / LeRobot0.4.4。

## 已实测通过

- 远程基座与本机基座 SHA256 完全一致；上传包及30个清单文件均通过哈希检查。
- 正常头74个、故障头234个LoRA张量均完整加载，逐张量最大误差0。
- 同一任务原始训练轨迹的5帧：正常头5次预测、故障头5次预测及主黑/主冻/腕黑/腕冻4次预测，全部有限且输出形状[1,10,7]。
- 两套头都完成真实BF16反向传播及一次AdamW更新，梯度有限，参数确实变化。更新仅在内存中，原检查点文件哈希未改变。
- 正常头、故障头预热后单个10步动作块约0.394s、0.111s；这是固定输入检查的耗时。

## 结论与边界

本地微调权重能够在该DCU镜像中推理和继续训练。上述输入是5个训练帧，**不构成LIBERO机器人任务成功率**，也不能证明跨运行时预测完全相同。

本机开发环境使用LeRobot0.6.1/Transformers5.5.4；镜像为0.4.4/4.57.6。适配加载时只忽略配置字段`pretrained_revision`，基座严格加载，权重未修改。PEFT0.21.2离线安装到独立`vendor`目录，保留镜像原Torch和依赖。

离线LIBERO依赖与场景已安装到独立`sim_vendor`，16个Linux wheel与官方PyPI哈希逐个核对。软件EGL使用llvmpipe；MuJoCo原生EGL接口桥接至robosuite后，**真实赛题场景已完成官方初始状态重置、两路256×256图像渲染和10步仿真**。50个官方初始状态可加载，物理库/资产未改。证据`outputs/dcu_remote_validation_20261023/remote_files/simulation_bridge_probe.json`。

### 跨版本行为检查（23:03，修复验证中）

同一输入、同一固定噪声的14次NVIDIA/DCU对照发现较大动作差异：正常头最大归一化动作差2.068，故障头最大1.129，不能称为行为一致。已进一步定位：图像、机器人状态、语言嵌入和掩码相同；差异从视觉编码器开始。标准数学注意力后端不改变该差异。

镜像Transformers4.57.6与训练版5.5.4的视觉位置映射不同；float32完整32×32网格的1023个位置编号不同。已准备`remote/vision_position_compat.py`，仅在当前进程覆盖该forward方法，不改权重或系统包，带旧方法源码校验。兼容探针已完成，首帧视觉嵌入最大误差从约879.8降至0.00458，动作最大误差从1.504降至0.0218。完整14次固定输入复查亦通过，正常头最大归一化动作差0.1106（原2.068）、故障头0.1015（原1.129），对应物理动作分量最大差约0.0492和0.0402。仍有数值残差，不能宣称逐位一致或任务表现相同。详见paired_positions_comparison.json。兼容后的两套权重也再次完成BF16反向及内存更新。

旧映射的6回合诊断任务在模型准备阶段已停止，日志保留为`pilot_old_runtime.log`，不能算作成功率。后续先确认兼容数值检查，再重新启动真实任务。镜像旧版训练loss也与本机有padding/动作维度处理差别；正式续训前需对齐训练目标，前述BF16检查只证明能够执行梯度和优化器。

## 可复核证据

- [原始DCU模型检查报告](<D:/project/DCU/outputs/dcu_remote_validation_20261023/adapter_audit_report.json>)
- [上传文件哈希检查](<D:/project/DCU/outputs/dcu_remote_validation_20261023/transfer_audit.json>)
- [检查脚本](<D:/project/DCU/handoff/remote/audit_adapters.py>)
- 本地上传包：`handoff/DCU_VALIDATION_PAYLOAD_20261023.zip`（65,121,568字节）。
- 远程工作区：`/public/home/thty36/dcu_validation_20261023`。
- 远程模型报告：`adapter_audit/report.json`，预测数组：`adapter_audit/predictions_clean.npz`、`predictions_fault.npz`。

复查命令（远程Jupyter终端）：

```bash
cd /public/home/thty36/dcu_validation_20261023
cat adapter_audit/report.json
```

检查脚本拒绝覆盖已有报告。如需独立重跑，使用新的工作目录并准备相同payload；不要删除既有结果或同时启动第二个DCU模型作业。


## 真实DCU任务验证与当前运行

更新：2026-10-23T23:24:16+08:00。

已完成正常/主/腕各2回合诊断，seed42、每回合最多500控制步：

| 场景 | 成功/诊断回合 | 控制步数 |
|---|---:|---|
| 正常 | 2/2 | 成功305、250步 |
| 主相机 | 0/2 | 黑屏、首帧冻结均500步未成功 |
| 腕部相机 | 1/2 | 黑屏500步失败；首帧冻结244步成功 |

这是6回合诊断，故障按状态0黑屏、状态1冻结，**不是正式20回合分配，不作为完整成功率或比赛分数**。杯子入内且关门才算成功，状态0正常成功的关键帧和轨迹已下载。

完整60已真正启动，远程`full60_positions_queue.json`为`full60_running`、模型PID8880。结果`full60_positions_zero_ns1/result.json`，日志`full60_positions_zero_ns1.log`。顺序为主/腕/正常，官方0..19、主腕各前10黑屏后10冻结、seed42、最多500步；与本机zero NS1最新候选同配置。当前部分结果不估总分，最终以`complete=true`且三组各20条为准。

已确认两版完整预处理链在同一原始输入上逐位一致：状态归一化、两路图像、语言token和mask均误差0，见`preprocessor_comparison.json`。原生设备噪声同seed42最大差约8.35e-7，尚无证据将大幅任务差距归于随机数实现。

需继续核查重复性：同一DCU的主黑状态0在诊断中失败、完整60开头成功240步；首步机器人state8完全相同，但首帧渲染/动作有差异。两次运行场景顺序不同，**根因未确认**，不能直接把差异全归于DCU或某个图像处理改动。也不要把不同运行的成功样本拼接成一份成绩。

本机补做了真实VLM标量对照：五帧×NS1/10的old/new/repeat共30次预测全部逐位相同，见`outputs/whole_model_flow_scalar_audit_20261023/report.json`。正常18→16的运行差异仍需环境图像、切头状态和重置顺序对照。

后续正式DCU续训前需对齐旧LeRobot的动作padding/有效动作维度/loss归一化。当前已完成的BF16更新证明可执行训练操作，不等于新的完整训练成绩。
