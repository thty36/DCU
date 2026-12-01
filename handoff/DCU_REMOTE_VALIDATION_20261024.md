# 真实DCU运行与本轮验证

**账号性质已由用户明确：当前远程环境是非比赛账号的验证环境。** 本文的DCU结果均为预验证，真正比赛账号尚未迁移。比赛账号任务见 [迁移说明](TRANSFER_TO_COMPETITION_20261024.md)。

2026-10-24。实时状态以 `D:\agent对话\DCU\state.json` 和各 `experiment.json` 为准；本文件说明已完成验证和操作入口，不是比赛平台成绩证明。

## 当前环境

远程根目录 `/public/home/thty36/dcu_validation_20261023`。1张BW DCU（gfx936、约64GiB），Python3.11.9，Torch2.9.0+das.opt1.dtk2604，HIP6.3.26093，LeRobot0.4.4，Transformers4.57.6。使用镜像自带 `/root/smolvla/venv/bin/python`，不要替换DTK Torch。

本机 `dcu-smolvla` 容器保持关闭。NVIDIA测试使用 `D:\project\DCU\.venv`，远程DCU作业通过用户已登录Edge的Jupyter环境运行。两台机器各自最多一个VLM进程。

## 已验证的结果

| 验证 | 实际结果 | 证据 |
|---|---|---|
| 远程旧完整60 | 正常17/20、主12/20、腕5/20，内部加权59.5 | `outputs/dcu_remote_validation_20261024/validated_full60.json` |
| 原权重与源码 | clean/fault/base哈希一致，原11个运行源码匹配 | 同上；原始Linux报告保持原样 |
| 训练语义对齐后的真实DCU审计 | clean74/fault234全部严格加载误差0，14次预测有限，全部可训练张量BF16梯度有限，临时AdamW更新成功 | `progress_1440/adapter_audit_training_semantics_20261024__report.json` |
| 权重保护 | 两套检查点文件未变；未做正式长程续训 | `validated_training_and_initial_arrays.json` |
| 原生环境重复性 | 共享采样器3→5→7；每回合新建后3→3→3，全部采集数组逐位一致 | `progress_1440/reset_fresh_probe_20261024__report.json`、`remote_semantics_queue_20261024.json` |
| 跨平台初始数组 | 固定模型位置完全相同，动态状态最大差6.32e-16，主/腕像素平均差1.059/0.789 | `validated_training_and_initial_arrays.json` |

旧完整60使用共享hard reset和0.4.4终止自动reset，与本轮每回合新建环境的结果不可直接作为同条件收益比较。每回合新建只调用原生构造/重置，不修改资产、物理参数、官方初始状态或成功判定；最终比赛若使用不同生命周期，仍需在比赛原始runner中复核。

## 当前完整评测

`fresh60_queue_20261024.json` 在上述真实训练审计结束后启动。队列PID21203、模型PID21204；新输出目录 `fresh60_zero_ns1_20261024`，日志 `fresh60_zero_ns1_20261024.log`。

配置：原clean80+fault1500，正常10个积分步、故障1个积分步，动作块执行10步；只依据观察到的相机健康状态切头并置零坏视图，L0空抓恢复；官方任务9，三种场景各20、初始状态0..19、每回合500步、seed42；每回合新建原生环境。按正常→主→腕执行。

本机新训练的292张量腕部候选尚未上传。其NS10腕部9/20优于旧NS10的7/20，但低于旧NS1的10/20；新头主相机完整20为13/20，低于旧头16/20，不能默认替换。

远程只读核对命令（在已有Jupyter终端手动执行）：

```bash
cd /public/home/thty36/dcu_validation_20261023
cat fresh60_queue_20261024.json
tail -n 8 fresh60_zero_ns1_20261024.log
/root/smolvla/venv/bin/python - <<'PY'
import json
from pathlib import Path
d=json.loads(Path('fresh60_zero_ns1_20261024/result.json').read_text())
print('complete:',d['complete'])
print({k:{'completed':len(v),'successes':sum(v)} for k,v in d['per_episode'].items()})
print('score:',d['score'] if d['complete'] else None)
PY
```

只有进程退出、队列completed、结果complete=true、三组各20条、权重与源码核验通过，才报告完整加权分。部分进度不能估分，不能拼接不同模型或超参数的分项。

## 环境变量和兼容入口

仅在已有作业结束、需要新作业时使用；当前不要重复启动模型。

```bash
cd /public/home/thty36/dcu_validation_20261023
export PYTHONPATH="$PWD/sim_vendor:$PWD/vendor:$PWD/scripts:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export LIBERO_CONFIG_PATH="$PWD/libero_config"
```

推理必须使用已验证的视觉位置映射 `vision_position_compat.install_training_vision_positions()`；需要在新训练进程对齐本机loss时，再调用 `training_loss_compat.install_training_loss_semantics()`。两者均只覆盖当前进程方法并严格校验原源码，不改安装包或检查点。远程新评测入口在 `scripts/eval_libero_image_fresh_20261024.py`，不能移到根目录，否则其相对路径根目录改变。

正式续训还需核验34条任务2原始轨迹/9990帧全量迁移、数据读取和保存恢复。当前审计只用选定训练帧，不代表全量训练管线已经完成。不得混入其他轨迹或用评测目标/初始状态编号/真实故障标签作为策略输入。

## 浏览器连接

代理 `127.0.0.1:3456` 已连接用户Edge9222。当前自有target见 `outputs/dcu_remote_validation_20261024/browser_session.json`（旧auto-y页签已观察到关闭，随后新建了只读报告页签）；用户原始Jupyter页签与其终端/内核保留。

后台Jupyter fetch曾积压，已验证的只读替代方法是直接导航同源Contents API再读取JSON DOM。项目脚本 `tmp/fetch_dcu_navigation_20261024.ps1` 会拒绝覆盖本地证据，例如：

```powershell
& '.\tmp\fetch_dcu_navigation_20261024.ps1' `
  -RemoteNames @('fresh60_queue_20261024.json','fresh60_zero_ns1_20261024/result.json') `
  -LocalDirectory 'outputs\dcu_remote_validation_20261024\新的快照目录'
```

本轮临时kernel `cba0cc8c-a661-44d7-8890-739b8e5ac84f`。两个队列均已核验 `start_new_session=True` 且会话与kernel独立；结束后只清理这个自有kernel和自有页签，保留用户资源。`/json/version`返回404不代表Edge未启动，不能据此重复重启浏览器或远程模型。
