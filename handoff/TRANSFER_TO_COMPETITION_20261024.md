# 后续：把基线迁移到比赛账号

**当前DCU是非比赛账号的验证环境。** 本轮只准备迁移材料；真正比赛账号的入口、目标目录和官方runner尚未提供，因此尚未上传到比赛账号。这里的“基线”表示已核验可加载、可推理的参考起点，不表示正常100%达标或已获正式参赛资格。

## 应迁移哪一个版本

迁移 `clean80 + fault1500`：正常头74张量，故障头234张量；正常NS10/NAS10，故障NS1/NAS10；仅凭观察健康状态切头并置零坏视图，L0空抓重规划。不要只传LoRA而遗漏处理器、归一化、切头代码、视觉位置兼容和推理参数。

| 文件 | SHA256 |
|---|---|
| clean/adapter_model.safetensors | `e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227` |
| fault/adapter_model.safetensors | `ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e` |
| 镜像内基座model.safetensors | `7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb` |

本机受控完整60为15/16/10、内部69.0分；验证账号旧共享重置完整60为17/12/5、59.5分，生命周期不同，不能直接认定迁移损失为9.5分。新600步候选完整60为15/13/9、63.0分，不进入迁移基线。

## 迁移集

本机 `D:\project\DCU\handoff\COMPETITION_TRANSFER_20261024`：

- `baseline_runtime.zip`：两套原权重、处理器、推理与兼容脚本、五个训练帧检查样本、固定噪声、已完成结果证据和内部清单。
- `simulation_assets.zip`：原LIBERO/robosuite/bddl纯Python与场景资产。
- `simulation_wheels.zip`：已核验的Linux Python3.11离线仿真依赖。
- `competition_stage_baseline.py`：只校验和展开到新目录，不联网、不装包、不启动模型、不覆盖已有目录。
- `transfer_manifest.json`：所有文件SHA、字节数、基座SHA、版本和未达标声明。
- `README.md`：本说明副本。`package_verification.json`保存本机实际验证结果。

不包含镜像、官方基座和完整训练数据；镜像应有上述基座及SmolVLM tokenizer。正式续训前另行迁移并核验原任务2的34条轨迹/9990帧；包内五帧仅用于加载/预测/临时反向检查，不能当作正式训练集。

## 比赛账号操作顺序

1. 先记录真正比赛账号入口、挂载目录、镜像tag、已分配卡和官方runner位置。推荐同一镜像 `appstore.scnet.cn:5000/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel`。不用当前验证账号路径冒充目标。
2. 将迁移集完整上传到比赛账号的新目录；这是工作区迁移，不是向比赛邮箱提交最终作品。
3. 在该目录运行下列校验/展开。把示例 `<比赛用户>` 替换为实际账号目录，不原样复制占位符。

```bash
/root/smolvla/venv/bin/python competition_stage_baseline.py --verify-only
/root/smolvla/venv/bin/python competition_stage_baseline.py \
  --target /public/home/<比赛用户>/dcu_baseline_20261024 \
  --account-label '<实际比赛账号标识>'
```

4. 进入新目录，在独立vendor里离线安装补充依赖。保留镜像DTK Torch：

```bash
cd /public/home/<比赛用户>/dcu_baseline_20261024
/root/smolvla/venv/bin/python -m pip install --no-index --no-deps \
  --target vendor payload/wheels/peft-0.21.2-py3-none-any.whl
/root/smolvla/venv/bin/python -m pip install --no-index --no-deps \
  --target sim_vendor sim_wheels/*.whl
export PYTHONPATH="$PWD/sim_vendor:$PWD/vendor:$PWD/scripts:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export LIBERO_CONFIG_PATH="$PWD/libero_config"
```

5. 核对实际设备、Torch/HIP/LeRobot/Transformers版本和依赖导入；本包适配的是0.4.4/4.57.6，源码不匹配时兼容保护会拒绝运行，不能跳过校验硬套。先做场景渲染/重置，再做固定输入加载与临时训练检查：

```bash
/root/smolvla/venv/bin/python scripts/audit_adapters_training_semantics_20261024.py --workspace "$PWD"
```

报告应显示两套头load/forward/BF16backward/scratch optimizer通过，原权重未改。该步骤不是正式训练或任务成功率。

6. 用比赛提供的**原runner**验收输入/输出接口和完整60。下面只用于与本机受控结果对照的自测，不能静默替换比赛runner的重置行为：

```bash
/root/smolvla/venv/bin/python scripts/eval_libero_image_fresh_20261024.py \
  --policy.path "$PWD/payload/clean" --fault-adapter-path "$PWD/payload/fault" \
  --num-inference-steps 10 --n-action-steps 10 \
  --fault-num-inference-steps 1 --fault-n-action-steps 10 --fault-input-mode zero \
  --empty-grasp-recovery --scenario all --scenario-order clean image image2 \
  --episodes 20 --max-steps 500 --seed 42 \
  --out "$PWD/results/fresh_diagnostic.json" --record-dir "$PWD/results/fresh_videos"
```

每台机器只跑一个VLM，输出用全新目录。`scripts/eval_libero_image_positions.py`保留已验证的旧共享重置版本供差异定位；哪个符合正式流程须以比赛原runner为准。

## 迁移验收与正式参赛缺口

迁移完成需具备：正确比赛账号记录；传输SHA一致；基座/适配器/处理器加载核验；真实DCU有限预测；完整60和日志录像；保留模型来源、源码、环境、时间和实际配置。当前验证账号的报告只作参考，不算该验收已完成。

赛题原文要求BW1000单卡100小时内参数高效微调。本机NVIDIA已训练权重可用于方案预验证，但能否作为正式热启动模型尚未核验；如正式要求从官方基座在指定DCU训练，则在比赛账号重训并记录完整预算/保存恢复。还需补齐比赛统一模板的优化报告，最终作品提交流程与本次迁移分开处理。

用户目标正常20/20仍未达到；当前迁移包不得标成最终合格作品。
