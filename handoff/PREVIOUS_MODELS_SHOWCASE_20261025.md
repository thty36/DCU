# 此前模型统一视频展示（2026-10-25）

用户要求把此前训练模型按课程 Notebook 的方式展示。已复用已完成的真实推理录像，未启动训练或新推理。

## 使用入口

- [服务器展示 Notebook](https://zzhpc.scnet.cn:65051/jupyter-forward/9ec52a137cf54d6db7ef7ac61da2bcfd/lab/tree/public/home/xdzs2026_b0154/smolvla_start/previous_models_view_20261025.ipynb)：打开后运行对应模型的代码单元格即可播放。每个模型单元格可独立运行。
- 服务器辅助文件：`/public/home/xdzs2026_b0154/smolvla_start/model_showcase_20261025/`，包含 manifest、展示函数、Notebook 副本和校验报告。
- [本地 Notebook 副本](D:/project/DCU/outputs/model_showcase_20261025/previous_models_view_20261025.ipynb)：代码引用服务器绝对路径，应在对应服务器环境运行。
- [旧稳定模型成功录像](D:/project/DCU/outputs/model_showcase_20261025/previous_stable_success.mp4)：正常视觉单局，312步成功。由已有本地 Notebook 提取，与服务器原始视频 SHA256 一致。

## 展示内容

| 模型组 | 视频数 | 结果范围 |
| --- | ---: | --- |
| 此前稳定双适配器策略 | 3 | 正常视觉独立单局成功；两段故障视频取自历史完整60局评测的初始状态0；完整评测报告仍单独引用 |
| 故障头追加300步候选 | 3 | 取自尚未完成的评测，正常20局、主故障20局、腕故障8局；无完整综合分数 |
| 课程两轨迹100步 | 1 | 正常视觉单局0/1 |
| 完整34轨迹1000步 | 1 | 正常视觉单局0/1 |
| 恢复续训至2000步 | 1 | 正常视觉单局0/1 |

场景名、是否成功、控制步数（原始记录提供时）、实际推理检查点、结果文件、录像文件均显示在相应视频旁。完整60局结果、独立演示和候选未完成评测分别标注；这些录像不构成统一条件下的新评测。

## 校验与产物

- 对照原始 JSON 结果核实9段视频结局；对照报告中的加载审计或 `inference_checkpoint.txt` 核实检查点。
- 对检查点权重、报告、视频记录 SHA256；9段视频通过 ffprobe 检查和 ffmpeg 完整解码。
- 实际执行5个模型展示函数，9个嵌入式视频输出解码后的 SHA256 与源视频逐一一致。
- Notebook schema 校验通过；下载副本的 SHA256 与服务器一致。
- [远端校验报告副本](D:/project/DCU/outputs/model_showcase_20261025/showcase_validation.json)
- [本地复核结果](D:/project/DCU/outputs/model_showcase_20261025/local_artifact_validation.json)
- [录像及模型清单](D:/project/DCU/outputs/model_showcase_20261025/model_showcase_manifest.json)
- [构建脚本](D:/project/DCU/scripts/build_previous_models_showcase_20261025.py)

本次专用控制内核 `922cf741-4e59-409d-bc61-11ca68a39869` 已删除，两个自建控制页已关闭，用户原有页面保留。浏览器后台连接曾暂停；恢复后先读取服务器校验报告确认构建已成功，未重复执行构建。
