# b0154 测试账号当前进展

本地采集时间：2026-10-24T22:09:42.389215+08:00。这是用户指定的测试账号，未进行比赛提交。

完整60局已结束并独立核验：正常16/20、主相机故障17/20、腕部5/20，内部加权65.0分。正常100%尚未达到。已传输全部约627MB文件并通过完整SHA校验。本机Docker保持关闭。

用户明确：只要在账号home下即可，无需重新搭建。现有home环境和工作区已经验证完成，后续所有代码、依赖安装、缓存及结果均放在 `/public/home/xdzs2026_b0154/` 下。不要重复迁移或重启已完成作业；开始新模型任务前仍须确认同机没有其他VLM。

```json
{
  "status": "completed",
  "phase": "completed",
  "workspace": "/public/home/xdzs2026_b0154/dcu_baseline_test_20261024",
  "controller_pid": 503,
  "child_pid": 1586,
  "validation": {
    "status": "complete_protocol_weights_sources_and_fixtures_verified",
    "counts": {
      "clean": 16,
      "image": 17,
      "image2": 5
    },
    "score": 65.0,
    "by_fault_mode": {
      "clean": {
        "normal": {
          "successes": 16,
          "episodes": 20
        }
      },
      "image": {
        "zero": {
          "successes": 9,
          "episodes": 10
        },
        "freeze": {
          "successes": 8,
          "episodes": 10
        }
      },
      "image2": {
        "zero": {
          "successes": 3,
          "episodes": 10
        },
        "freeze": {
          "successes": 2,
          "episodes": 10
        }
      }
    },
    "fixture_model_hashes": [
      "68a3c8b51bc529dd40b4f0c6db717af3fe9d2aa5162c22e29bde78d0d3423d5f"
    ],
    "raw_report_sha256": "f13ec53bfe1bed5cba63aafcafe9c824e3a99ae478308a8b46f07f716e2a0977",
    "normal20_target_met": false,
    "competition_score": null,
    "scope": "user_provided_test_account_internal_diagnostic",
    "comparison_limit": "Same source, weights, task and fixture positions; runtime, rendering and accelerator arithmetic can differ."
  },
  "error": null,
  "updated_at": "2026-10-24T13:52:37.916640+00:00",
  "progress": {
    "clean": {
      "episodes": 20,
      "successes": 16
    },
    "image": {
      "episodes": 20,
      "successes": 17
    },
    "image2": {
      "episodes": 20,
      "successes": 5
    }
  },
  "progress_source": "Independently verified full report; raw controller heartbeat preserved in snapshot",
  "internal_score": 65.0,
  "competition_score": null,
  "persistent_home": "/public/home/xdzs2026_b0154",
  "persistent_workspace": "/public/home/xdzs2026_b0154/dcu_workspace",
  "activation": "/public/home/xdzs2026_b0154/activate_dcu.sh",
  "post_migration_check": "completed"
}
```

先读 `PERSISTENT_HOME_AND_EVALUATION_20261024.md`、`TEST_ACCOUNT_B0154_20261024.md` 和 `B0154_DIAGNOSIS_20261024.md`。完整状态和分阶段日志见 `latest_snapshot.json`，本地原始快照目录：`D:\project\DCU\outputs\dcu_test_b0154_20261024\progress_220942_389215`。控制器progress最后一条心跳略滞后，三组各20局以完整原报告及独立复核为准。

统一评测：已找到赛题协议和LIBERO/LeRobot通用入口，当前已下载数据及镜像中未找到赛方专用runner。现有项目脚本是内部统一复测，不能称官方成绩。

后续：优先诊断和改善腕部相机故障下单主视角的抓取、定位与放置，同时补正常视觉放置及关门失败，保留完整60局对照；跨平台固定输入数值差异尚待归因。完整训练集仍未上传，正式长程训练尚未开始。比赛账号迁移仍需后续完成。
