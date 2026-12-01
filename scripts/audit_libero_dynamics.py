"""Replay recorded controls to audit early free-space robot dynamics, not task SR."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.libero import LiberoEnv
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.env_processor import LiberoProcessorStep
from libero.libero import benchmark
from eval_libero_faults import _batchify_robot_state


def main():
    dataset = LeRobotDataset("lerobot/libero", root=ROOT / "data/libero_local",
                            episodes=[2], video_backend="pyav")
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    env = LiberoEnv(task_suite=suite, task_id=9, task_suite_name="libero_10", episode_length=500,
                    obs_type="pixels_agent_pos", init_states=True, control_mode="relative")
    step = LiberoProcessorStep()
    trace = []
    try:
        env.init_state_id = 0
        obs, _ = env.reset(seed=42)
        for i in range(60):
            sample = dataset[i]
            batch = preprocess_observation(obs)
            _batchify_robot_state(batch)
            actual = step.observation(batch)["observation.state"][0].numpy()
            expert = sample["observation.state"].numpy()
            trace.append({"frame": i, "position_error_m": float(np.linalg.norm(actual[:3] - expert[:3])),
                          "orientation_axis_angle_error": float(np.linalg.norm(actual[3:6] - expert[3:6])),
                          "actual": actual.tolist(), "expert": expert.tolist()})
            obs, _, _, _, _ = env.step(sample["action"].numpy())
    finally:
        env.close()
    report = {"note": "Recorded episode 2 controls in init state 0; object placements need not match. "
                       "Only early free-space robot motion audits timing/action convention. This is not policy evaluation.",
              "trace": trace}
    out = ROOT / "outputs/policy_diagnosis_20261022/dynamics_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({"position_errors_m": {i: trace[i]["position_error_m"] for i in (0, 1, 5, 10, 20, 40, 59)}}, flush=True)


if __name__ == "__main__":
    main()
