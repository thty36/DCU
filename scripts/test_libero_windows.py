"""Smoke test: create the competition LIBERO task env on native Windows with glfw rendering."""
import importlib.util
import os
import pathlib
import yaml

# --- env vars must be set before importing libero/mujoco ---
os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("HF_HOME", r"D:\project\DCU\data\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# --- pre-create ~/.libero/config.yaml (skips the interactive first-import prompt) ---
spec = importlib.util.find_spec("libero")
pkg_root = os.path.dirname(spec.origin)  # .../site-packages/libero
inner = os.path.join(pkg_root, "libero")
cfg_dir = pathlib.Path.home() / ".libero"
cfg_dir.mkdir(exist_ok=True)
cfg_file = cfg_dir / "config.yaml"
if not cfg_file.exists():
    default_cfg = {
        "benchmark_root": inner,
        "bddl_files": os.path.join(inner, "bddl_files"),
        "init_states": os.path.join(inner, "init_files"),
        "datasets": os.path.join(pkg_root, "datasets"),
        "assets": os.path.join(inner, "assets"),
    }
    with open(cfg_file, "w") as f:
        yaml.dump(default_cfg, f)
    print("wrote libero config:", cfg_file)

# --- real test ---
import numpy as np

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_10"]()
target = None
for i in range(suite.get_num_tasks()):
    task = suite.get_task(i)
    tag = "  <== competition task" if "microwave" in task.name else ""
    print(f"task {i}: {task.name}{tag}")
    if "microwave" in task.name:
        target = i

assert target is not None, "mug-in-microwave task not found in libero_10"
task = suite.get_task(target)
init_states = suite.get_task_init_states(target)
print("init states shape:", init_states.shape)

from libero.libero import get_libero_path

bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print("bddl file:", bddl_path, "| exists:", os.path.exists(bddl_path))

print("creating env (downloads assets on first run)...")
env = OffScreenRenderEnv(
    bddl_file_name=bddl_path,
    camera_heights=256,
    camera_widths=256,
)
env.reset()
env.set_init_state(init_states[0])
obs, reward, done, info = env.step(np.zeros(7))
print("obs keys:", list(obs.keys()))
for k, v in obs.items():
    if hasattr(v, "shape"):
        print(f"  {k}: {v.shape} {v.dtype}")
print("reward:", reward, "| done:", done, "| success:", env.check_success())
print("SUCCESS: LIBERO works on native Windows with glfw")
env.close()
