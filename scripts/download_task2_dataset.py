"""Download only the episodes of lerobot/libero task_index=2 (competition task)."""
import os

os.environ.setdefault("HF_HOME", r"D:\project\DCU\data\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from lerobot.datasets import LeRobotDataset

episodes = [int(x) for x in open(r"D:\project\DCU\data\meta\episodes_task2.txt").read().split(",")]
print(f"episodes to fetch ({len(episodes)}):", episodes)

ds = LeRobotDataset(
    "lerobot/libero",
    episodes=episodes,
    video_backend="pyav",
)
print("dataset length (frames):", len(ds))
print("features:", {k: getattr(v, "shape", None) for k, v in ds.features.items()})

item = ds[0]
print("\n--- first frame ---")
for k, v in item.items():
    if hasattr(v, "shape"):
        print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    else:
        print(f"  {k}: {v}")
