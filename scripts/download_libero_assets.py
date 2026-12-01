"""Download LIBERO assets (3D models/scenes) into the hf-libero package directory."""
import importlib.util
import os

os.environ.setdefault("HF_HOME", r"D:\project\DCU\data\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

spec = importlib.util.find_spec("libero")
pkg_dir = os.path.join(os.path.dirname(spec.origin), "libero")
assets_dir = os.path.join(pkg_dir, "assets")
print("target assets dir:", assets_dir)

from huggingface_hub import snapshot_download

path = None
for attempt in range(30):
    try:
        path = snapshot_download(
            repo_id="lerobot/libero-assets",
            repo_type="dataset",
            local_dir=assets_dir,
            max_workers=4,
        )
        break
    except Exception as e:
        print(f"[attempt {attempt}] {type(e).__name__}: {e} -- retrying in 5s")
        import time

        time.sleep(5)
if path is None:
    raise SystemExit("assets download failed after 30 attempts")
print("downloaded to:", path)

need = ["articulated_objects", "stable_scanned_objects", "turbosquid_objects", "stable_hope_objects", "scenes"]
for d in need:
    full = os.path.join(assets_dir, d)
    n = sum(len(fs) for _, _, fs in os.walk(full)) if os.path.isdir(full) else 0
    print(f"  {d}: {'OK' if os.path.isdir(full) else 'MISSING'} ({n} files)")
