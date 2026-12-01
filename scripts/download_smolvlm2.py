"""Download the SmolVLM2 backbone (needed by SmolVLA) with retries."""
import os
import time

os.environ.setdefault("HF_HOME", r"D:\project\DCU\data\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download

for attempt in range(40):
    try:
        path = snapshot_download(
            repo_id="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "special_tokens_map.json", "*.py"],
            max_workers=4,
        )
        print("downloaded to:", path)
        break
    except Exception as e:
        print(f"[attempt {attempt}] {type(e).__name__}: {e} -- retry in 5s")
        time.sleep(5)
else:
    raise SystemExit("SmolVLM2 download failed")
