"""Small DCU math/backward check and bounded image-layout inventory."""
import json
import os
from pathlib import Path
import subprocess

result = {"uid": os.getuid(), "paths": {}}
for name in ("/root/smolvla", "/root/smolvla/venv/bin/python", "/opt/dtk", "/public/home/thty36/images_build",
             "/public/home/thty36/job_example", "/public/home/thty36/SothisAI",
             "/root/.cache/huggingface/hub/models--lerobot--smolvla_base"):
    path = Path(name)
    result["paths"][name] = {"exists": path.exists(), "directory": path.is_dir()}
    if path.is_dir():
        result["paths"][name]["entries"] = sorted(x.name for x in path.iterdir())[:45]
import torch
result["torch"] = {"version": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
                   "device_count": torch.cuda.device_count(), "available": torch.cuda.is_available()}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    result["torch"]["device"] = {"name": props.name, "total_memory": props.total_memory,
                                 "arch": getattr(props, "gcnArchName", None)}
    torch.manual_seed(42)
    x = torch.arange(16, dtype=torch.float32, device="cuda:0", requires_grad=True)
    loss = (x * x).sum()
    loss.backward()
    result["math"] = {"squared_sum": loss.item(), "expected_squared_sum": 1240,
                      "max_gradient_error": (x.grad - 2 * x.detach()).abs().max().item()}
    try:
        a = torch.ones((32, 32), device="cuda:0", dtype=torch.bfloat16)
        result["math"]["bf16_matmul_max_error"] = (a @ a - 32).abs().max().item()
    except Exception as exc:
        result["math"]["bf16_error"] = str(exc)
    torch.cuda.synchronize()
    result["torch"]["allocated_bytes"] = torch.cuda.memory_allocated(0)
try:
    proc = subprocess.run(["hy-smi"], capture_output=True, text=True, timeout=20)
    result["hy_smi"] = {"returncode": proc.returncode, "stdout": proc.stdout[:6500], "stderr": proc.stderr[:1000]}
except Exception as exc:
    result["hy_smi"] = {"error": str(exc)}
print(json.dumps(result, indent=2), flush=True)
