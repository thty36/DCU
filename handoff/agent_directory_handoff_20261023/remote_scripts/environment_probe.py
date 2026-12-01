"""Read-only remote environment inventory. Does not load a model or install packages."""
import glob
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys

packages = {}
for name in ("torch", "lerobot", "peft", "transformers", "mujoco", "robosuite", "hf-libero", "accelerate"):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None
devices = ["/dev/kfd"] + glob.glob("/dev/dri/renderD*")
result = {
    "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
    "cwd": os.getcwd(), "hostname": platform.node(),
    "packages": packages,
    "devices": {name: {"exists": os.path.exists(name), "readable": os.access(name, os.R_OK),
                        "writable": os.access(name, os.W_OK)} for name in devices},
    "commands": {name: shutil.which(name) for name in (
        "hy-smi", "rocm-smi", "rocminfo", "docker", "apptainer", "singularity", "srun", "sbatch", "sinfo", "squeue")},
    "allocation": {name: os.environ.get(name) for name in (
        "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")},
    "os_release": Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else None,
}
print(json.dumps(result, indent=2), flush=True)
