"""Report the Python, PyTorch and device environment inside the DCU container."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    package_names = (
        "torch", "torchvision", "torch_dtu", "lerobot", "transformers",
        "peft", "mujoco", "robosuite", "libero", "hf-libero",
    )
    packages = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python": sys.version,
        "executable": sys.executable,
        "working_directory": str(Path.cwd()),
        "packages": packages,
        "device_paths": {
            name: Path(name).exists()
            for name in ("/dev/kfd", "/dev/dri", "/dev/dxg")
        },
        "project_paths": {
            name: Path(name).exists()
            for name in ("README.md", "scripts", "models/smolvla_base")
        },
    }
    dataset_root = Path(os.environ.get("DCU_DATASET_ROOT", "data/libero_local"))
    report["dataset"] = {"root": str(dataset_root), "metadata_readable": False}
    try:
        metadata = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
        report["dataset"].update(
            metadata_readable=True,
            total_episodes=metadata.get("total_episodes"),
            total_frames=metadata.get("total_frames"),
        )
    except (OSError, ValueError) as error:
        report["dataset"]["error"] = f"{type(error).__name__}: {error}"
    try:
        import torch

        available = torch.cuda.is_available()
        report["torch"] = {
            "version": torch.__version__,
            "hip_version": torch.version.hip,
            "cuda_version": torch.version.cuda,
            "accelerator_available": available,
            "device_count": torch.cuda.device_count(),
            "cpu_matmul_sum": float((torch.ones(2, 2) @ torch.ones(2, 2)).sum()),
            "device_names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ] if available else [],
        }
    except Exception as error:
        report["torch_error"] = f"{type(error).__name__}: {error}"

    result = json.dumps(report, indent=2, ensure_ascii=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    invalid_dataset = bool(os.environ.get("DCU_DATASET_ROOT")) and not report["dataset"]["metadata_readable"]
    return 1 if "torch_error" in report or invalid_dataset or not all(report["project_paths"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
