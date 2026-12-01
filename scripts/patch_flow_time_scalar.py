"""Avoid a CPU-to-device scalar copy in LeRobot's Euler loop; preserve all values."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = "torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)"
NEW = "torch.full((), time, dtype=torch.float32, device=device).expand(bsize)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    target = ROOT / ".venv/Lib/site-packages/lerobot/policies/common/flow_matching.py"
    source = target.read_text(encoding="utf-8")
    if args.output_dir.exists():
        parser.error("Use a fresh output directory to preserve the original source")
    if source.count(OLD) != 1 or NEW in source:
        parser.error("Expected exactly one original time-scalar creation; inspect this LeRobot version")
    args.output_dir.mkdir(parents=True)
    original = target.read_bytes()
    (args.output_dir / "original_flow_matching.py").write_bytes(original)
    target.write_text(source.replace(OLD, NEW, 1), encoding="utf-8")
    patched = target.read_bytes()
    (args.output_dir / "patched_flow_matching.py").write_bytes(patched)
    report = {"status": "patched_pending_cuda_equivalence", "at": datetime.now(timezone.utc).isoformat(),
              "target": str(target), "old_expression": OLD, "new_expression": NEW,
              "original_sha256": hashlib.sha256(original).hexdigest(),
              "patched_sha256": hashlib.sha256(patched).hexdigest(),
              "note": "Only scalar construction changes. No RNG, loop count, time formula, model weights or labels changed. CUDA equivalence and full-task evaluation remain required."}
    (args.output_dir / "patch.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
