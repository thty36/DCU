#!/bin/bash
# Clean LoRA smoke test. Use --output-dir to preserve an existing experiment.
set -e
cd "$(dirname "$0")/.."
export HF_HOME="D:/project/DCU/data/hf"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1

.venv/Scripts/python.exe scripts/train_fault_lora.py \
  --output-dir outputs/smoke_lora --steps 30 --batch-size 4 \
  --num-workers 2 --fault-probability 0 --lora-r 32 "$@"
