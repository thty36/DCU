#!/bin/bash
# Fault-augmented LoRA in the local Windows/CUDA environment.
# Target DCU/LeRobot 0.4.4 compatibility must be verified separately.
set -e
cd "$(dirname "$0")/.."
export HF_HOME="D:/project/DCU/data/hf"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1

.venv/Scripts/python.exe scripts/train_fault_lora.py \
  --output-dir outputs/libero_task2_lora --steps 20000 --batch-size 4 \
  --num-workers 2 --fault-probability 0.5 --lora-r 64 "$@"
