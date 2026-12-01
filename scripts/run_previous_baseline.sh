#!/usr/bin/env bash
set -euo pipefail
dcu_account_root="${DCU_ACCOUNT_HOME:-/public/home/xdzs2026_b0154}"
source "$dcu_account_root/activate_dcu.sh"
exec python "$dcu_account_root/dcu_workspace/scripts/run_merged_baseline_smoke.py" --home "$dcu_account_root"
