"""Evaluate the candidate through the existing evaluator in a separate process."""
import sys

import camera_adapter_policy
from camera_specific_adapter_policy import CameraSpecificAdapterPolicy
import eval_libero_faults


if __name__=='__main__':
    if '--fresh-env-per-episode' not in sys.argv or '--fault-adapter-path' not in sys.argv:
        raise SystemExit('This controlled candidate requires --fresh-env-per-episode and --fault-adapter-path')
    original=camera_adapter_policy.CameraAdapterPolicy
    camera_adapter_policy.CameraAdapterPolicy=CameraSpecificAdapterPolicy
    try:eval_libero_faults.main()
    finally:camera_adapter_policy.CameraAdapterPolicy=original
