"""Experimental bounded regrasp below a previously observed failed attempt.

Only proprioception and proposed physical actions are used. The caller still
executes exactly one environment step per returned action, including holds.
"""
import hashlib
import math
from pathlib import Path

import numpy as np

from grasp_recovery import EmptyGraspRecovery, rotation_matrix


class DepthGraspRecovery(EmptyGraspRecovery):
    def __init__(self, *args, depth_offset=-0.02, hold_close_steps=20, entry_sha256=None, **kwargs):
        if not math.isfinite(depth_offset) or not -.04 <= depth_offset < 0:
            raise ValueError("Depth offset must be finite and between -4cm and zero")
        if type(hold_close_steps) is not int or not 1 <= hold_close_steps <= 40:
            raise ValueError("Close hold must be 1..40 control steps")
        if not kwargs.get("return_to_attempt", False):
            raise ValueError("Depth regrasp requires return_to_attempt")
        self.depth_offset = depth_offset
        self.hold_close_steps = hold_close_steps
        self.entry_sha256 = entry_sha256
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.retry_reference_pose = None
        self.close_remaining = 0
        self.forced_close_steps = 0

    @property
    def configuration(self):
        return {**super().configuration, "type": "empty_grasp_depth_return_close", "version": 1,
                "depth_offset_m": self.depth_offset, "hold_close_control_steps": self.hold_close_steps,
                "fixed_observed_reference_per_episode": True, "close_after_return_timeout": False,
                "entry_sha256": self.entry_sha256,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def filter(self, state, action):
        state, proposed = np.asarray(state), np.asarray(action)
        if (state.shape != (8,) or proposed.shape != (7,) or proposed.dtype.kind != "f"
                or not np.isfinite(state).all() or not np.isfinite(proposed).all()):
            raise ValueError("Expected finite state8 and floating physical action7")
        if self.close_remaining:
            self.observations += 1
            self.overridden_steps += 1
            self.forced_close_steps += 1
            self.close_remaining -= 1
            self.last_mode = "depth_hold_close"
            self.events[-1]["forced_close_observed_gaps_m"].append(float(abs(state[-2] - state[-1])))
            actual = np.zeros_like(proposed)
            actual[-1] = 1
            done = self.close_remaining == 0
            if done:
                self.events[-1]["forced_close_end_control_step"] = self.observations - 1
                self.close_run = self.open_run = 0
                self.attempt_pose = None
            return actual, done
        retries_before, was_returning = self.retries, self.returning
        actual, flush = super().filter(state, proposed)
        if self.retries > retries_before:
            event = self.events[-1]
            if self.retry_reference_pose is None:
                self.retry_reference_pose = np.array(event["observed_pregrasp_pose"], dtype=np.float64)
            self.return_target = self.retry_reference_pose[:3].copy()
            self.return_target[2] += self.depth_offset
            self.target_rotation = rotation_matrix(self.retry_reference_pose[3:6])
            event.update(depth_reference_observed_pose=self.retry_reference_pose.tolist(),
                         return_target_position=self.return_target.tolist(),
                         forced_close_observed_gaps_m=[])
            if self.returning:  # open_steps=1 may already have started the return.
                self._start_return(state)
        if was_returning and not self.returning and self.events[-1]["return_completed"]:
            self.close_remaining = self.hold_close_steps
        return actual, flush

    def summary(self):
        return {**super().summary(), "forced_close_control_steps": self.forced_close_steps,
                "forced_close_active": self.close_remaining > 0}
