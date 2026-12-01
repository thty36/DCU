"""Bounded empty-grasp recovery using robot proprioception and proposed actions.

This module receives neither task success nor scene/initial-state identifiers.
All returned actions are physical OSC_POSE actions. Opening pauses motion;
afterwards the VLA replans from the actual observation. No state is fabricated.
"""
import math

import numpy as np


def rotation_matrix(rotvec):
    vector = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


def rotation_error(desired, current):
    """World-frame SO(3) logarithm, including the near-pi case."""
    relative = desired @ current.T
    angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    skew_vector = np.array([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                            relative[1, 0] - relative[0, 1]])
    if angle < 1e-7:
        return skew_vector / 2
    if math.pi - angle < 1e-5:
        _, eigenvectors = np.linalg.eigh((relative + relative.T) / 2)
        axis = eigenvectors[:, -1]
        if np.linalg.norm(skew_vector) > 1e-8:
            axis *= 1 if np.dot(axis, skew_vector) >= 0 else -1
        elif axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        return angle * axis
    return angle * skew_vector / (2 * math.sin(angle))


def flush_policy_actions(policy):
    """Discard predicted actions while allowing wrappers to retain sensor history."""
    flush = getattr(policy, "flush_actions", None)
    if callable(flush):
        flush()
    else:
        policy.reset()


class EmptyGraspRecovery:
    def __init__(self, finger_gap=0.01, close_frames=8, open_steps=10, max_retries=3,
                 return_to_attempt=False, return_max_steps=60, return_clearance=0.02,
                 retry_num_inference_steps=None):
        if not math.isfinite(finger_gap) or not 0 < finger_gap < 0.08:
            raise ValueError("finger_gap must be finite and between zero and open gripper width")
        if any(type(value) is not int or value < 1 for value in (close_frames, open_steps, max_retries)):
            raise ValueError("Recovery counters must be positive integers")
        self.finger_gap = finger_gap
        self.close_frames = close_frames
        self.open_steps = open_steps
        self.max_retries = max_retries
        if type(return_max_steps) is not int or return_max_steps < 1 or not 0 <= return_clearance <= 0.1:
            raise ValueError("Invalid return budget or clearance")
        self.return_to_attempt = return_to_attempt
        self.return_max_steps = return_max_steps
        self.return_clearance = return_clearance
        if retry_num_inference_steps is not None and (
                type(retry_num_inference_steps) is not int or not 1 <= retry_num_inference_steps <= 100):
            raise ValueError("Retry integration steps must be 1..100 or None")
        self.retry_num_inference_steps = retry_num_inference_steps
        self.reset()

    @property
    def configuration(self):
        config = {"type": "empty_grasp_open_replan", "version": 1,
                "finger_gap_m": self.finger_gap, "consecutive_close_commands": self.close_frames,
                "open_control_steps": self.open_steps, "max_retries": self.max_retries}
        if self.return_to_attempt:
            config.update(type="empty_grasp_return_replan", version=2, return_max_steps=self.return_max_steps,
                          return_clearance_m=self.return_clearance, translation_scale_m=0.05,
                          rotation_scale_rad=0.5, action_limit=0.25,
                          position_tolerance_m=0.004, rotation_tolerance_rad=0.06)
        if self.retry_num_inference_steps is not None:
            config.update(version=3, retry_num_inference_steps=self.retry_num_inference_steps)
        return config

    def reset(self):
        self.observations = 0
        self.close_run = 0
        self.open_remaining = 0
        self.retries = 0
        self.overridden_steps = 0
        self.events = []
        self.attempt_pose = None
        self.open_run = 0
        self.returning = False
        self.return_remaining = 0
        self.returned_steps = 0
        self.last_mode = "policy"

    def _open_action(self, action):
        physical = np.zeros_like(action)
        physical[-1] = -1.0
        self.overridden_steps += 1
        self.last_mode = "opening"
        return physical

    def _start_return(self, state):
        self.returning = True
        self.return_remaining = self.return_max_steps
        self.return_phase = "lift"
        self.lift_origin = state[:3].copy()
        self.lift_origin[2] = max(state[2], self.return_target[2]) + self.return_clearance
        self.lift_rotation = rotation_matrix(state[3:6])

    def _return_action(self, state, proposed):
        self.return_remaining -= 1
        self.returned_steps += 1
        self.overridden_steps += 1
        current_rotation = rotation_matrix(state[3:6])
        done = False
        for _ in range(3):
            if self.return_phase == "lift":
                target = self.lift_origin
                desired_rotation = self.lift_rotation
            elif self.return_phase == "travel":
                target = self.return_target.copy()
                target[2] = self.lift_origin[2]
                desired_rotation = self.target_rotation
            else:
                target = self.return_target
                desired_rotation = self.target_rotation
            delta = target - state[:3]
            angular_delta = rotation_error(desired_rotation, current_rotation)
            if np.linalg.norm(delta) > 0.004 or np.linalg.norm(angular_delta) > 0.06:
                break
            if self.return_phase == "descend":
                done = True
                break
            self.return_phase = "travel" if self.return_phase == "lift" else "descend"
        physical = np.zeros_like(proposed)
        if not done:
            physical[:3] = np.clip(delta / 0.05, -0.25, 0.25)
            physical[3:6] = np.clip(angular_delta / 0.5, -0.25, 0.25)
        physical[-1] = -1
        self.last_mode = f"return_{self.return_phase}"
        exhausted = self.return_remaining == 0
        if done or exhausted:
            self.returning = False
            self.attempt_pose = None
            self.close_run = 0
            self.open_run = 0
            self.events[-1].update(return_completed=done, return_timed_out=exhausted and not done,
                                   return_end_control_step=self.observations - 1,
                                   end_phase=self.return_phase,
                                   final_position_error_m=float(np.linalg.norm(self.return_target - state[:3])),
                                   final_rotation_error_rad=float(np.linalg.norm(rotation_error(self.target_rotation, current_rotation))))
        return physical, done or exhausted

    def filter(self, state, action):
        state = np.asarray(state)
        proposed = np.asarray(action)
        if state.shape != (8,) or proposed.shape != (7,) or proposed.dtype.kind != "f":
            raise ValueError("Expected state8 and a floating physical action7")
        if not np.isfinite(state).all() or not np.isfinite(proposed).all():
            raise ValueError("State and action must be finite")
        step = self.observations
        self.observations += 1
        self.last_mode = "policy"
        if self.open_remaining:
            self.open_remaining -= 1
            if self.open_remaining == 0 and self.return_to_attempt:
                self._start_return(state)
            return self._open_action(proposed), self.open_remaining == 0 and not self.return_to_attempt
        if self.returning:
            return self._return_action(state, proposed)
        if proposed[-1] > 0:
            if self.attempt_pose is None:
                self.attempt_pose = state[:6].copy()
            self.open_run = 0
        else:
            self.open_run += 1
            if self.open_run >= self.open_steps:
                self.attempt_pose = None
        self.close_run = self.close_run + 1 if proposed[-1] > 0 else 0
        gap = float(abs(state[-2] - state[-1]))
        if (self.close_run >= self.close_frames and gap < self.finger_gap
                and self.retries < self.max_retries):
            self.retries += 1
            self.events.append({"control_step": step, "retry": self.retries,
                                "finger_gap_m": gap, "consecutive_close_commands": self.close_run})
            self.close_run = 0
            self.open_remaining = self.open_steps - 1
            if self.return_to_attempt:
                pose = self.attempt_pose if self.attempt_pose is not None else state[:6]
                self.return_target = pose[:3].copy()
                self.return_target[2] += self.return_clearance
                self.target_rotation = rotation_matrix(pose[3:6])
                self.events[-1].update(observed_pregrasp_pose=pose.tolist(),
                                       return_target_position=self.return_target.tolist())
                if self.open_remaining == 0:
                    self._start_return(state)
            # Flush once immediately and again after opening so that no stale
            # transport actions execute before a fresh visual observation.
            return self._open_action(proposed), True
        return proposed, False

    def summary(self):
        result = {"observations": self.observations, "retries": self.retries,
                "overridden_control_steps": self.overridden_steps,
                "events": [dict(event) for event in self.events]}
        if self.return_to_attempt:
            result.update(return_control_steps=self.returned_steps, return_active=self.returning)
        return result
