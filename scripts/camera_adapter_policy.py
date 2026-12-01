"""Input-only selection of already loaded clean/fault PEFT adapters.

Raw mode preserves cameras; optional zero mode replaces detected bad views only.
Robot state, actions and language are never replaced. No scenario, initial-state
ID, injected fault label or simulator success predicate is used.
Actual multi-adapter loading and full simulation must be validated separately.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn

from camera_health_policy import InitialFrameHealth
from grasp_recovery import flush_policy_actions


class CameraAdapterPolicy(nn.Module):
    def __init__(self, policy, clean_adapter="default", fault_adapter="fault",
                 clean_steps=10, fault_steps=1, fault_sha256=None,
                 min_frames=3, normalized_state_motion=0.05,
                 clean_action_steps=None, fault_action_steps=None,
                 startup="clean", fault_input_mode="raw"):
        super().__init__()
        if clean_adapter == fault_adapter or not clean_adapter or not fault_adapter:
            raise ValueError("Clean and fault adapter names must be distinct and nonempty")
        if any(type(steps) is not int or not 1 <= steps <= 100 for steps in (clean_steps, fault_steps)):
            raise ValueError("Integration steps must be integers 1..100")
        if not callable(getattr(policy, "set_adapter", None)):
            raise ValueError("A policy with loaded PEFT adapters is required")
        if startup not in ("clean", "fault") or fault_input_mode not in ("raw", "zero"):
            raise ValueError("Expected clean/fault startup and raw/zero fault inputs")
        self.policy = policy
        self.clean_adapter = clean_adapter
        self.fault_adapter = fault_adapter
        self.clean_steps = clean_steps
        self.fault_steps = fault_steps
        self.clean_action_steps = (policy.config.n_action_steps if clean_action_steps is None else clean_action_steps)
        self.fault_action_steps = (policy.config.n_action_steps if fault_action_steps is None else fault_action_steps)
        maximum = getattr(policy.config, "chunk_size", 50)
        if any(type(steps) is not int or not 1 <= steps <= maximum for steps in
               (self.clean_action_steps, self.fault_action_steps)):
            raise ValueError("Execution intervals must be integers within the prediction horizon")
        self.fault_sha256 = fault_sha256
        self.startup = startup
        self.fault_input_mode = fault_input_mode
        self.health = InitialFrameHealth(policy.config.image_features, min_frames, normalized_state_motion)
        self.active_adapter = None
        self.switch_event = None
        self.classification = None
        self.decision_event = None
        self.transformed_steps = {}

    @property
    def config(self):
        return self.policy.config

    @property
    def configuration(self):
        return {"type": "camera_health_adapter_selection", "version": 2,
                "clean_adapter": self.clean_adapter, "fault_adapter": self.fault_adapter,
                "clean_inference_steps": self.clean_steps, "fault_inference_steps": self.fault_steps,
                "clean_action_steps": self.clean_action_steps, "fault_action_steps": self.fault_action_steps,
                "fault_adapter_sha256": self.fault_sha256,
                "detector": self.health.configuration, "keep_raw_camera_inputs": self.fault_input_mode == "raw",
                "startup": self.startup, "fault_input_mode": self.fault_input_mode,
                "healthy_confirmation": "both cameras changed from their own initial frames; min_frames observations",
                "switch_once_per_episode": True, "flush_actions_on_switch": True,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def reset(self):
        initial = self.clean_adapter if self.startup == "clean" else self.fault_adapter
        self.policy.set_adapter(initial)
        self.config.num_steps = self.clean_steps if self.startup == "clean" else self.fault_steps
        self.config.n_action_steps = self.clean_action_steps if self.startup == "clean" else self.fault_action_steps
        self.policy.requires_grad_(False)
        self.policy.reset()
        self.health.reset()
        self.active_adapter = initial
        self.switch_event = None
        self.classification = None
        self.decision_event = None
        self.transformed_steps = {}

    def _switch(self, adapter, event):
        self.policy.set_adapter(adapter)
        clean = adapter == self.clean_adapter
        self.config.num_steps = self.clean_steps if clean else self.fault_steps
        self.config.n_action_steps = self.clean_action_steps if clean else self.fault_action_steps
        self.policy.requires_grad_(False)
        # Preserve the health history and RNG; discard only cached actions.
        flush_policy_actions(self.policy)
        self.active_adapter = adapter
        self.switch_event = event

    def select_action(self, batch):
        if self.active_adapter is None:
            raise RuntimeError("Reset the policy before starting an episode")
        bad = self.health.update(batch)
        event = {"control_step": self.health.observations - 1, "observed_bad_cameras": dict(bad)}
        if self.startup == "clean":
            if bad and self.active_adapter == self.clean_adapter:
                self.classification = "fault"
                self.decision_event = event
                self._switch(self.fault_adapter, event)
        elif self.classification is None:
            if bad:
                # Already on the fault head: do not discard its ongoing chunk.
                self.classification = "fault"
                self.decision_event = event
            elif (self.health.observations >= self.health.min_frames
                  and all(key in self.health.changed_from_initial for key in self.health.cameras)):
                self.classification = "healthy"
                event["reason"] = "both cameras changed from their initial frames"
                self.decision_event = event
                self._switch(self.clean_adapter, event)
        if self.active_adapter == self.fault_adapter and self.fault_input_mode == "zero" and bad:
            transformed = dict(batch)
            for key in bad:
                transformed[key] = torch.zeros_like(batch[key])
                self.transformed_steps[key] = self.transformed_steps.get(key, 0) + 1
            return self.policy.select_action(transformed)
        return self.policy.select_action(batch)

    def flush_actions(self):
        flush_policy_actions(self.policy)

    def summary(self):
        return {"active_adapter": self.active_adapter, "switch_event": self.switch_event,
                "classification": self.classification, "decision_event": self.decision_event,
                "transformed_camera_steps": dict(self.transformed_steps),
                "camera_health": self.health.summary()}
