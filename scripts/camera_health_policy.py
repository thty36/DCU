"""Input-only detection of black cameras and official initial-frame freezes.

This module never receives a scenario label, initial-state ID or simulator
predicate. Healthy inputs are forwarded untouched. Detected bad views use
SmolVLA's native image padding mask, preserving camera order and other inputs.
"""
import torch
from torch import nn


class InitialFrameHealth:
    def __init__(self, cameras, min_frames=3, normalized_state_motion=0.05):
        if type(min_frames) is not int or min_frames < 2 or normalized_state_motion <= 0:
            raise ValueError("At least two observations and a positive motion threshold are required")
        self.cameras = tuple(cameras)
        self.min_frames = min_frames
        self.motion_threshold = normalized_state_motion
        self.reset()

    @property
    def configuration(self):
        return {"type": "initial_frame_health_mask", "version": 1, "min_frames": self.min_frames,
                "normalized_state_motion": self.motion_threshold}

    def reset(self):
        self.observations = 0
        self.initial_state = None
        self.initial_images = {}
        self.changed_from_initial = set()
        self.mask_counts = {key: {"zero": 0, "initial_freeze": 0} for key in self.cameras}
        self.first_detection = {key: {} for key in self.cameras}

    def update(self, batch):
        state = batch["observation.state"]
        if state.shape[0] != 1:
            raise ValueError("Camera health currently supports one evaluation environment")
        state = state.detach().reshape(1, -1)
        self.observations += 1
        if self.initial_state is None:
            self.initial_state = state.clone()
        moved = torch.linalg.vector_norm(state - self.initial_state).item() >= self.motion_threshold
        bad = {}
        for key in self.cameras:
            if key not in batch:
                continue
            image = batch[key]
            frame = (image[:, -1] if image.ndim == 5 else image).detach()
            if key not in self.initial_images:
                self.initial_images[key] = frame.clone()
            if torch.count_nonzero(frame).item() == 0:
                reason = "zero"
            else:
                if not torch.equal(frame, self.initial_images[key]):
                    self.changed_from_initial.add(key)
                # Only the official first-frame freeze is recognized. A healthy
                # view that becomes static later (e.g. inside the microwave)
                # is not classified as an initial-frame failure.
                reason = ("initial_freeze" if key not in self.changed_from_initial
                          and self.observations >= self.min_frames and moved else None)
            if reason is not None:
                bad[key] = reason
                self.mask_counts[key][reason] += 1
                self.first_detection[key].setdefault(reason, self.observations - 1)
        return bad

    def summary(self):
        return {"observations": self.observations,
                "first_detection_control_step": {key: dict(value) for key, value in self.first_detection.items()},
                "masked_steps": {key: dict(counts) for key, counts in self.mask_counts.items()}}


class CameraHealthPolicy(nn.Module):
    def __init__(self, policy, min_frames=3, normalized_state_motion=0.05, mode="mask"):
        super().__init__()
        if mode not in ("mask", "zero"):
            raise ValueError("Camera health mode must be mask or zero")
        self.policy = policy
        self.mode = mode
        self.health = InitialFrameHealth(policy.config.image_features, min_frames, normalized_state_motion)

    @property
    def configuration(self):
        return {**self.health.configuration, "version": 2, "mode": self.mode}

    @property
    def config(self):
        return self.policy.config

    def reset(self):
        self.policy.reset()
        self.health.reset()

    def select_action(self, batch):
        bad = self.health.update(batch)
        if not bad:
            return self.policy.select_action(batch)
        masked = dict(batch)
        for key in bad:
            image = batch[key]
            if self.mode == "mask":
                masked[f"{key}_padding_mask"] = torch.zeros(image.shape[0], dtype=torch.bool, device=image.device)
            else:
                masked[key] = torch.zeros_like(image)
        return self.policy.select_action(masked)

    def flush_actions(self):
        # Replanning must retain the camera history and detection diagnostics.
        flush = getattr(self.policy, "flush_actions", None)
        if callable(flush):
            flush()
        else:
            self.policy.reset()
