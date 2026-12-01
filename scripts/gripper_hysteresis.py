"""Debounce the sign-controlled Panda gripper after physical unnormalization."""
import math

import numpy as np


class GripperHysteresis:
    def __init__(self, close_threshold=0.25, open_threshold=-0.1):
        if (not all(math.isfinite(value) for value in (close_threshold, open_threshold))
                or not -1 <= open_threshold <= 0 <= close_threshold <= 1
                or open_threshold >= close_threshold):
            raise ValueError("Expected -1 <= open <= 0 <= close <= 1 and a nonempty deadband")
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.reset()

    @property
    def configuration(self):
        return {"type": "physical_gripper_hysteresis", "version": 1,
                "close_threshold": self.close_threshold, "open_threshold": self.open_threshold,
                "initial_command": -1}

    def reset(self):
        self.command = -1
        self.observations = 0
        self.filtered_proposals = 0
        self.external_synchronizations = 0

    def filter(self, action):
        proposed = np.asarray(action)
        if proposed.shape != (7,) or proposed.dtype.kind != "f" or not np.isfinite(proposed).all():
            raise ValueError("Expected a finite floating physical action7")
        self.observations += 1
        value = float(proposed[-1])
        if value >= self.close_threshold:
            self.command = 1
        elif value <= self.open_threshold:
            self.command = -1
        if np.sign(value) == self.command:
            return proposed
        physical = proposed.copy()
        physical[-1] = self.command
        self.filtered_proposals += 1
        return physical

    def synchronize(self, actual_action):
        command = int(np.sign(actual_action[-1]))
        if command and command != self.command:
            self.command = command
            self.external_synchronizations += 1

    def summary(self):
        return {"observations": self.observations, "filtered_proposals": self.filtered_proposals,
                "external_synchronizations": self.external_synchronizations,
                "last_command": self.command}
