"""Optional gains on physical motion components after action unnormalization."""
import hashlib
import math
from pathlib import Path


class MotionGainPostprocessor:
    def __init__(self, postprocessor, translation_gain=1., rotation_gain=1.):
        if any(not math.isfinite(value) or not 0<value<=2 for value in (translation_gain,rotation_gain)):
            raise ValueError("Motion gains must be finite in(0,2]")
        self.postprocessor = postprocessor
        self.translation_gain = translation_gain
        self.rotation_gain = rotation_gain

    @property
    def configuration(self):
        return {"type":"physical_motion_gain","version":1,
                "translation_gain":self.translation_gain,"rotation_gain":self.rotation_gain,
                "gripper_unchanged":True,"applied_after_unnormalization":True,
                "implementation_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def __call__(self, action):
        physical = self.postprocessor(action)
        if physical.ndim<1 or physical.shape[-1]!=7:
            raise ValueError("Expected physical OSC_POSE action7")
        if self.translation_gain==1 and self.rotation_gain==1:
            return physical
        result = physical.clone()
        result[...,:3] *= self.translation_gain
        result[...,3:6] *= self.rotation_gain
        return result
