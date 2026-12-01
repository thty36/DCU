"""Camera masking uses observations only, preserves healthy behavior and resets."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from camera_health_policy import CameraHealthPolicy

CAMERAS = ("observation.images.camera1", "observation.images.camera2")


class StubPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_features=dict.fromkeys(CAMERAS))
        self.reset_count = 0

    def reset(self): self.reset_count += 1
    def select_action(self, batch):
        self.received = batch
        return torch.zeros(1, 7)


def observation(step=0, main=0.5, wrist=0.7, motion=True):
    return {CAMERAS[0]: torch.full((1, 3, 4, 4), main), CAMERAS[1]: torch.full((1, 3, 4, 4), wrist),
            "observation.state": torch.full((1, 8), float(step) if motion else 0.0),
            "observation.language.tokens": torch.ones(1, 3, dtype=torch.long)}


class CameraHealthTests(unittest.TestCase):
    def test_black_view_masked_without_modifying_other_inputs(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base)
        batch = observation(main=0.0)
        policy.select_action(batch)
        self.assertFalse(base.received[CAMERAS[0] + "_padding_mask"].item())
        self.assertEqual(policy.health.summary()["first_detection_control_step"][CAMERAS[0]]["zero"], 0)
        self.assertNotIn(CAMERAS[1] + "_padding_mask", base.received)
        self.assertNotIn(CAMERAS[0] + "_padding_mask", batch)
        for key in batch: self.assertIs(base.received[key], batch[key])

    def test_healthy_moving_images_forward_original_batch_untouched(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base)
        for step in range(8):
            batch = observation(step, main=0.2 + step / 100, wrist=0.5 + step / 100)
            policy.select_action(batch)
            self.assertIs(base.received, batch)
        self.assertTrue(all(sum(row.values()) == 0 for row in policy.health.summary()["masked_steps"].values()))

    def test_initial_freeze_requires_persistence_and_motion(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base, min_frames=3)
        for step in range(3):
            batch = observation(step, wrist=0.5 + step / 100)
            policy.select_action(batch)
            if step < 2: self.assertIs(base.received, batch)
        self.assertFalse(base.received[CAMERAS[0] + "_padding_mask"].item())
        self.assertNotIn(CAMERAS[1] + "_padding_mask", base.received)
        # A new frame after a freeze restores that camera automatically.
        batch = observation(3, main=0.51, wrist=0.53)
        policy.select_action(batch)
        self.assertIs(base.received, batch)

    def test_static_robot_and_later_static_views_are_not_initial_freezes(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base)
        for _ in range(6):
            batch = observation(motion=False)
            policy.select_action(batch)
            self.assertIs(base.received, batch)
        policy.reset()
        policy.select_action(observation(0))
        for step in range(1, 8):
            batch = observation(step, main=0.8, wrist=0.9)
            policy.select_action(batch)
            self.assertIs(base.received, batch)

    def test_episode_reset_forgets_previous_camera_health(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base)
        policy.select_action(observation(main=0.0))
        policy.reset()
        batch = observation()
        policy.select_action(batch)
        self.assertEqual(base.reset_count, 1)
        self.assertIs(base.received, batch)
        self.assertEqual(policy.health.summary()["observations"], 1)

    def test_zero_mode_converts_detected_freeze_without_mutating_inputs(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base, mode="zero")
        for step in range(3):
            batch = observation(step, wrist=0.5 + step / 100)
            policy.select_action(batch)
        self.assertEqual(torch.count_nonzero(base.received[CAMERAS[0]]).item(), 0)
        self.assertEqual(torch.count_nonzero(batch[CAMERAS[0]]).item(), batch[CAMERAS[0]].numel())
        for key in (CAMERAS[1], "observation.state", "observation.language.tokens"):
            self.assertIs(base.received[key], batch[key])
        self.assertNotIn(CAMERAS[0] + "_padding_mask", base.received)
        self.assertEqual(policy.health.summary()["first_detection_control_step"][CAMERAS[0]]["initial_freeze"], 2)

    def test_replanning_keeps_camera_history(self):
        base = StubPolicy()
        policy = CameraHealthPolicy(base)
        policy.select_action(observation(0))
        policy.select_action(observation(1, wrist=0.71))
        policy.flush_actions()
        self.assertEqual(base.reset_count, 1)
        self.assertEqual(policy.health.observations, 2)
        policy.select_action(observation(2, wrist=0.72))
        self.assertEqual(policy.health.summary()["first_detection_control_step"][CAMERAS[0]]["initial_freeze"], 2)


if __name__ == "__main__":
    unittest.main()
