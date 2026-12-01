import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from camera_adapter_policy import CameraAdapterPolicy

CAMERAS = ("observation.images.camera1", "observation.images.camera2")


class AdapterStub(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_features=dict.fromkeys(CAMERAS), num_steps=10,
                                      n_action_steps=5, chunk_size=10)
        self.adapter_events = []
        self.flushed = 0
        self.resets = 0

    def set_adapter(self, name):
        self.active = name
        self.adapter_events.append(name)

    def reset(self):
        self.resets += 1

    def flush_actions(self):
        self.flushed += 1

    def select_action(self, batch):
        self.received = batch
        return torch.full((1, 7), 1.0 if self.active == "fault" else -1.0)


def observation(step, main=None, wrist=None):
    return {CAMERAS[0]: torch.full((1, 3, 4, 4), .5 + step / 100 if main is None else main),
            CAMERAS[1]: torch.full((1, 3, 4, 4), .7 + step / 100 if wrist is None else wrist),
            "observation.state": torch.full((1, 8), float(step)),
            "language": "original instruction"}


class CameraAdapterTests(unittest.TestCase):
    def test_healthy_observations_and_outputs_are_unchanged(self):
        base = AdapterStub()
        policy = CameraAdapterPolicy(base)
        policy.reset()
        for step in range(30):
            batch = observation(step)
            self.assertTrue(torch.equal(policy.select_action(batch), torch.full((1, 7), -1.0)))
            self.assertIs(base.received, batch)
        self.assertEqual(base.adapter_events, ["default"])
        self.assertEqual(base.flushed, 0)
        self.assertIsNone(policy.switch_event)
        self.assertEqual(policy.config.num_steps, 10)
        self.assertEqual(policy.config.n_action_steps, 5)

    def test_black_switches_immediately_preserves_raw_inputs_and_rng(self):
        base = AdapterStub()
        policy = CameraAdapterPolicy(base, fault_action_steps=10)
        policy.reset()
        batch = observation(0, main=0.)
        before = torch.get_rng_state().clone()
        self.assertEqual(policy.select_action(batch)[0, 0].item(), 1)
        self.assertIs(base.received, batch)
        self.assertEqual(policy.switch_event["control_step"], 0)
        self.assertEqual(base.flushed, 1)
        self.assertEqual(policy.config.num_steps, 1)
        self.assertEqual(policy.config.n_action_steps, 10)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for step in range(1, 5):
            policy.select_action(observation(step, main=0.))
        self.assertEqual(base.adapter_events, ["default", "fault"])
        self.assertEqual(base.flushed, 1)

    def test_freeze_switches_after_persistence_and_reset_restores_clean(self):
        base = AdapterStub()
        policy = CameraAdapterPolicy(base, fault_action_steps=10)
        policy.reset()
        for step in range(3):
            batch = observation(step, wrist=.7)
            actual = policy.select_action(batch)
            self.assertIs(base.received, batch)
            self.assertEqual(actual[0, 0].item(), -1 if step < 2 else 1)
        self.assertEqual(policy.switch_event["control_step"], 2)
        policy.flush_actions()
        self.assertEqual(policy.health.observations, 3)
        self.assertEqual(policy.active_adapter, "fault")
        # A later changed image does not cause adapter oscillation.
        policy.select_action(observation(3))
        self.assertEqual(policy.active_adapter, "fault")
        policy.reset()
        self.assertEqual(policy.config.num_steps, 10)
        self.assertEqual(policy.config.n_action_steps, 5)
        self.assertIsNone(policy.switch_event)
        self.assertEqual(policy.health.observations, 0)
        self.assertEqual(policy.select_action(observation(0))[0, 0].item(), -1)

    def test_fault_startup_waits_for_both_views_to_change_before_switching(self):
        base = AdapterStub()
        policy = CameraAdapterPolicy(base, startup="fault", fault_action_steps=10)
        policy.reset()
        before = torch.get_rng_state().clone()
        for step in range(4):
            batch = observation(step)
            actual = policy.select_action(batch)
            self.assertEqual(actual[0, 0].item(), 1 if step < 2 else -1)
            self.assertIs(base.received, batch)
        self.assertEqual(policy.classification, "healthy")
        self.assertEqual(policy.switch_event["control_step"], 2)
        self.assertEqual(base.adapter_events, ["fault", "default"])
        self.assertEqual(base.flushed, 1)
        self.assertEqual(policy.config.num_steps, 10)
        self.assertEqual(policy.config.n_action_steps, 5)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_fault_startup_preserves_native_fault_head_and_chunk_on_black_or_freeze(self):
        for pixel in (0., .7):
            base = AdapterStub()
            policy = CameraAdapterPolicy(base, startup="fault", fault_action_steps=10)
            policy.reset()
            for step in range(8):
                batch = observation(step, wrist=pixel)
                self.assertEqual(policy.select_action(batch)[0, 0].item(), 1)
                self.assertIs(base.received, batch)
            self.assertEqual(policy.classification, "fault")
            self.assertEqual(base.adapter_events, ["fault"])
            self.assertEqual(base.flushed, 0)
            self.assertIsNone(policy.switch_event)
            self.assertEqual(policy.config.num_steps, 1)

    def test_zero_mode_changes_only_the_detected_view_without_mutating_inputs(self):
        base = AdapterStub()
        policy = CameraAdapterPolicy(base, fault_input_mode="zero")
        policy.reset()
        for step in range(3):
            batch = observation(step, main=.5)
            policy.select_action(batch)
            self.assertTrue(torch.equal(batch[CAMERAS[0]], torch.full((1, 3, 4, 4), .5)))
        self.assertTrue(torch.equal(base.received[CAMERAS[0]], torch.zeros((1, 3, 4, 4))))
        self.assertIs(base.received[CAMERAS[1]], batch[CAMERAS[1]])
        self.assertIs(base.received["observation.state"], batch["observation.state"])
        self.assertEqual(policy.transformed_steps, {CAMERAS[0]: 1})


if __name__ == "__main__":
    unittest.main()
