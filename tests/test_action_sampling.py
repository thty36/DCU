"""Check sampling noise, averaging and queue/reset semantics with a tiny policy."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from action_sampling_policy import ActionSamplingPolicy


class StubPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(chunk_size=4, max_action_dim=8, n_action_steps=2)
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, batch, noise=None):
        self.calls.append((batch, noise))
        return torch.full((1, 4, 7), float(len(self.calls)))


class ActionSamplingTests(unittest.TestCase):
    def test_zero_noise_queue_and_reset(self):
        base = StubPolicy()
        policy = ActionSamplingPolicy(base, mode="zero")
        batch = {"observation.state": torch.ones(1, 8)}
        torch.manual_seed(42)
        before = torch.random.get_rng_state().clone()
        for _ in range(2):
            self.assertTrue(torch.equal(policy.select_action(batch), torch.ones(1, 7)))
        self.assertEqual(len(base.calls), 1)
        received, noise = base.calls[0]
        self.assertIs(received, batch)
        self.assertEqual(tuple(noise.shape), (1, 4, 8))
        self.assertEqual(torch.count_nonzero(noise).item(), 0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        policy.select_action(batch)
        self.assertEqual(len(base.calls), 2)
        policy.reset()
        self.assertEqual((base.resets, policy.chunk_predictions, len(policy.actions)), (1, 0, 0))
        policy.select_action(batch)
        self.assertEqual(len(base.calls), 3)

    def test_mean_uses_same_observations_and_averages_predictions(self):
        base = StubPolicy()
        policy = ActionSamplingPolicy(base, mode="mean", samples=4)
        batch = {"observation.state": torch.ones(1, 8)}
        first = policy.select_action(batch)
        self.assertTrue(torch.equal(first, torch.full((1, 7), 2.5)))
        self.assertTrue(torch.equal(policy.select_action(batch), first))
        self.assertEqual(len(base.calls), 4)
        for received, noise in base.calls:
            self.assertIs(received, batch)
            self.assertIsNone(noise)

    def test_invalid_configuration_rejected(self):
        for mode, count in (("unknown", 4), ("mean", 0), ("mean", True)):
            with self.assertRaises(ValueError):
                ActionSamplingPolicy(StubPolicy(), mode, count)

    def test_replanning_discards_queued_actions_without_resetting_diagnostics(self):
        base = StubPolicy()
        policy = ActionSamplingPolicy(base)
        batch = {"observation.state": torch.ones(1, 8)}
        policy.select_action(batch)
        policy.flush_actions()
        self.assertEqual((base.resets, policy.chunk_predictions, len(policy.actions)), (1, 1, 0))
        self.assertTrue(torch.equal(policy.select_action(batch), torch.full((1, 7), 2.0)))


if __name__ == "__main__":
    unittest.main()
