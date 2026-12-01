import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grasp_phase_training import GraspPhaseSampler, grasp_phase_weights


class GraspPhaseTests(unittest.TestCase):
    def test_first_original_close_and_episode_boundaries(self):
        episodes = np.array([7, 12, 7, 12, 7, 12])
        frames = np.array([0, 0, 1, 1, 2, 2])
        grippers = np.array([-1., -1., 1., -1., -1., 1.])
        originals = [value.copy() for value in (episodes, frames, grippers)]
        weights, records = grasp_phase_weights(episodes, frames, grippers, window=0, multiplier=3)
        np.testing.assert_equal(weights, [1, 1, 3, 1, 1, 3])
        self.assertEqual([r["first_close_frame"] for r in records], [1, 2])
        for actual, original in zip((episodes, frames, grippers), originals):
            np.testing.assert_equal(actual, original)

    def test_noncontiguous_mapping_filter_and_resume_preserve_model_rng(self):
        kwargs = dict(dataset_from_indices=[0, 100, 200], dataset_to_indices=[2, 104, 204],
                      episode_indices_to_use=[1, 2], drop_n_last_frames=1, shuffle=True, seed=42,
                      absolute_to_relative_idx={absolute: relative for relative, absolute in
                                                enumerate([100, 101, 102, 103, 200, 201, 202, 203])},
                      frame_weights=[1, 1, 20, 1, 1, 1, 1, 1])
        sampler = GraspPhaseSampler(**kwargs)
        before = torch.get_rng_state().clone()
        a = list(sampler)
        self.assertEqual(a, list(GraspPhaseSampler(**kwargs)))
        self.assertTrue(set(a) <= {0, 1, 2, 4, 5, 6})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        sampler.load_state_dict({"epoch": 0, "start_index": 2})
        self.assertEqual(list(sampler), a[2:])
        draws = []
        for _ in range(1000):
            draws.extend(sampler)
        self.assertTrue(.72 < draws.count(2) / len(draws) < .88)

    def test_invalid_source_data_rejected(self):
        with self.assertRaises(ValueError):
            grasp_phase_weights([7, 7], [0, 0], [-1, 1])
        with self.assertRaises(ValueError):
            grasp_phase_weights([7], [0], [-1])
        with self.assertRaises(ValueError):
            grasp_phase_weights([7], [0], [1], multiplier=float("nan"))


if __name__ == "__main__":
    unittest.main()
