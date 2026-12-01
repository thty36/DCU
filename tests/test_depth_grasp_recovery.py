from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from depth_grasp_recovery import DepthGraspRecovery


def state(gap=.002):
    return np.array([0., 0., 1., 0., 0., 0., gap / 2, -gap / 2])


def action():
    return np.array([.1, -.2, .3, 0., 0., 0., 1.])


class DepthRecoveryTests(unittest.TestCase):
    def test_healthy_input_untouched_and_episode_reset_forgets_reference(self):
        recovery = DepthGraspRecovery(return_to_attempt=True)
        proposed = action()
        for _ in range(40):
            self.assertIs(recovery.filter(state(.03), proposed)[0], proposed)
        self.assertEqual(recovery.retries, 0)
        recovery.retry_reference_pose = state()[:6]
        recovery.close_remaining = 3
        recovery.reset()
        self.assertIsNone(recovery.retry_reference_pose)
        self.assertEqual(recovery.close_remaining, 0)

    def test_return_lower_then_exact_twenty_close_controls_and_flush(self):
        recovery = DepthGraspRecovery(return_to_attempt=True, close_frames=1, open_steps=1)
        current = state()
        actual, flush = recovery.filter(current, action())
        self.assertTrue(flush)
        self.assertEqual(actual[-1], -1)
        np.testing.assert_allclose(recovery.return_target, [0, 0, .98])
        current[-2:] = [.04, -.04]
        for _ in range(60):
            actual, flush = recovery.filter(current, action())
            self.assertEqual(actual[-1], -1)
            self.assertLessEqual(abs(actual[:6]).max(), .25)
            current[:3] += .05 * actual[:3]
            if flush:
                break
        else:
            self.fail("Return did not complete")
        self.assertTrue(recovery.events[0]["return_completed"])
        self.assertEqual(recovery.close_remaining, 20)
        # Initially wide fingers do not cause an early held-object declaration.
        for i in range(20):
            actual, flush = recovery.filter(current, action())
            np.testing.assert_array_equal(actual, [0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(flush, i == 19)
        self.assertEqual(recovery.forced_close_steps, 20)
        self.assertEqual(len(recovery.events[0]["forced_close_observed_gaps_m"]), 20)
        self.assertEqual(recovery.close_remaining, 0)
        proposed = action()
        self.assertIs(recovery.filter(state(.03), proposed)[0], proposed)

    def test_return_timeout_does_not_force_close(self):
        recovery = DepthGraspRecovery(return_to_attempt=True, close_frames=1, open_steps=1,
                                      max_retries=1, return_max_steps=2)
        recovery.filter(state(), action())
        stationary = state(.08)
        stationary[0] = .5
        for _ in range(2):
            recovery.filter(stationary, action())
        self.assertTrue(recovery.events[0]["return_timed_out"])
        self.assertEqual(recovery.close_remaining, 0)
        self.assertEqual(recovery.forced_close_steps, 0)


if __name__ == "__main__":
    unittest.main()
