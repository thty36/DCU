"""Proprioception-only recovery is bounded and leaves healthy actions untouched."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grasp_recovery import EmptyGraspRecovery, flush_policy_actions, rotation_matrix, rotation_error


def state(gap):
    return np.array([0, 0, 1, 3.2, 0, 0, gap / 2, -gap / 2], dtype=np.float32)


def action(gripper=1.0):
    return np.array([0.1, -0.2, 0.3, 0.01, -0.02, 0.03, gripper], dtype=np.float32)


class GraspRecoveryTests(unittest.TestCase):
    def test_healthy_grasp_forwards_same_action_and_does_not_mutate_state(self):
        recovery = EmptyGraspRecovery()
        observed = state(0.02)
        before = observed.copy()
        proposed = action()
        for _ in range(100):
            actual, flush = recovery.filter(observed, proposed)
            self.assertIs(actual, proposed)
            self.assertFalse(flush)
        np.testing.assert_array_equal(observed, before)
        self.assertEqual(recovery.summary()["retries"], 0)

    def test_waits_for_persistent_closure_then_opens_exact_duration(self):
        recovery = EmptyGraspRecovery()
        proposed = action()
        before = proposed.copy()
        for _ in range(7):
            self.assertIs(recovery.filter(state(0.002), proposed)[0], proposed)
        actual, flush = recovery.filter(state(0.002), proposed)
        self.assertTrue(flush)
        np.testing.assert_array_equal(actual, [0, 0, 0, 0, 0, 0, -1])
        for index in range(9):
            actual, flush = recovery.filter(state(0.08), proposed)
            np.testing.assert_array_equal(actual, [0, 0, 0, 0, 0, 0, -1])
            self.assertEqual(flush, index == 8)
        self.assertIs(recovery.filter(state(0.08), proposed)[0], proposed)
        np.testing.assert_array_equal(proposed, before)
        self.assertEqual(recovery.summary()["overridden_control_steps"], 10)
        self.assertEqual(recovery.summary()["events"][0]["control_step"], 7)

    def test_negative_command_breaks_persistence(self):
        recovery = EmptyGraspRecovery()
        for _ in range(7):
            recovery.filter(state(0.002), action())
        recovery.filter(state(0.002), action(-1))
        for _ in range(7):
            self.assertFalse(recovery.filter(state(0.002), action())[1])
        self.assertTrue(recovery.filter(state(0.002), action())[1])

    def test_retries_are_bounded_and_reset_forgets_episode(self):
        recovery = EmptyGraspRecovery(max_retries=2, open_steps=2)
        proposed = action()
        for _ in range(2):
            for _ in range(8):
                recovery.filter(state(0.002), proposed)
            recovery.filter(state(0.08), proposed)
        for _ in range(30):
            actual, flush = recovery.filter(state(0.002), proposed)
            self.assertIs(actual, proposed)
            self.assertFalse(flush)
        self.assertEqual(recovery.summary()["retries"], 2)
        self.assertEqual(recovery.summary()["overridden_control_steps"], 4)
        recovery.reset()
        self.assertEqual(recovery.summary(), {"observations": 0, "retries": 0,
                                             "overridden_control_steps": 0, "events": []})

    def test_flush_prefers_wrapper_method_over_episode_reset(self):
        class Wrapper:
            def __init__(self): self.flushed = 0
            def flush_actions(self): self.flushed += 1
            def reset(self): raise AssertionError("Do not clear sensor history")
        policy = Wrapper()
        flush_policy_actions(policy)
        self.assertEqual(policy.flushed, 1)
        class Base:
            def __init__(self): self.resets = 0
            def reset(self): self.resets += 1
        base = Base()
        flush_policy_actions(base)
        self.assertEqual(base.resets, 1)

    def test_invalid_configuration_and_inputs_rejected(self):
        for kwargs in ({"finger_gap": float("nan")}, {"finger_gap": 0.08}, {"max_retries": 0}, {"close_frames": True}):
            with self.assertRaises(ValueError):
                EmptyGraspRecovery(**kwargs)
        recovery = EmptyGraspRecovery()
        for observed, proposed in ((state(0.02)[:7], action()), (state(0.02), np.ones(7, dtype=np.uint8)),
                                   (state(float("nan")), action())):
            with self.assertRaises(ValueError):
                recovery.filter(observed, proposed)

    def test_so3_handles_large_rotation_vectors_and_near_pi(self):
        angle = 3.8
        expected = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        np.testing.assert_allclose(rotation_matrix([0, 0, angle]), expected, atol=1e-12)
        np.testing.assert_allclose(rotation_error(rotation_matrix([0, 0, .3]), rotation_matrix([0, 0, .1])),
                                   [0, 0, .2], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(rotation_error(rotation_matrix([0, 0, np.pi]), np.eye(3))), np.pi)

    def test_return_uses_only_previously_observed_pose_and_bounded_actions(self):
        recovery = EmptyGraspRecovery(close_frames=2, open_steps=2, return_to_attempt=True)
        observed = state(0.002)
        observed[3:6] = 0
        recovery.filter(observed, action())
        current = observed.copy()
        current[:3] = [.12, .06, 1.10]
        current[3:6] = [0, 0, .4]
        recovery.filter(current, action())  # Detect and open.
        recovery.filter(current, action())  # Finish opening.
        current[-2:] = [.04, -.04]
        for _ in range(70):
            actual, flush = recovery.filter(current, action())
            self.assertEqual(actual[-1], -1)
            self.assertLessEqual(np.abs(actual[:6]).max(), .25)
            current[:3] += actual[:3] * .05
            orientation = rotation_matrix(actual[3:6] * .5) @ rotation_matrix(current[3:6])
            current[3:6] = rotation_error(orientation, np.eye(3))
            if flush:
                break
        else:
            self.fail("Return did not terminate within its budget")
        self.assertTrue(recovery.events[0]["return_completed"])
        self.assertFalse(recovery.events[0]["return_timed_out"])
        np.testing.assert_allclose(recovery.events[0]["observed_pregrasp_pose"], [0, 0, 1, 0, 0, 0])
        self.assertLess(np.linalg.norm(current[:3] - [0, 0, 1.02]), .0041)
        self.assertLess(np.linalg.norm(current[3:6]), .061)
        self.assertLessEqual(recovery.summary()["return_control_steps"], 60)

    def test_return_timeout_releases_control_without_resetting_environment(self):
        recovery = EmptyGraspRecovery(close_frames=1, open_steps=1, max_retries=1,
                                      return_to_attempt=True, return_max_steps=2)
        recovery.filter(state(.002), action())
        stationary = state(.08)
        stationary[0] = .5
        for index in range(2):
            _, flush = recovery.filter(stationary, action())
            self.assertEqual(flush, index == 1)
        self.assertTrue(recovery.events[0]["return_timed_out"])
        self.assertEqual(recovery.summary()["return_control_steps"], 2)
        proposed = action()
        self.assertIs(recovery.filter(stationary, proposed)[0], proposed)


if __name__ == "__main__":
    unittest.main()
