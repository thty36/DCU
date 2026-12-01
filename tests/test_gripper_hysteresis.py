from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gripper_hysteresis import GripperHysteresis


def action(grip):
    return np.array([.1, .2, -.3, .01, -.02, .03, grip], dtype=np.float32)


class GripperHysteresisTests(unittest.TestCase):
    def test_deadband_changes_only_gripper_without_mutating_proposals(self):
        hysteresis = GripperHysteresis()
        values = [-1, .1, .2, .3, .1, -.05, -.2]
        expected_signs = [-1, -1, -1, 1, 1, 1, -1]
        for value, expected in zip(values, expected_signs):
            proposed = action(value)
            original = proposed.copy()
            actual = hysteresis.filter(proposed)
            self.assertEqual(np.sign(actual[-1]), expected)
            np.testing.assert_array_equal(actual[:6], proposed[:6])
            np.testing.assert_array_equal(proposed, original)

    def test_recovery_open_command_synchronizes_state(self):
        hysteresis = GripperHysteresis()
        hysteresis.filter(action(.8))
        hysteresis.synchronize(action(-1))
        self.assertEqual(hysteresis.command, -1)
        self.assertEqual(hysteresis.filter(action(.1))[-1], -1)
        self.assertEqual(hysteresis.summary()["external_synchronizations"], 1)

    def test_reset_and_unambiguous_commands(self):
        hysteresis = GripperHysteresis()
        proposed = action(.8)
        self.assertIs(hysteresis.filter(proposed), proposed)
        hysteresis.reset()
        self.assertEqual(hysteresis.summary(), {"observations": 0, "filtered_proposals": 0,
                                               "external_synchronizations": 0, "last_command": -1})

    def test_invalid_configuration_and_action(self):
        for close, opening in ((-.1, -.2), (.1, .2), (0, 0), (float("nan"), -.1)):
            with self.assertRaises(ValueError):
                GripperHysteresis(close, opening)
        with self.assertRaises(ValueError):
            GripperHysteresis().filter(np.ones(7, dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
