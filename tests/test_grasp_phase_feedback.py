"""Initial open fingers and empty closures must not trigger the phase switch."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from grasp_phase_feedback import GraspPhaseFeedback


def state(gap):
    result = np.zeros(8)
    result[-2],result[-1] = gap/2,-gap/2
    return result


def action(grip):
    result = np.zeros(7)
    result[-1] = grip
    return result


class GraspPhaseFeedbackTests(unittest.TestCase):
    def test_open_fingers_empty_closures_and_open_commands_do_not_trigger(self):
        phase = GraspPhaseFeedback()
        for gap,grip in ((.077,1),(.001,1),(.03,-1)):
            for _ in range(20):
                self.assertFalse(phase.observe(state(gap),action(grip)))
        self.assertIsNone(phase.event)

    def test_requires_consecutive_observations_and_switches_only_once(self):
        phase = GraspPhaseFeedback(hold_frames=3)
        self.assertFalse(phase.observe(state(.03),action(1)))
        self.assertFalse(phase.observe(state(.03),action(-1)))
        for _ in range(2):
            self.assertFalse(phase.observe(state(.03),action(1)))
        self.assertTrue(phase.observe(state(.03),action(1)))
        self.assertEqual(phase.event["control_step"],4)
        for _ in range(20):
            self.assertFalse(phase.observe(state(.03),action(1)))
        phase.reset()
        self.assertFalse(phase.triggered)
        self.assertIsNone(phase.event)

    def test_does_not_mutate_state_or_action(self):
        sensor,proposal = state(.03),action(1)
        before_sensor,before_action = sensor.copy(),proposal.copy()
        GraspPhaseFeedback(hold_frames=1).observe(sensor,proposal)
        np.testing.assert_array_equal(sensor,before_sensor)
        np.testing.assert_array_equal(proposal,before_action)


if __name__=="__main__":
    unittest.main()
