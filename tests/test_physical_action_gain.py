"""Physical gains must not scale normalized values, grippers, or input storage."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from physical_action_gain import MotionGainPostprocessor


class MotionGainTests(unittest.TestCase):
    def test_gain_follows_unnormalization_and_preserves_gripper_input_and_rng(self):
        action = torch.tensor([[1.,2.,3.,4.,5.,6.,-.3]])
        original = action.clone()
        before = torch.get_rng_state().clone()
        post = lambda value:value+10  # A nonzero normalization offset exposes wrong operation order.
        result = MotionGainPostprocessor(post,.8,.5)(action)
        expected = post(original)
        expected[...,:3] *= .8
        expected[...,3:6] *= .5
        self.assertTrue(torch.equal(result,expected))
        self.assertEqual(result[0,-1],post(original)[0,-1])
        self.assertTrue(torch.equal(action,original))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_unit_gains_are_identity_and_support_chunks(self):
        action = torch.zeros((1,10,7))
        wrapper = MotionGainPostprocessor(lambda value:value)
        self.assertIs(wrapper(action),action)

    def test_rejects_invalid_gains_or_action_contract(self):
        for value in (0.,-1.,3.,float("nan"),float("inf")):
            with self.subTest(value=value),self.assertRaises(ValueError):
                MotionGainPostprocessor(lambda value:value,value)
        with self.assertRaises(ValueError):
            MotionGainPostprocessor(lambda value:value)(torch.zeros((1,8)))


if __name__=="__main__":
    unittest.main()
