"""Exercise observed-view routing without access to an evaluator fault label."""
import unittest

import torch

from test_camera_adapter_policy import AdapterStub,CAMERAS,observation
from camera_specific_adapter_policy import CameraSpecificAdapterPolicy


class CameraSpecificRoutingTests(unittest.TestCase):
    def test_each_black_camera_selects_its_observed_schedule_without_rng_change(self):
        for key,steps in zip(CAMERAS,(1,10)):
            with self.subTest(camera=key):
                base=AdapterStub()
                policy=CameraSpecificAdapterPolicy(base,fault_input_mode='zero',fault_action_steps=10)
                policy.reset()
                batch=observation(0)
                batch[key]=torch.zeros_like(batch[key])
                rng=torch.get_rng_state().clone()
                policy.select_action(batch)
                self.assertEqual(policy.config.num_steps,steps)
                self.assertEqual(policy.config.n_action_steps,10)
                self.assertEqual(policy.switch_event['selected_fault_inference_steps'],steps)
                self.assertEqual(base.flushed,1)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                other=next(k for k in CAMERAS if k!=key)
                self.assertIs(base.received[other],batch[other])
                self.assertIs(base.received['observation.state'],batch['observation.state'])
                self.assertEqual(base.received['language'],batch['language'])

    def test_wrist_freeze_detected_after_persistence_and_reset_restores_clean(self):
        base=AdapterStub()
        policy=CameraSpecificAdapterPolicy(base)
        policy.reset()
        for step in range(3):policy.select_action(observation(step,wrist=.7))
        self.assertEqual(policy.active_adapter,'fault')
        self.assertEqual(policy.switch_event['control_step'],2)
        self.assertEqual(policy.config.num_steps,10)
        self.assertEqual(base.flushed,1)
        policy.reset()
        for step in range(10):
            batch=observation(step)
            policy.select_action(batch)
            self.assertIs(base.received,batch)
            self.assertEqual(policy.active_adapter,'default')
            self.assertEqual(policy.config.num_steps,10)
        self.assertIsNone(policy.switch_event)

    def test_both_bad_views_use_declared_maximum(self):
        policy=CameraSpecificAdapterPolicy(AdapterStub())
        policy.reset()
        policy.select_action(observation(0,main=0.,wrist=0.))
        self.assertEqual(policy.config.num_steps,10)
        self.assertEqual(len(policy.switch_event['observed_bad_cameras']),2)

    def test_configuration_preserves_map_and_rejects_invalid_startup_or_schedule(self):
        policy=CameraSpecificAdapterPolicy(AdapterStub())
        config=policy.configuration
        self.assertEqual(config['fault_inference_steps_by_observed_camera'],dict(zip(CAMERAS,(1,10))))
        self.assertEqual(config['fault_inference_steps'],1)
        for kwargs in ({'startup':'fault'},{'fault_steps_by_camera':{CAMERAS[0]:1}},
                       {'fault_steps_by_camera':dict(zip(CAMERAS,(1,0)))}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                CameraSpecificAdapterPolicy(AdapterStub(),**kwargs)


if __name__=='__main__':unittest.main()
