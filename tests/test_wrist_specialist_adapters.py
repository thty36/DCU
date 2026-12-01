"""Check preserved routes and wrist-only switching without evaluator labels."""
import unittest
import torch
from test_camera_adapter_policy import AdapterStub, CAMERAS, observation
from wrist_specialist_adapters import WristSpecialistPolicy


class WristRoutingTests(unittest.TestCase):
    def test_healthy_keeps_original_head_inputs_and_rng(self):
        base=AdapterStub(); p=WristSpecialistPolicy(base, fault_input_mode='zero')
        p.reset(); rng=torch.get_rng_state().clone()
        for i in range(8):
            batch=observation(i); p.select_action(batch)
            self.assertIs(base.received, batch)
            self.assertEqual(p.active_adapter, 'default')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(base.flushed, 0)

    def test_black_views_select_independent_weights_with_original_schedule(self):
        for key, expected in zip(CAMERAS, ('fault', 'wrist')):
            with self.subTest(key=key):
                base=AdapterStub(); p=WristSpecialistPolicy(base, fault_input_mode='zero', fault_action_steps=10)
                p.reset(); b=observation(0); b[key]=torch.zeros_like(b[key]); rng=torch.get_rng_state().clone()
                p.select_action(b)
                self.assertEqual(p.active_adapter, expected)
                self.assertEqual(p.config.num_steps, 1)
                self.assertEqual(p.config.n_action_steps, 10)
                self.assertEqual(torch.count_nonzero(base.received[key]).item(), 0)
                self.assertIs(base.received['observation.state'], b['observation.state'])
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                p.select_action(b); self.assertEqual(base.flushed, 1)

    def test_wrist_initial_freeze_routes_and_zeros_only_wrist(self):
        base=AdapterStub(); p=WristSpecialistPolicy(base, fault_input_mode='zero')
        p.reset()
        for i in range(3): p.select_action(observation(i,wrist=.7))
        self.assertEqual(p.active_adapter,'wrist')
        self.assertEqual(p.switch_event['control_step'],2)
        self.assertEqual(torch.count_nonzero(base.received[CAMERAS[1]]).item(),0)
        self.assertGreater(torch.count_nonzero(base.received[CAMERAS[0]]).item(),0)
        p.reset(); self.assertEqual(p.active_adapter,'default'); self.assertEqual(p.config.num_steps,10)

    def test_both_bad_fall_back_to_original_fault(self):
        p=WristSpecialistPolicy(AdapterStub(),fault_input_mode='zero'); p.reset()
        p.select_action(observation(0,main=0.,wrist=0.))
        self.assertEqual(p.active_adapter,'fault')

    def test_rejects_shared_names_and_fault_startup(self):
        for kwargs in ({'wrist_adapter':'fault'},{'wrist_adapter':'default'},{'startup':'fault'}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                WristSpecialistPolicy(AdapterStub(),**kwargs)


if __name__=='__main__': unittest.main()
