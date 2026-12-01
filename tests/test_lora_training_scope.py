import sys
import os
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lora_training_scope import apply_training_scope


class NamedToy:
    def __init__(self, device="cpu"):
        self.prefix = torch.nn.Parameter(torch.tensor([[.5, .2], [.1, .4]], device=device))
        self.motor = torch.nn.Parameter(torch.tensor([[.4, .6], [.7, .3]], device=device))
        self.base = torch.nn.Parameter(torch.eye(2, device=device), requires_grad=False)

    def named_parameters(self):
        return iter([
            ("base_model.model.model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj.lora_B.default.weight", self.prefix),
            ("base_model.model.model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.lora_B.default.weight", self.motor),
            ("base_model.model.model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj.base_layer.weight", self.base)])


class TrainingScopeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("DCU_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available(),
                         "Opt in to the actual CUDA training backend; hidden-GPU CPU autograd crashes in this wheel")
    def test_prefix_gets_gradient_through_frozen_motor_and_motor_stays_identical(self):
        model = NamedToy(device="cuda")
        before_motor, before_base, before_prefix = (value.detach().clone() for value in (model.motor, model.base, model.prefix))
        audit = apply_training_scope(model, "visual-prefix")
        self.assertEqual(audit["trainable_tensors"], 1)
        self.assertEqual(audit["trainable_parameters"], 4)
        loss = ((torch.ones(1, 2, device="cuda") @ model.prefix) @ model.motor).square().sum()
        loss.backward()
        self.assertGreater(model.prefix.grad.abs().sum().item(), 0)
        self.assertIsNone(model.motor.grad)
        with torch.no_grad():
            model.prefix.add_(model.prefix.grad, alpha=-.01)
        self.assertTrue(torch.equal(model.motor, before_motor))
        self.assertTrue(torch.equal(model.base, before_base))
        self.assertFalse(torch.equal(model.prefix, before_prefix))

    def test_default_scope_preserves_loaded_trainability(self):
        model = NamedToy()
        audit = apply_training_scope(model)
        self.assertEqual(audit["trainable_tensors"], 2)
        self.assertTrue(model.prefix.requires_grad and model.motor.requires_grad)
        self.assertFalse(model.base.requires_grad)

    def test_empty_scope_and_unfrozen_base_rejected(self):
        model = NamedToy()
        model.prefix.requires_grad_(False)
        with self.assertRaises(ValueError):
            apply_training_scope(model, "visual-prefix")
        model = NamedToy()
        model.base.requires_grad_(True)
        with self.assertRaises(ValueError):
            apply_training_scope(model)


if __name__ == "__main__":
    unittest.main()
