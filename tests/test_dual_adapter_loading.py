"""Prevent silently combining incompatible adapter heads or wrong loaded tensors."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dual_adapter_loading import validate_adapter_pair, verify_loaded_adapter


class DualAdapterLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.base = root / "base"
        self.base.mkdir()
        self.paths = [root / "clean", root / "fault"]
        for path in self.paths:
            path.mkdir()
            self.write(path, "config.json", {"type": "smolvla", "use_peft": True,
                       "chunk_size": 10, "input_features": {"state": [8]}, "num_steps": 1})
            self.write(path, "adapter_config.json", {"peft_type": "LORA", "bias": "none",
                       "modules_to_save": [], "base_model_name_or_path": str(self.base)})
            for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
                self.write(path, name, {"steps": [{"state_file": "stats.safetensors"}]})
            (path / "stats.safetensors").write_bytes(b"same stats")
            save_file({"layer.lora_A.weight": torch.ones((2, 3)),
                       "layer.lora_B.weight": torch.zeros((3, 2))}, path / "adapter_model.safetensors")

    def write(self, path, name, value):
        (path / name).write_text(json.dumps(value), encoding="utf-8")

    def test_accepts_inference_overrides_but_rejects_structure_difference(self):
        path = self.paths[1]
        config = json.loads((path / "config.json").read_text())
        config.update(num_steps=10, optimizer_lr=0.0001, pretrained_path="different")
        self.write(path, "config.json", config)
        validate_adapter_pair(*self.paths)
        config["input_features"] = {"state": [7]}
        self.write(path, "config.json", config)
        with self.assertRaisesRegex(ValueError, "structure"):
            validate_adapter_pair(*self.paths)

    def test_rejects_different_normalization_and_base(self):
        path = self.paths[1]
        (path / "stats.safetensors").write_bytes(b"different stats")
        with self.assertRaisesRegex(ValueError, "normalization"):
            validate_adapter_pair(*self.paths)
        (path / "stats.safetensors").write_bytes(b"same stats")
        other_base = self.base.parent / "other_base"
        other_base.mkdir()
        config = json.loads((path / "adapter_config.json").read_text())
        config["base_model_name_or_path"] = str(other_base)
        self.write(path, "adapter_config.json", config)
        with self.assertRaisesRegex(ValueError, "same local base"):
            validate_adapter_pair(*self.paths)

    def test_verifies_exact_adapter_namespace_and_rejects_extra_or_changed_tensors(self):
        tensors = {"layer.lora_A.fault.weight": torch.ones((2, 3)),
                   "layer.lora_B.fault.weight": torch.zeros((3, 2))}
        policy = SimpleNamespace(named_parameters=lambda: tensors.items())
        self.assertEqual(verify_loaded_adapter(policy, self.paths[0], "fault")["tensors_verified"], 2)
        tensors["layer.lora_B.fault.weight"][0, 0] = 0.01
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_loaded_adapter(policy, self.paths[0], "fault")
        tensors["layer.lora_B.fault.weight"].zero_()
        tensors["extra.lora_A.fault.weight"] = torch.ones((2, 3))
        with self.assertRaisesRegex(ValueError, "tensor count"):
            verify_loaded_adapter(policy, self.paths[0], "fault")


if __name__ == "__main__":
    unittest.main()
