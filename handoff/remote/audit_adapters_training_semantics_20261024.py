"""Audit trained adapters on the image's DCU runtime, using original task2 fixtures.

This is a load/forward/training smoke check, never a robot-task success estimate.
The optimizer update is disposable and is never saved over a checkpoint.
"""
import argparse
from dataclasses import fields
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # registers type
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/root/smolvla/models/smolvla_base"))
    parser.add_argument("--vlm", type=Path, default=Path("/root/smolvla/models/SmolVLM2-500M-Video-Instruct"))
    args = parser.parse_args()
    output = args.workspace / "adapter_audit_training_semantics_20261024"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    payload = args.workspace / "payload"
    report = {"status": "starting", "started_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Five original task2 training frames and four camera corruptions; not LIBERO task success",
              "versions": {k: importlib.metadata.version(k) for k in ("torch", "lerobot", "peft", "transformers")},
              "hip": torch.version.hip, "adapters": [], "checkpoint_files_modified": False,
              "source_sha256": sha(Path(__file__))}

    def save():
        temp = output / "report.json.tmp"
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(output / "report.json")

    from vision_position_compat import install_training_vision_positions
    report["vision_compatibility"] = install_training_vision_positions()
    from training_loss_compat import install_training_loss_semantics
    report["training_loss_compatibility"] = install_training_loss_semantics()
    report["training_loss_scope"] = "Local0.6.1 action_is_pad/real7/valid-entry normalization; process-only compatibility"
    save()
    try:
        assert torch.cuda.is_available() and torch.version.hip is not None
        torch.set_num_threads(4)
        report["device"] = torch.cuda.get_device_name(0)
        noise = torch.from_numpy(np.load(payload / "fixtures/fixed_noise.npy", allow_pickle=False)).to("cuda")
        with np.load(payload / "fixtures/action_statistics.npz", allow_pickle=False) as stats:
            mean, std = stats["action.mean"].copy(), stats["action.std"].copy()
        samples = {}
        for index in (0, 50, 100, 150, 200):
            with np.load(payload / f"fixtures/frame_{index:03d}.npz", allow_pickle=False) as data:
                samples[index] = {k: torch.from_numpy(data[k].copy()).to("cuda") for k in data.files}
        for name, expected_tensors in (("clean", 74), ("fault", 234)):
            directory = payload / name
            report["status"] = f"loading_{name}"
            save()
            raw = json.loads((directory / "config.json").read_text())
            cfg = PreTrainedConfig.from_pretrained(str(args.base), local_files_only=True)
            assert isinstance(cfg, SmolVLAConfig)
            known = {f.name for f in fields(cfg)}
            special = {"input_features", "output_features", "normalization_mapping", "type"}
            skipped = sorted(k for k in raw if k not in known and k not in special)
            feature_class = type(next(iter(cfg.input_features.values())))
            feature_type = type(next(iter(cfg.input_features.values())).type)
            norm_type = type(next(iter(cfg.normalization_mapping.values())))
            for key, value in raw.items():
                if key in known and key not in special:
                    setattr(cfg, key, value)
            for key in ("input_features", "output_features"):
                setattr(cfg, key, {k: feature_class(type=feature_type(v["type"]), shape=v["shape"])
                                   for k, v in raw[key].items()})
            cfg.normalization_mapping = {feature_type(k): norm_type(v) for k, v in raw["normalization_mapping"].items()}
            cfg.device, cfg.vlm_model_name, cfg.load_vlm_weights = "cuda", str(args.vlm), False
            started = time.monotonic()
            base = SmolVLAPolicy.from_pretrained(str(args.base), config=cfg, local_files_only=True, strict=True)
            policy = PeftModel.from_pretrained(base, str(directory), is_trainable=True).to("cuda").eval()
            saved = load_file(str(directory / "adapter_model.safetensors"))
            parameters = dict(policy.named_parameters())
            assert len(saved) == expected_tensors
            errors = []
            for key, value in saved.items():
                loaded_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
                errors.append(float((parameters[loaded_key].detach().cpu() - value).abs().max()))
            assert max(errors) == 0
            entry = {"name": name, "status": "loaded", "adapter_sha256": sha(directory / "adapter_model.safetensors"),
                     "adapter_tensor_count": len(saved), "adapter_load_max_error": max(errors),
                     "base_checkpoint_strict": True, "image_runtime_ignored_config_fields": skipped,
                     "num_inference_steps": cfg.num_steps, "load_seconds": time.monotonic() - started,
                     "predictions": []}
            report["adapters"].append(entry)
            report["status"] = f"predicting_{name}"
            save()
            predictions = {}
            cases = [("normal", index) for index in samples]
            if name == "fault":
                cases += [(mode, 100) for mode in ("main_zero", "main_freeze", "wrist_zero", "wrist_freeze")]
            smol = policy.get_base_model()
            for mode, index in cases:
                batch = dict(samples[index])
                if mode != "normal":
                    camera = "observation.images.camera1" if mode.startswith("main") else "observation.images.camera2"
                    batch[camera] = torch.zeros_like(batch[camera]) if mode.endswith("zero") else samples[0][camera].clone()
                smol.reset()
                images, masks = smol.prepare_images(batch)
                state = smol.prepare_state(batch)
                started = time.monotonic()
                with torch.inference_mode():
                    prediction = smol.model.sample_actions(images, masks, batch["observation.language.tokens"],
                                batch["observation.language.attention_mask"], state, noise=noise.clone())[:, :, :7]
                torch.cuda.synchronize()
                assert tuple(prediction.shape) == (1, 10, 7) and torch.isfinite(prediction).all()
                normalized = prediction.cpu().numpy()
                physical = normalized * std + mean
                key = f"{mode}_{index:03d}"
                predictions[key] = normalized
                entry["predictions"].append({"key": key, "shape": list(prediction.shape), "finite": True,
                                             "seconds": time.monotonic() - started,
                                             "physical_first_action": physical[0, 0].tolist()})
                save()
                print("PREDICTION_OK", name, key, flush=True)
            np.savez_compressed(output / f"predictions_{name}.npz", **predictions)
            trainable = [(k, p) for k, p in policy.named_parameters() if p.requires_grad]
            assert trainable and all("lora_" in k for k, _ in trainable), "Base weights unexpectedly trainable"
            policy.train()
            policy.zero_grad(set_to_none=True)
            torch.manual_seed(42)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outcome = policy(dict(samples[100]))
                loss = outcome[0] if isinstance(outcome, tuple) else outcome
            assert torch.isfinite(loss)
            loss.backward()
            grads = [(k, p) for k, p in trainable if p.grad is not None]
            assert grads and all(torch.isfinite(p.grad).all() for _, p in grads)
            positive_b = [(k, p) for k, p in grads if "lora_B" in k and p.grad.abs().max().item() > 0]
            assert positive_b, "No nonzero LoRA B gradients"
            key, checked_parameter = positive_b[0]
            before = checked_parameter.detach().clone()
            optimizer = torch.optim.AdamW([p for _, p in trainable], lr=1e-6, foreach=False)
            optimizer.step()
            torch.cuda.synchronize()
            changed = float((checked_parameter.detach() - before).abs().max())
            assert changed > 0
            assert sha(directory / "adapter_model.safetensors") == entry["adapter_sha256"]
            entry.update(status="passed", training_smoke={"precision": "bfloat16", "loss": float(loss.detach()),
                         "trainable_tensors": len(trainable), "trainable_parameters": sum(p.numel() for _, p in trainable),
                         "finite_gradient_tensors": len(grads), "nonzero_B_gradients": len(positive_b),
                         "optimizer_step_performed": True, "scratch_update_only": True,
                         "checked_parameter": key, "max_parameter_change": changed, "checkpoint_file_unchanged": True},
                         max_memory_allocated=torch.cuda.max_memory_allocated())
            save()
            print("ADAPTER_AUDIT_PASSED", name, flush=True)
            del optimizer, policy, base, smol, parameters, trainable, grads, positive_b, checked_parameter, before, prediction, loss, outcome
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "load_forward_backward_optimizer_passed"
        report["training_loss_compatibility"]["real_device_training_audit"] = "both adapters load/forward/BF16 backward/scratch optimizer step completed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        save()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
