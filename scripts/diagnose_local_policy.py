"""Audit real dataset/preprocessor/adapter tensors before longer local training."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key, value in {"HF_HOME": str(ROOT / "data/hf"), "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(key, value)

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import default_collate
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gradient-scope", choices=("all", "visual-prefix"), default=None,
                        help="optional real BF16 backward check after the ordinary load/prediction audit")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    episodes = [int(x) for x in (ROOT / "data/meta/episodes_task2.txt").read_text().strip().split(",")]
    dataset = LeRobotDataset("lerobot/libero", root=ROOT / "data/libero_local", episodes=episodes,
                            delta_timestamps={"action": [i / 10 for i in range(cfg.chunk_size)]}, video_backend="pyav")
    # Read fps from metadata; LIBERO trajectories in this dataset are 10 Hz.
    assert dataset.fps == 10, dataset.fps
    cfg.device = "cuda"
    cfg.pretrained_path = args.policy_path
    rename = {"observation.images.image": "observation.images.camera1",
              "observation.images.image2": "observation.images.camera2"}
    policy = make_policy(cfg, ds_meta=dataset.meta, rename_map=rename).eval()
    pre, post = make_pre_post_processors(cfg, args.policy_path)
    tensors = load_file(str(args.policy_path / "adapter_model.safetensors"))
    b_norms = {key: float(value.norm()) for key, value in tensors.items() if "lora_B" in key}
    loaded = dict(policy.named_parameters())
    adapter_errors = {}
    for key, tensor in tensors.items():
        loaded_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight")
        actual = loaded[loaded_key].detach().cpu()
        adapter_errors[key] = float((actual - tensor).abs().max())
    assert max(adapter_errors.values()) == 0, "Loaded adapter differs from saved checkpoint"
    report = {"policy_path": str(args.policy_path.resolve()), "frames": len(dataset), "fps": dataset.fps,
              "chunk_size": cfg.chunk_size, "n_action_steps": cfg.n_action_steps, "num_steps": cfg.num_steps,
              "task_indices": dataset.hf_dataset.unique("task_index"),
              "configured_state_shape": cfg.input_features["observation.state"].shape,
              "configured_cameras": list(cfg.image_features), "adapter_B_norms": b_norms,
              "adapter_tensors_verified": len(adapter_errors), "adapter_load_max_error": max(adapter_errors.values()),
              "note": "Five training frames only: an interface audit, not a held-out performance estimate.",
              "frames_checked": []}
    sheet = Image.new("RGB", (512, 286 * 5), "white")
    draw = ImageDraw.Draw(sheet)
    for j, index in enumerate([0, 50, 100, 150, 200]):
        sample = dataset[index]
        batch = default_collate([sample])
        processed = pre(batch)
        roundtrip = post(processed["action"].clone())
        state = processed["observation.state"]
        assert state.shape[-1] == 8
        raw_action = batch["action"].cpu()
        assert torch.isfinite(state).all()
        err = float((roundtrip - raw_action).abs().max())
        assert err < 1e-5, err
        ground_truth = processed.pop("action")
        valid = ~processed.pop("action_is_pad")
        policy.reset()
        torch.manual_seed(42)  # Same diffusion noise for paired checkpoint comparisons.
        with torch.inference_mode():
            prediction = policy.predict_action_chunk(processed)
        error = (prediction - ground_truth).square().mean(-1)
        physical_prediction = post(prediction).cpu()
        report["frames_checked"].append({
            "index": index, "episode": int(sample["episode_index"]), "frame": int(sample["frame_index"]),
            "raw_state": sample["observation.state"].tolist(), "normalized_state_shape": list(state.shape),
            "padded_state_shape": list(policy.prepare_state(processed).shape),
            "actual_camera_count": len(policy.prepare_images(processed)[0]),
            "action_roundtrip_max_error": err,
            "chunk_normalized_mse": float(error[valid].mean()),
            "first10_normalized_mse": float(error[:, :10].mean()),
            "expert_action_first": raw_action[0, 0].tolist(),
            "predicted_action_first": physical_prediction[0, 0].tolist(),
            "gripper_sign_accuracy": float(((physical_prediction[..., -1] > 0) == (raw_action[..., -1] > 0))[valid.cpu()].float().mean()),
        })
        for c, key in enumerate(rename):
            image = sample[key]
            if image.ndim == 4:
                image = image[-1]
            array = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            sheet.paste(Image.fromarray(array), (c * 256, j * 286 + 30))
        draw.text((5, j * 286 + 5), f"episode {int(sample['episode_index'])} frame {int(sample['frame_index'])} | main / wrist", fill="black")
        print(json.dumps(report["frames_checked"][-1]), flush=True)
    if args.gradient_scope is not None:
        from lora_training_scope import apply_training_scope
        scope = apply_training_scope(policy, args.gradient_scope)
        policy.train()
        policy.zero_grad(set_to_none=True)
        gradient_batch = pre(default_collate([dataset[100]]))
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = policy(gradient_batch)
        loss.backward()
        torch.cuda.synchronize()
        gradients = {name: (float(parameter.grad.float().norm()) if parameter.grad is not None else None)
                     for name, parameter in policy.named_parameters() if parameter.requires_grad}
        b_gradients = {name: norm for name, norm in gradients.items() if "lora_B" in name}
        if any(norm is not None and not np.isfinite(norm) for norm in gradients.values()):
            raise AssertionError("Non-finite LoRA gradient")
        if not b_gradients or not any(norm is not None and np.isfinite(norm) and norm > 0 for norm in b_gradients.values()):
            raise AssertionError("Requested LoRA branches have no nonzero finite B gradient")
        motor_gradients = [name for name, parameter in policy.named_parameters()
                          if "lora_" in name and ".vlm_with_expert.lm_expert." in name
                          and parameter.grad is not None]
        if args.gradient_scope == "visual-prefix" and motor_gradients:
            raise AssertionError("Frozen motor adapter unexpectedly received gradients")
        report["gradient_audit"] = {"scope": scope, "loss": float(loss.detach()),
                                    "B_gradient_norms": b_gradients,
                                    "motor_adapter_gradients_present": motor_gradients,
                                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                    "note": "One original training frame, no optimizer step. Not a performance estimate."}
        policy.zero_grad(set_to_none=True)
    sheet.save(args.out_dir / "demonstration_frames.jpg")
    (args.out_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
