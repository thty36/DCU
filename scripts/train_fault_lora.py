"""Local clean/fault LoRA launcher for the task-2 competition dataset."""
import argparse
import importlib.metadata
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fault_training import CameraFaultDataset, update_last_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--fault-probability", type=float, default=0.5)
    p.add_argument("--fault-camera", choices=("all", "main", "wrist"), default="all",
                   help="choose a single camera for targeted fault training; all preserves the original recipe")
    p.add_argument("--grasp-phase-weight", type=float, default=1.0,
                   help="relative sampling weight near the original first positive gripper action")
    p.add_argument("--grasp-phase-window", type=int, default=20)
    p.add_argument("--trainable-scope", choices=("all", "visual-prefix"), default="all",
                   help="visual-prefix trains only existing text-prefix/connector LoRA and freezes the motor adapter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--decay-learning-rate", type=float, default=1e-4)
    p.add_argument("--save-freq", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--chunk-size", type=int, default=None,
                   help="predicted action horizon; defaults to the loaded checkpoint")
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32",
                   help="training autocast precision; saved trainable weights remain float32")
    p.add_argument("--policy-path", type=Path, default=ROOT / "models/smolvla_base")
    p.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("DCU_DATASET_ROOT", ROOT / "data/libero_local")))
    args = p.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.num_workers < 0 or args.lora_r <= 0:
        p.error("steps, batch size and LoRA rank must be positive; workers must be nonnegative")
    if not 0 <= args.fault_probability <= 1:
        p.error("fault-probability must be in [0, 1]")
    import math
    if not math.isfinite(args.grasp_phase_weight) or args.grasp_phase_weight < 1 or args.grasp_phase_window < 0:
        p.error("grasp-phase-weight must be finite and >=1; window must be nonnegative")
    if args.learning_rate <= 0 or not 0 <= args.decay_learning_rate <= args.learning_rate:
        p.error("learning-rate must be positive and decay-learning-rate must be between 0 and learning-rate")
    if args.save_freq is not None and args.save_freq <= 0:
        p.error("save-freq must be positive")
    if not 1 <= args.n_action_steps <= 50:
        p.error("n-action-steps must be 1..50")
    if args.chunk_size is not None and not args.n_action_steps <= args.chunk_size <= 50:
        p.error("chunk-size must be between n-action-steps and 50")
    if args.num_inference_steps is not None and not 1 <= args.num_inference_steps <= 100:
        p.error("num-inference-steps must be 1..100")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        p.error(f"Output already exists; choose a new directory: {args.output_dir}")
    if args.precision == "bfloat16":
        import torch
        if not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported():
            p.error("bfloat16 training requires a supported CUDA device")
        # SmolVLA has no policy.dtype field. LeRobot's Accelerator uses the
        # device autocast dtype when policy.use_amp is true (BF16 needs no scaler).
        torch.set_autocast_dtype("cuda", torch.bfloat16)
    episodes = [int(x) for x in (ROOT / "data/meta/episodes_task2.txt").read_text().strip().split(",")]
    from lerobot.scripts import lerobot_train as trainer
    from lerobot.common import train_utils

    manifest_path = args.output_dir.with_name(args.output_dir.name + "_run.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "episodes": episodes, "task_index": 2,
        "packages": {k: importlib.metadata.version(k) for k in ("torch", "lerobot", "peft")},
        "augmentation": ("clean:1-p; main-zero/main-initial-freeze/wrist-zero/wrist-initial-freeze:p/4 each"
                         if args.fault_camera == "all" else
                         f"clean:1-p; {args.fault_camera}-zero/{args.fault_camera}-initial-freeze:p/2 each"),
        "labels_modified": False,
    }
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_manifest()
    datasets = []
    original_make = trainer.make_train_eval_datasets
    original_make_policy = trainer.make_policy
    def make_scoped_policy(*policy_args, **policy_kwargs):
        from lora_training_scope import apply_training_scope
        policy = original_make_policy(*policy_args, **policy_kwargs)
        # Existing adapter checkpoints arrive as PeftModel. Initial base-only
        # training is wrapped by LeRobot later and retains the default scope.
        if any("lora_" in name for name, _ in policy.named_parameters()):
            manifest["trainable_scope_audit"] = apply_training_scope(policy, args.trainable_scope)
            save_manifest()
        elif args.trainable_scope != "all":
            raise ValueError("A loaded adapter with visual-prefix LoRA is required")
        return policy
    trainer.make_policy = make_scoped_policy
    rename = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}
    def make_datasets(cfg):
        dataset, validation = original_make(cfg)
        tasks = {int(x) for x in dataset.hf_dataset.unique("task_index")}
        if tasks != {2}:
            raise ValueError(f"Competition training must only use task_index=2, got {tasks}")
        # The base config describes its original robot (6 state values / 3 cameras).
        # Derive this robot's inputs from the real dataset, applying the same camera
        # names as the processor. Clearing input_features alone would lose renaming.
        from lerobot.utils.feature_utils import dataset_to_policy_features
        from lerobot.configs.types import FeatureType
        features = dataset_to_policy_features(dataset.meta.features)
        cfg.policy.input_features = {rename.get(key, key): feature for key, feature in features.items()
                                     if feature.type is not FeatureType.ACTION}
        manifest["input_features"] = {key: {"type": value.type.value, "shape": value.shape}
                                      for key, value in cfg.policy.input_features.items()}
        save_manifest()
        if args.grasp_phase_weight > 1:
            from functools import partial
            import numpy as np
            from grasp_phase_training import GraspPhaseSampler, grasp_phase_weights
            table = dataset.hf_dataset.data
            weights, records = grasp_phase_weights(
                table.column("episode_index").to_numpy(), table.column("frame_index").to_numpy(),
                np.asarray(table.column("action").to_pylist())[:, -1],
                args.grasp_phase_window, args.grasp_phase_weight)
            if len(weights) != len(dataset):
                raise ValueError("Original action rows do not align with dataset indices")
            trainer.EpisodeAwareSampler = partial(GraspPhaseSampler, frame_weights=weights)
            manifest["grasp_phase_sampling"] = {
                "replacement": True, "weight": args.grasp_phase_weight,
                "window_frames": args.grasp_phase_window, "original_frames": len(weights),
                "weighted_frames": sum(row["weighted_frames"] for row in records),
                "expected_weighted_probability": float(weights[weights > 1].sum() / weights.sum()),
                "episodes": records, "labels_modified": False}
            save_manifest()
        if args.fault_probability:
            dataset = CameraFaultDataset(dataset, args.fault_probability, args.seed, camera=args.fault_camera)
            datasets.append(dataset)
        return dataset, validation
    trainer.make_train_eval_datasets = make_datasets
    trainer.update_last_checkpoint = update_last_checkpoint
    train_utils.update_last_checkpoint = update_last_checkpoint
    sys.argv = [sys.argv[0],
        "--policy.path", str(args.policy_path), "--policy.push_to_hub", "false",
        "--policy.device", args.device,
        "--policy.use_amp", str(args.precision == "bfloat16").lower(),
        "--policy.optimizer_lr", str(args.learning_rate),
        "--policy.scheduler_decay_lr", str(args.decay_learning_rate),
        "--policy.n_action_steps", str(args.n_action_steps),
        "--policy.scheduler_warmup_steps", str(max(1, args.steps // 10)),
        "--policy.scheduler_decay_steps", str(args.steps),
        "--dataset.repo_id", "lerobot/libero", "--dataset.root", str(args.dataset_root),
        "--dataset.episodes", json.dumps(episodes), "--dataset.video_backend", "pyav",
        "--rename_map", json.dumps(rename), "--peft.method_type", "LORA",
        "--peft.r", str(args.lora_r), "--peft.lora_alpha", str(args.lora_r),
        "--seed", str(args.seed), "--steps", str(args.steps), "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers), "--output_dir", str(args.output_dir),
        "--wandb.enable", "false", "--save_checkpoint", "true",
        "--save_freq", str(args.save_freq or max(1, args.steps // 2)), "--log_freq", "50"]
    if args.chunk_size is not None:
        sys.argv.extend(["--policy.chunk_size", str(args.chunk_size)])
    if args.num_inference_steps is not None:
        sys.argv.extend(["--policy.num_steps", str(args.num_inference_steps)])
    manifest["lerobot_argv"] = sys.argv[1:]
    save_manifest()
    started = time.monotonic()
    try:
        trainer.main()
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        if args.num_workers == 0:
            manifest["augmentation_counts"] = dict(datasets[0].counts) if datasets else None
        else:
            manifest["augmentation_counts"] = None  # Counters live in worker processes.
        manifest["nominal_sample_slots"] = args.steps * args.batch_size
        manifest["nominal_sample_slots_note"] = "Not exact exposure: the data loader keeps the short final batch of each epoch."
        save_manifest()


if __name__ == "__main__":
    main()
