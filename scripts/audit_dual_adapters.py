"""Real GPU audit: both adapters load exactly and match their standalone predictions."""
import argparse
import gc
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key, value in {"HF_HOME": str(ROOT / "data/hf"), "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(key, value)

import torch
from torch.utils.data import default_collate
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from dual_adapter_loading import load_fault_adapter, sha256, validate_adapter_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-path", type=Path, required=True)
    parser.add_argument("--fault-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clean-steps", type=int, default=10)
    parser.add_argument("--fault-steps", type=int, default=1)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    validate_adapter_pair(args.clean_path, args.fault_path)
    args.out_dir.mkdir(parents=True)
    cfg = PreTrainedConfig.from_pretrained(args.clean_path)
    cfg.device, cfg.pretrained_path = "cuda", args.clean_path
    cfg.num_steps = args.clean_steps
    episodes = [int(value) for value in (ROOT / "data/meta/episodes_task2.txt").read_text().strip().split(",")]
    dataset = LeRobotDataset("lerobot/libero", root=ROOT / "data/libero_local", episodes=episodes,
                            delta_timestamps={"action": [i / 10 for i in range(cfg.chunk_size)]}, video_backend="pyav")
    rename = {"observation.images.image": "observation.images.camera1",
              "observation.images.image2": "observation.images.camera2"}
    pre, post = make_pre_post_processors(cfg, args.clean_path)
    indices = (0, 50, 100, 150, 200)

    def predictions(model):
        result = []
        for index in indices:
            processed = pre(default_collate([dataset[index]]))
            processed.pop("action", None)
            processed.pop("action_is_pad", None)
            model.reset()
            torch.manual_seed(42)
            with torch.inference_mode():
                result.append(post(model.predict_action_chunk(processed)).detach().cpu())
        return result

    policy = make_policy(cfg, ds_meta=dataset.meta, rename_map=rename).eval()
    clean_before = predictions(policy)
    report = load_fault_adapter(policy, args.clean_path, args.fault_path)
    clean_after = predictions(policy)
    clean_error = max(float((a-b).abs().max()) for a,b in zip(clean_before, clean_after, strict=True))
    if clean_error != 0:
        raise AssertionError(f"Loading inactive fault adapter changed clean prediction: {clean_error}")
    policy.set_adapter("fault")
    policy.config.num_steps = args.fault_steps
    dual_fault = predictions(policy)
    policy.set_adapter("default")
    policy.config.num_steps = args.clean_steps
    clean_again = predictions(policy)
    switch_error = max(float((a-b).abs().max()) for a,b in zip(clean_before, clean_again, strict=True))
    if switch_error != 0:
        raise AssertionError("Switching back to default changed clean predictions")
    del policy
    gc.collect()
    torch.cuda.empty_cache()
    fault_cfg = PreTrainedConfig.from_pretrained(args.fault_path)
    fault_cfg.device, fault_cfg.pretrained_path = "cuda", args.fault_path
    fault_cfg.num_steps = args.fault_steps
    standalone_fault = make_policy(fault_cfg, ds_meta=dataset.meta, rename_map=rename).eval()
    fault_reference = predictions(standalone_fault)
    fault_error = max(float((a-b).abs().max()) for a,b in zip(dual_fault, fault_reference, strict=True))
    if fault_error != 0:
        raise AssertionError(f"Dual fault adapter differs from standalone: {fault_error}")
    report.update(status="passed", frames=list(indices), clean_prediction_max_error=clean_error,
                  clean_switch_back_max_error=switch_error, fault_prediction_max_error=fault_error,
                  clean_steps=args.clean_steps, fault_steps=args.fault_steps,
                  script_sha256=sha256(__file__), note="Five official training frames, not a task success-rate evaluation.")
    (args.out_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
