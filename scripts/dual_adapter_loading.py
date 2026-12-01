"""Validate and load two local LoRA heads on one frozen SmolVLA base."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_OR_TRAINING = {
    "device", "use_amp", "pretrained_path", "num_steps", "n_action_steps",
    "push_to_hub", "repo_id", "private", "tags", "license",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_adapter_pair(clean_path, fault_path):
    clean_path, fault_path = Path(clean_path).resolve(), Path(fault_path).resolve()
    configs = [json.loads((path / "config.json").read_text(encoding="utf-8"))
               for path in (clean_path, fault_path)]
    structural = [{key: value for key, value in config.items()
                   if key not in RUNTIME_OR_TRAINING
                   and not key.startswith(("optimizer_", "scheduler_"))} for config in configs]
    if structural[0] != structural[1] or structural[0].get("type") != "smolvla":
        raise ValueError("Adapters require identical SmolVLA structure and observation/action contracts")
    if not all(config.get("use_peft") for config in configs):
        raise ValueError("Both policies must be PEFT adapters")
    adapter_configs = [json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
                       for path in (clean_path, fault_path)]
    base_paths = []
    for config in adapter_configs:
        if config.get("peft_type") != "LORA" or config.get("modules_to_save") or config.get("bias") != "none":
            raise ValueError("Only LoRA weights without separately saved modules or base bias updates are supported")
        base_path = Path(config["base_model_name_or_path"])
        base_path = (ROOT / base_path).resolve() if not base_path.is_absolute() else base_path.resolve()
        if not base_path.is_dir():
            raise ValueError(f"Local base directory missing: {base_path}")
        base_paths.append(base_path)
    if base_paths[0] != base_paths[1]:
        raise ValueError("Both adapters must use the same local base weights")
    processor_hashes = {}
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        processors = [json.loads((path / name).read_text(encoding="utf-8")) for path in (clean_path, fault_path)]
        if processors[0] != processors[1]:
            raise ValueError(f"Adapters have different {name}")
        for step in processors[0]["steps"]:
            if "state_file" not in step:
                continue
            files = [(path / step["state_file"]).resolve() for path in (clean_path, fault_path)]
            if any(not file.is_relative_to(path) for file, path in zip(files, (clean_path, fault_path))):
                raise ValueError("Processor state must be local to its adapter")
            hashes = [sha256(file) for file in files]
            if hashes[0] != hashes[1]:
                raise ValueError("Adapters have different normalization statistics")
            processor_hashes[step["state_file"]] = hashes[0]
    return {"clean_path": str(clean_path), "fault_path": str(fault_path), "base_path": str(base_paths[0]),
            "clean_sha256": sha256(clean_path / "adapter_model.safetensors"),
            "fault_sha256": sha256(fault_path / "adapter_model.safetensors"),
            "processor_state_sha256": processor_hashes,
            "loader_source_sha256": sha256(__file__)}


def verify_loaded_adapter(policy, path, adapter_name):
    from safetensors import safe_open
    import torch

    loaded = dict(policy.named_parameters())
    count, maximum = 0, 0.0
    with safe_open(Path(path) / "adapter_model.safetensors", framework="pt", device="cpu") as saved:
        for name in saved.keys():
            if ".lora_A.weight" not in name and ".lora_B.weight" not in name:
                raise ValueError(f"Unexpected non-LoRA tensor {name}")
            loaded_name = name.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight").replace(
                ".lora_B.weight", f".lora_B.{adapter_name}.weight")
            if loaded_name not in loaded:
                raise ValueError(f"Adapter tensor was not loaded: {loaded_name}")
            actual, expected = loaded[loaded_name].detach().cpu(), saved.get_tensor(name)
            if actual.shape != expected.shape or not torch.equal(actual, expected):
                raise ValueError(f"Adapter tensor differs: {loaded_name}")
            maximum = max(maximum, float((actual - expected).abs().max()))
            count += 1
    installed = sum(f".lora_A.{adapter_name}." in name or f".lora_B.{adapter_name}." in name for name in loaded)
    if installed != count or count == 0:
        raise ValueError("Installed adapter tensor count differs from saved weights")
    return {"adapter_name": adapter_name, "tensors_verified": count, "max_error": maximum}


def load_fault_adapter(policy, clean_path, fault_path):
    record = validate_adapter_pair(clean_path, fault_path)
    if set(policy.peft_config) != {"default"}:
        raise ValueError("Expected exactly one initially loaded default adapter")
    record["clean_before_load"] = verify_loaded_adapter(policy, clean_path, "default")
    policy.load_adapter(str(Path(fault_path).resolve()), adapter_name="fault", is_trainable=False)
    record["fault_after_load"] = verify_loaded_adapter(policy, fault_path, "fault")
    record["clean_after_load"] = verify_loaded_adapter(policy, clean_path, "default")
    policy.set_adapter("default")
    policy.requires_grad_(False)
    policy.eval()
    return record
