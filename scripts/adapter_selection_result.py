"""Bind composite-policy results to both saved adapter weights and schedules."""
import hashlib
from pathlib import Path


def validate_adapter_selection(metadata):
    selection = metadata.get("adapter_selection")
    if selection is None:
        return None
    audit = selection["load_audit"]
    if audit["clean_sha256"] != metadata["adapter_sha256"]:
        raise ValueError("Adapter selection refers to a different clean head")
    fault_path = Path(audit["fault_path"]).resolve(strict=True)
    actual = hashlib.sha256((fault_path / "adapter_model.safetensors").read_bytes()).hexdigest()
    if actual != audit["fault_sha256"] or actual != selection["fault_adapter_sha256"]:
        raise ValueError("Fault adapter changed since evaluation")
    if (selection["clean_inference_steps"] != metadata["num_inference_steps"]
            or selection["clean_action_steps"] != metadata["n_action_steps"]):
        raise ValueError("Clean inference schedule disagrees with adapter selection")
    for key, maximum in (("fault_inference_steps", 100), ("fault_action_steps", metadata["chunk_size"])):
        if type(selection[key]) is not int or not 1 <= selection[key] <= maximum:
            raise ValueError("Invalid fault inference schedule")
    for key in ("clean_before_load", "clean_after_load", "fault_after_load"):
        row = audit[key]
        if row["max_error"] != 0 or type(row["tensors_verified"]) is not int or row["tensors_verified"] <= 0:
            raise ValueError("Exact dual-adapter tensor load audit missing")
    return selection
