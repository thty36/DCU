"""Choose trainable LoRA branches without unfreezing base model parameters."""


def apply_training_scope(policy, scope="all"):
    if scope not in ("all", "visual-prefix"):
        raise ValueError("Unknown LoRA training scope")
    records = []
    for name, parameter in policy.named_parameters():
        if scope == "visual-prefix" and parameter.requires_grad:
            allowed = ("lora_" in name and ".vlm_with_expert.vlm.model." in name and
                       (".text_model.layers." in name or ".connector.modality_projection.proj." in name))
            parameter.requires_grad_(allowed)
        if parameter.requires_grad:
            if "lora_" not in name:
                raise ValueError(f"Base parameter unexpectedly trainable: {name}")
            records.append({"name": name, "shape": list(parameter.shape), "parameters": parameter.numel()})
    if not records:
        raise ValueError("No trainable LoRA branches for the requested scope")
    return {"scope": scope, "trainable_tensors": len(records),
            "trainable_parameters": sum(row["parameters"] for row in records),
            "parameters": records}
