"""Validate complete competition reports before claiming fault improvement."""
import hashlib
import json
import math
from pathlib import Path

SCENARIOS = ("clean", "image", "image2")


def read_full_result(path):
    path = Path(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    metadata = result["metadata"]
    expected = {"episodes_per_scenario": 20, "max_steps": 500, "policy_seed": 42,
                "suite": "libero_10", "task_id": 9, "control_mode": "relative",
                "init_state_ids": list(range(20)), "full_protocol": True}
    if result["complete"] is not True or any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected a completed matching three-scenario competition report")
    horizon, interval = metadata["chunk_size"], metadata["n_action_steps"]
    integration = metadata.get("num_inference_steps", 10)
    if (any(type(v) is not int for v in (horizon, interval, integration)) or
            not 1 <= interval <= horizon <= 50 or not 1 <= integration <= 100):
        raise ValueError("Invalid inference settings")
    if set(result["per_episode"]) != set(SCENARIOS) or set(result["episode_details"]) != set(SCENARIOS):
        raise ValueError("All three scenarios are required")
    counts, modes = {}, {}
    for scenario in SCENARIOS:
        outcomes = result["per_episode"][scenario]
        details = result["episode_details"][scenario]
        if len(outcomes) != 20 or any(type(v) is not bool for v in outcomes) or len(details) != 20:
            raise ValueError("Each scenario requires twenty boolean outcomes and details")
        if [row["init_state_id"] for row in details] != list(range(20)):
            raise ValueError("Official initial states must each occur once, in order")
        if [row["success"] for row in details] != outcomes:
            raise ValueError("Outcome/detail mismatch")
        expected_modes = ["normal"] * 20 if scenario == "clean" else ["zero"] * 10 + ["freeze"] * 10
        if [row["fault_mode"] for row in details] != expected_modes:
            raise ValueError("Incorrect black/freeze schedule or camera scenario")
        if any(type(row["steps"]) is not int or not 1 <= row["steps"] <= 500 for row in details):
            raise ValueError("Invalid episode control-step count")
        counts[scenario] = sum(outcomes)
        modes[scenario] = {mode: {"successes": sum(row["success"] for row in details if row["fault_mode"] == mode),
                                  "episodes": expected_modes.count(mode)} for mode in set(expected_modes)}
        if result["by_fault_mode"][scenario] != modes[scenario]:
            raise ValueError("Fault-mode totals disagree with individual episodes")
        if not math.isclose(result["summary"][scenario], counts[scenario] / 20, abs_tol=1e-9):
            raise ValueError("Scenario summary disagrees with individual episodes")
    score = 2 * counts["clean"] + 1.5 * (counts["image"] + counts["image2"])
    if result["score"] is None or not math.isclose(result["score"], score, abs_tol=1e-9):
        raise ValueError("Weighted score disagrees with individual episodes")
    checkpoint = Path(metadata["policy_path"]).resolve(strict=True)
    adapter_sha256 = hashlib.sha256((checkpoint / "adapter_model.safetensors").read_bytes()).hexdigest()
    if metadata.get("adapter_sha256") is not None and metadata["adapter_sha256"] != adapter_sha256:
        raise ValueError("Adapter changed since evaluation")
    from adapter_selection_result import validate_adapter_selection
    adapter_selection = validate_adapter_selection(metadata)
    return {"report": str(path.resolve()), "checkpoint": str(checkpoint), "counts": counts,
            "by_fault_mode": modes, "score": score,
            "fault_successes": counts["image"] + counts["image2"], "fault_episodes": 40,
            "fault_average": (counts["image"] + counts["image2"]) / 40,
            "adapter_sha256": adapter_sha256,
            "chunk_size": horizon, "n_action_steps": interval, "num_inference_steps": integration,
            "action_sampling": metadata.get("action_sampling"), "camera_health": metadata.get("camera_health"),
            "grasp_recovery": metadata.get("grasp_recovery"),
            "gripper_hysteresis": metadata.get("gripper_hysteresis"), "adapter_selection": adapter_selection,
            "grasp_phase_feedback": metadata.get("grasp_phase_feedback"),
            "environment_lifecycle": metadata.get("environment_lifecycle", "shared_native_hard_reset"),
            "flow_matching_source_sha256": metadata.get("flow_matching_source_sha256")}


def is_fault_improvement(candidate, baseline, minimum_clean=20):
    return (candidate.get("environment_lifecycle", "shared_native_hard_reset") ==
            baseline.get("environment_lifecycle", "shared_native_hard_reset")
            and candidate["counts"]["clean"] >= minimum_clean
            and candidate["fault_successes"] > baseline["fault_successes"]
            and candidate["score"] > baseline["score"] + 1e-9)
