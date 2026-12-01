"""Competition evaluation: SmolVLA on LIBERO with camera fault injection.

Implements the exact competition protocol:
  - Scenario 1: both cameras normal            -> 20 episodes (init states 0..19)
  - Scenario 2: main camera (observation.images.image / agentview) fault
                episodes 0-9: full zero image, episodes 10-19: first-frame frozen
  - Scenario 3: wrist camera (observation.images.image2 / robot0_eye_in_hand) fault
                episodes 0-9: full zero image, episodes 10-19: first-frame frozen
  - policy seed 42, max 500 steps per episode
  - Score = 100 * (0.4 * SR_clean + 0.6 * (SR_main + SR_wrist) / 2)

Usage:
  python scripts/eval_libero_faults.py --policy.path models/smolvla_base
  python scripts/eval_libero_faults.py --policy.path outputs/train/.../pretrained_model \
      --scenario all --episodes 20
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# --- must be set before importing libero / mujoco / lerobot ---
os.environ.setdefault("MUJOCO_GL", "glfw")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "data/hf"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.libero import LiberoEnv
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla import modeling_smolvla as flow_matching
from lerobot.processor.env_processor import LiberoProcessorStep
from libero.libero import benchmark
from camera_health_policy import CameraHealthPolicy
from action_sampling_policy import ActionSamplingPolicy
from grasp_recovery import EmptyGraspRecovery, flush_policy_actions
from gripper_hysteresis import GripperHysteresis

LOCAL_DATASET_ROOT = os.environ.get("DCU_DATASET_ROOT", str(PROJECT_ROOT / "data/libero_local"))
# dataset camera keys -> smolvla_base pretraining camera keys (subset is allowed)
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}

COMPETITION_TASK_ID = 9  # libero_10: KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy.path", default=str(PROJECT_ROOT / "models/smolvla_base"))
    p.add_argument("--scenario", default="all", choices=["all", "clean", "image", "image2"])
    p.add_argument("--scenario-order", nargs=3, choices=("clean", "image", "image2"), default=None,
                   help="optional permutation for all three scenarios; every episode keeps its own seed/reset")
    p.add_argument("--initial-state-ids", nargs="+", type=int, default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task-id", type=int, default=COMPETITION_TASK_ID)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--control-mode", default="relative")
    p.add_argument("--out", default=None, help="path to save the JSON results")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-action-steps", type=int, default=None, help="actions executed before looking at cameras again")
    p.add_argument("--num-inference-steps", type=int, default=None,
                   help="flow-matching integration steps; defaults to the checkpoint setting")
    p.add_argument("--record-dir", type=Path, default=None, help="save camera video, keyframes and action/state traces")
    p.add_argument("--resume", action="store_true", help="continue an existing matching report without repeating completed episodes")
    p.add_argument("--camera-health", action="store_true", help="mask unhealthy cameras using image/state inputs only")
    p.add_argument("--camera-health-mode", choices=("mask", "zero"), default="mask")
    p.add_argument("--fault-adapter-path", type=Path, default=None,
                   help="select a separately trained LoRA head from input-only camera health")
    p.add_argument("--fault-num-inference-steps", type=int, default=1)
    p.add_argument("--fault-n-action-steps", type=int, default=None)
    p.add_argument("--adapter-startup", choices=("clean", "fault"), default="clean")
    p.add_argument("--fault-input-mode", choices=("raw", "zero"), default="raw")
    p.add_argument("--action-sampling", choices=("zero", "mean"), default=None,
                   help="experimental chunk sampling; defaults to checkpoint's ordinary sampling")
    p.add_argument("--action-samples", type=int, default=4)
    p.add_argument("--empty-grasp-recovery", action="store_true")
    p.add_argument("--grasp-gap", type=float, default=0.01)
    p.add_argument("--grasp-close-frames", type=int, default=8)
    p.add_argument("--grasp-open-steps", type=int, default=10)
    p.add_argument("--grasp-max-retries", type=int, default=3)
    p.add_argument("--grasp-return-to-attempt", action="store_true")
    p.add_argument("--grasp-return-max-steps", type=int, default=60)
    p.add_argument("--grasp-return-clearance", type=float, default=0.02)
    p.add_argument("--grasp-retry-num-inference-steps", type=int, default=None)
    p.add_argument("--gripper-hysteresis", action="store_true")
    p.add_argument("--gripper-close-threshold", type=float, default=0.25)
    p.add_argument("--gripper-open-threshold", type=float, default=-0.1)
    p.add_argument("--grasp-phase-feedback", action="store_true")
    p.add_argument("--grasp-transport-action-steps", type=int, default=10)
    p.add_argument("--grasp-hold-frames", type=int, default=8)
    p.add_argument("--grasp-phase-gap-min", type=float, default=.015)
    p.add_argument("--grasp-phase-gap-max", type=float, default=.060)
    args = p.parse_args()
    if not 1 <= args.episodes <= 20 or not 1 <= args.max_steps <= 500:
        p.error("episodes must be 1..20 and max-steps must be 1..500")
    if args.scenario != "clean" and args.episodes % 2:
        p.error("fault scenarios require an even episode count to balance black/freeze")
    if args.scenario_order is not None and (args.scenario != "all" or len(set(args.scenario_order)) != 3):
        p.error("scenario-order requires all scenarios exactly once")
    if args.n_action_steps is not None and not 1 <= args.n_action_steps <= 50:
        p.error("n-action-steps must be 1..50")
    if args.num_inference_steps is not None and not 1 <= args.num_inference_steps <= 100:
        p.error("num-inference-steps must be 1..100")
    if not 1 <= args.action_samples <= 16:
        p.error("action-samples must be 1..16")
    if not 1 <= args.fault_num_inference_steps <= 100:
        p.error("fault-num-inference-steps must be 1..100")
    if args.fault_n_action_steps is not None and not 1 <= args.fault_n_action_steps <= 50:
        p.error("fault-n-action-steps must be 1..50")
    if args.fault_adapter_path is not None and (args.camera_health or args.action_sampling
                                               or args.grasp_retry_num_inference_steps is not None):
        p.error("adapter selection currently requires ordinary inputs/sampling and no recovery integration override")
    if (not 0 < args.grasp_gap < 0.08 or not 1 <= args.grasp_close_frames <= 100
            or not 1 <= args.grasp_open_steps <= 100 or not 1 <= args.grasp_max_retries <= 5):
        p.error("invalid empty-grasp recovery settings")
    if (not 1 <= args.grasp_return_max_steps <= 150 or not 0 <= args.grasp_return_clearance <= 0.1
            or args.grasp_return_to_attempt and not args.empty_grasp_recovery):
        p.error("return recovery needs --empty-grasp-recovery and valid budget/clearance")
    if args.grasp_retry_num_inference_steps is not None and (
            not args.empty_grasp_recovery or not 1 <= args.grasp_retry_num_inference_steps <= 100):
        p.error("retry sampling needs recovery and 1..100 integration steps")
    if not -1 <= args.gripper_open_threshold <= 0 <= args.gripper_close_threshold <= 1 or args.gripper_open_threshold >= args.gripper_close_threshold:
        p.error("invalid gripper hysteresis thresholds")
    if (not 1<=args.grasp_transport_action_steps<=50 or not 1<=args.grasp_hold_frames<=100
            or not 0<args.grasp_phase_gap_min<args.grasp_phase_gap_max<.08):
        p.error("invalid physical grasp-phase feedback settings")
    if args.initial_state_ids is not None and (len(args.initial_state_ids) != args.episodes or len(set(args.initial_state_ids)) != args.episodes or any(i < 0 or i >= 20 for i in args.initial_state_ids)):
        p.error("Explicit initial states must be unique, within0..19, and match episode count")
    return args


def inject_fault(obs: dict, camera_key: str, mode: str, frozen: np.ndarray | None) -> np.ndarray:
    """Apply fault to obs['pixels'][camera_key] in-place. Returns the frozen frame."""
    if mode == "zero":
        obs["pixels"][camera_key] = np.zeros_like(obs["pixels"][camera_key])
        return frozen
    if mode == "freeze":
        if frozen is None:
            return obs["pixels"][camera_key].copy()
        obs["pixels"][camera_key] = frozen.copy()
        return frozen
    raise ValueError(mode)


def _batchify_robot_state(batch: dict) -> None:
    """Add the batch dimension to nested robot_state leaves (single env -> unbatched)."""
    rs = batch.get("observation.robot_state")
    if rs is None:
        return

    def _walk(node):
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if hasattr(node, "ndim"):
            return node.unsqueeze(0) if node.ndim <= 2 else node
        return node

    batch["observation.robot_state"] = _walk(rs)


def read_resume_report(path, expected, scenarios):
    report = json.loads(path.read_text(encoding="utf-8"))
    keys = ("policy_path", "device", "episodes_per_scenario", "max_steps", "policy_seed", "suite",
            "task_id", "control_mode", "init_state_ids", "n_action_steps", "chunk_size")
    for key in keys:
        if report["metadata"].get(key) != expected[key]:
            raise ValueError(f"Cannot resume with different {key}")
    # Reports predating this field used the fixed SmolVLA default of ten steps.
    if report["metadata"].get("num_inference_steps", 10) != expected.get("num_inference_steps", 10):
        raise ValueError("Cannot resume with different num_inference_steps")
    if report["metadata"].get("camera_health") != expected.get("camera_health"):
        raise ValueError("Cannot resume with different camera health policy")
    if report["metadata"].get("action_sampling") != expected.get("action_sampling"):
        raise ValueError("Cannot resume with different action sampling policy")
    if report["metadata"].get("grasp_recovery") != expected.get("grasp_recovery"):
        raise ValueError("Cannot resume with different grasp recovery policy")
    if report["metadata"].get("gripper_hysteresis") != expected.get("gripper_hysteresis"):
        raise ValueError("Cannot resume with different gripper hysteresis")
    if report["metadata"].get("adapter_selection") != expected.get("adapter_selection"):
        raise ValueError("Cannot resume with different camera adapter selection")
    if report["metadata"].get("grasp_phase_feedback") != expected.get("grasp_phase_feedback"):
        raise ValueError("Cannot resume with different grasp-phase feedback")
    if report["metadata"].get("scenario_order") != expected.get("scenario_order"):
        raise ValueError("Cannot resume with different scenario order")
    if report["metadata"].get("environment_lifecycle") != expected.get("environment_lifecycle"):
        raise ValueError("Cannot resume with different environment lifecycle")
    for key in ("adapter_sha256", "evaluation_script_sha256", "flow_matching_source_sha256"):
        recorded = report["metadata"].get(key)
        if recorded is not None and recorded != expected.get(key):
            raise ValueError(f"Cannot resume with different {key}")
    if not set(report["per_episode"]).issubset(scenarios):
        raise ValueError("Cannot resume with different scenarios")
    for scenario, outcomes in report["per_episode"].items():
        details = report["episode_details"][scenario]
        if len(outcomes) != len(details) or len(outcomes) > expected["episodes_per_scenario"]:
            raise ValueError("Incomplete or excessive episode records")
        if [item["init_state_id"] for item in details] != expected["init_state_ids"][:len(outcomes)]:
            raise ValueError("Completed initial states must be a consecutive prefix")
        if [item["success"] for item in details] != outcomes:
            raise ValueError("Episode outcomes disagree with details")
    return report


def run_episode(env, policy, preprocessor, postprocessor, libero_step, camera_key, mode, max_steps, seed,
                record_path=None, recovery=None, gripper=None, phase_feedback=None):
    initial_integration_steps = policy.config.num_steps
    initial_action_steps = getattr(policy.config, "n_action_steps", None)
    try:
        return _run_episode(env, policy, preprocessor, postprocessor, libero_step, camera_key, mode,
                            max_steps, seed, record_path, recovery, gripper, phase_feedback)
    finally:
        # A recovery-triggered sampler change must never leak into the next
        # initial state, including when video saving or simulation raises.
        policy.config.num_steps = initial_integration_steps
        if initial_action_steps is not None:
            policy.config.n_action_steps = initial_action_steps


def _run_episode(env, policy, preprocessor, postprocessor, libero_step, camera_key, mode, max_steps, seed,
                 record_path=None, recovery=None, gripper=None, phase_feedback=None):
    # Reset policy randomness for every initial state, including across models.
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    policy.reset()
    if recovery is not None:
        recovery.reset()
    if gripper is not None:
        gripper.reset()
    if phase_feedback is not None:
        phase_feedback.reset()
    obs, info = env.reset(seed=seed)
    # Diagnostics captured before image injection and before image0.4.4 terminal autoreset.
    # This dictionary is never included in observations or passed to the policy.
    env._evaluation_initial_snapshot = {
        "property_sampler_count": len(env._env.env.object_property_initializers),
        "model_body_pos_sha256": hashlib.sha256(env._env.sim.model.body_pos.tobytes()).hexdigest(),
        "sim_state_sha256": hashlib.sha256(env._env.get_sim_state().tobytes()).hexdigest(),
        "camera_sha256": {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in obs["pixels"].items()},
    }
    frozen = None
    if camera_key is not None and mode == "freeze":
        frozen = obs["pixels"][camera_key].copy()
    t = 0
    frames, trace = [], []
    for t in range(max_steps):
        if camera_key is not None:
            obs["pixels"][camera_key] = (
                np.zeros_like(obs["pixels"][camera_key]) if mode == "zero" else frozen.copy()
            )
        batch = preprocess_observation(obs)
        batch["task"] = [env.task_description]
        _batchify_robot_state(batch)
        batch = libero_step.observation(batch)
        state = (batch["observation.state"][0].tolist()
                 if record_path is not None or recovery is not None or phase_feedback is not None else None)
        if record_path is not None:
            if t % 5 == 0:
                cameras = [(batch[f"observation.images.{key}"][0].permute(1, 2, 0).numpy() * 255)
                           .clip(0, 255).astype(np.uint8) for key in ("image", "image2")]
                frames.append(np.concatenate(cameras, axis=1))
        batch = preprocessor(batch)
        with torch.inference_mode():
            action = policy.select_action(batch)
        proposed_integration_steps = policy.config.num_steps
        proposed_action_steps = policy.config.n_action_steps
        action = postprocessor(action)
        physical_action = action.squeeze(0).cpu().numpy()
        proposed_action = (physical_action.tolist()
                           if recovery is not None or gripper is not None or phase_feedback is not None else None)
        gripper_step = None
        if gripper is not None:
            previous_filtered = gripper.filtered_proposals
            physical_action = gripper.filter(physical_action)
            gripper_step = {"proposal_filtered": gripper.filtered_proposals > previous_filtered,
                            "filtered_command": gripper.command}
        recovery_step = None
        if recovery is not None:
            previous_overrides = recovery.overridden_steps
            previous_retries = recovery.retries
            physical_action, needs_flush = recovery.filter(state, physical_action)
            if recovery.retries > previous_retries and recovery.retry_num_inference_steps is not None:
                policy.config.num_steps = recovery.retry_num_inference_steps
            if needs_flush:
                flush_policy_actions(policy)
            recovery_step = {"action_overridden": recovery.overridden_steps > previous_overrides,
                             "queue_flushed": needs_flush, "retries": recovery.retries,
                             "mode": recovery.last_mode}
        if gripper is not None:
            gripper.synchronize(physical_action)
            gripper_step["actual_command"] = gripper.command
        phase_step = None
        if phase_feedback is not None:
            triggered_now = phase_feedback.observe(state, physical_action)
            changed = triggered_now and policy.config.n_action_steps != phase_feedback.transport_action_steps
            if triggered_now:
                previous_interval = policy.config.n_action_steps
                policy.config.n_action_steps = phase_feedback.transport_action_steps
                if changed:
                    flush_policy_actions(policy)
                phase_feedback.event.update(previous_n_action_steps=previous_interval,
                                            new_n_action_steps=policy.config.n_action_steps, queue_flushed=changed)
            phase_step = {"criterion_triggered_now": triggered_now, "queue_flushed": changed,
                          "next_n_action_steps": policy.config.n_action_steps}
        if record_path is not None:
            trace.append({"step": t, "state": state, "action": physical_action.tolist()})
            if recovery is not None or gripper is not None or phase_feedback is not None:
                trace[-1].update(policy_proposed_action=proposed_action,
                                 policy_num_inference_steps=proposed_integration_steps,
                                 policy_n_action_steps=proposed_action_steps)
            if recovery is not None:
                trace[-1]["grasp_recovery"] = recovery_step
            if gripper is not None:
                trace[-1]["gripper_hysteresis"] = gripper_step
            if phase_feedback is not None:
                trace[-1]["grasp_phase_feedback"] = phase_step
            if hasattr(policy, "switch_event"):
                trace[-1]["adapter_selection"] = {"active_adapter": policy.active_adapter,
                                                  "num_inference_steps": proposed_integration_steps,
                                                  "n_action_steps": proposed_action_steps,
                                                  "switch_event": policy.switch_event}
        obs, reward, terminated, truncated, info = env.step(physical_action)
        if info.get("is_success", False):
            break
        if terminated or truncated:
            break
    if record_path is not None:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw
        record_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(record_path.with_suffix(".mp4")), frames, fps=4, macro_block_size=1)
        trace_path = record_path.with_suffix(".json")
        trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        selected = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
        sheet = Image.new("RGB", (512, len(selected) * 276), "white")
        draw = ImageDraw.Draw(sheet)
        for row, frame_id in enumerate(selected):
            draw.text((5, row * 276), f"step {frame_id * 5} | main / wrist", fill="black")
            sheet.paste(Image.fromarray(frames[frame_id]), (0, row * 276 + 20))
        sheet.save(record_path.with_suffix(".jpg"))
    return bool(info.get("is_success", False)), t + 1



def load_image_compatible_config(path):
    from dataclasses import fields
    raw = json.loads((Path(path) / "config.json").read_text())
    cfg = PreTrainedConfig.from_pretrained("D:/project/DCU/models/smolvla_base", local_files_only=True)
    known = {f.name for f in fields(cfg)}
    special = {"input_features", "output_features", "normalization_mapping", "type"}
    feature_class = type(next(iter(cfg.input_features.values())))
    feature_type = type(next(iter(cfg.input_features.values())).type)
    norm_type = type(next(iter(cfg.normalization_mapping.values())))
    unknown = sorted(set(raw) - known - special)
    # Local 0.6.1 checkpoints carry the same config without pretrained_revision; the
    # field is optional metadata, so accept either exact shape and reject anything else.
    if unknown not in ([], ["pretrained_revision"]):
        raise ValueError(f"Unexpected config fields: {unknown}")
    for key, value in raw.items():
        if key in known and key not in special:
            setattr(cfg, key, value)
    for key in ("input_features", "output_features"):
        setattr(cfg, key, {k: feature_class(type=feature_type(v["type"]), shape=v["shape"]) for k,v in raw[key].items()})
    cfg.normalization_mapping = {feature_type(k): norm_type(v) for k,v in raw["normalization_mapping"].items()}
    cfg.device, cfg.vlm_model_name, cfg.load_vlm_weights = "cuda", "D:/project/DCU/data/hf/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467", False
    return cfg


def load_image_compatible_policy(cfg, path):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from peft import PeftModel
    from dual_adapter_loading import verify_loaded_adapter
    base = SmolVLAPolicy.from_pretrained("D:/project/DCU/models/smolvla_base", config=cfg, local_files_only=True, strict=True)
    policy = PeftModel.from_pretrained(base, str(path), is_trainable=False).to(cfg.device).eval()
    print("REMOTE_ADAPTER_LOAD_AUDIT", json.dumps(verify_loaded_adapter(policy,path,"default")),flush=True)
    return policy


def main():
    args = parse_args()
    from vision_position_compat import install_training_vision_positions
    vision_compat = install_training_vision_positions()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    policy_path = args.__dict__["policy.path"]
    print(f"[eval] loading policy: {policy_path}")
    policy_cfg = load_image_compatible_config(policy_path)
    policy_cfg.device = args.device
    policy_cfg.pretrained_path = policy_path  # PEFT: must point at the adapter dir
    if args.n_action_steps is not None:
        policy_cfg.n_action_steps = args.n_action_steps
    if args.num_inference_steps is not None:
        policy_cfg.num_steps = args.num_inference_steps
    if args.grasp_phase_feedback and args.grasp_transport_action_steps>policy_cfg.chunk_size:
        raise ValueError("Transport action interval exceeds prediction horizon")
    policy = load_image_compatible_policy(policy_cfg, policy_path)
    policy.eval()
    adapter_selection = None
    if args.fault_adapter_path is not None:
        from camera_adapter_policy import CameraAdapterPolicy
        from dual_adapter_loading import load_fault_adapter
        load_audit = load_fault_adapter(policy, policy_path, args.fault_adapter_path)
        policy = CameraAdapterPolicy(policy, clean_steps=policy_cfg.num_steps,
                                     fault_steps=args.fault_num_inference_steps,
                                     clean_action_steps=policy_cfg.n_action_steps,
                                     fault_action_steps=args.fault_n_action_steps,
                                     startup=args.adapter_startup, fault_input_mode=args.fault_input_mode,
                                     fault_sha256=load_audit["fault_sha256"])
        adapter_selection = {**policy.configuration, "load_audit": load_audit,
                             "detector_source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/camera_health_policy.py").read_bytes()).hexdigest()}
    action_sampling = None
    if args.action_sampling:
        policy = ActionSamplingPolicy(policy, args.action_sampling, args.action_samples)
        action_sampling = {**policy.configuration,
                           "source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/action_sampling_policy.py").read_bytes()).hexdigest()}
    if args.camera_health:
        policy = CameraHealthPolicy(policy, mode=args.camera_health_mode)
    assert policy.config.num_steps == policy_cfg.num_steps
    print(f"[eval] integration steps: {policy.config.num_steps}; action execution steps: {policy.config.n_action_steps}")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg, policy_path,
        preprocessor_overrides={"device_processor": {"device": args.device}, "tokenizer_processor": {"tokenizer_name": "D:/project/DCU/data/hf/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"}},
    )
    libero_step = LiberoProcessorStep()
    recovery = (EmptyGraspRecovery(args.grasp_gap, args.grasp_close_frames,
                                  args.grasp_open_steps, args.grasp_max_retries,
                                  return_to_attempt=args.grasp_return_to_attempt,
                                  return_max_steps=args.grasp_return_max_steps,
                                  return_clearance=args.grasp_return_clearance,
                                  retry_num_inference_steps=args.grasp_retry_num_inference_steps)
                if args.empty_grasp_recovery else None)
    gripper = (GripperHysteresis(args.gripper_close_threshold, args.gripper_open_threshold)
               if args.gripper_hysteresis else None)
    phase_feedback = None
    if args.grasp_phase_feedback:
        from grasp_phase_feedback import GraspPhaseFeedback
        phase_feedback = GraspPhaseFeedback(args.grasp_transport_action_steps,args.grasp_hold_frames,
                                            args.grasp_phase_gap_min,args.grasp_phase_gap_max)

    try:
        from software_render_context import install_software_egl_context
    except ImportError:
        # Server-only software EGL bridge (DCU has no display GPU); this CUDA host
        # renders through its own driver, so no bridge is installed.
        render_bridge = None
    else:
        render_bridge = install_software_egl_context()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    env = LiberoEnv(
        task_suite=suite,
        task_id=args.task_id,
        task_suite_name=args.suite,
        episode_length=args.max_steps,
        obs_type="pixels_agent_pos",
        init_states=True,
        control_mode=args.control_mode,
    )
    print(f"[eval] task: {env.task} | '{env.task_description}' | init states: {len(env._init_states)}")

    scenarios = {
        "clean": (None, None),
        "image": ("image", "fault"),  # main camera (agentview)
        "image2": ("image2", "fault"),  # wrist camera (robot0_eye_in_hand)
    }
    if args.scenario != "all":
        scenarios = {k: v for k, v in scenarios.items() if k == args.scenario}
    elif args.scenario_order is not None:
        scenarios = {key: scenarios[key] for key in args.scenario_order}

    results = {}
    episode_details = {}
    out_path = Path(args.out) if args.out else PROJECT_ROOT / "outputs/eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "policy_path": str(Path(policy_path).resolve()), "device": args.device,
        "episodes_per_scenario": args.episodes, "max_steps": args.max_steps,
        "scenario_order": list(scenarios),
        "environment_lifecycle": "fresh_native_per_episode",
        "policy_seed": args.seed, "suite": args.suite, "task_id": args.task_id,
        "control_mode": args.control_mode, "init_state_ids": args.initial_state_ids or list(range(args.episodes)),
        "n_action_steps": policy_cfg.n_action_steps, "chunk_size": policy_cfg.chunk_size,
        "num_inference_steps": policy_cfg.num_steps,
        "action_sampling": action_sampling,
        "adapter_selection": adapter_selection,
        "grasp_phase_feedback": ({**phase_feedback.configuration,
                                  "source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/grasp_phase_feedback.py").read_bytes()).hexdigest()}
                                 if phase_feedback is not None else None),
        "grasp_recovery": ({**recovery.configuration,
                            "source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/grasp_recovery.py").read_bytes()).hexdigest()}
                           if recovery is not None else None),
        "gripper_hysteresis": ({**gripper.configuration,
                                "source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/gripper_hysteresis.py").read_bytes()).hexdigest()}
                               if gripper is not None else None),
        "adapter_sha256": (hashlib.sha256((Path(policy_path) / "adapter_model.safetensors").read_bytes()).hexdigest()
                           if (Path(policy_path) / "adapter_model.safetensors").is_file() else None),
        "camera_health": ({**policy.configuration,
                           "source_sha256": hashlib.sha256((PROJECT_ROOT / "scripts/camera_health_policy.py").read_bytes()).hexdigest()}
                          if args.camera_health else None),
        "fault_schedule": "explicit IDs0..9 zero/10..19 freeze" if args.initial_state_ids is not None else "first half zero; second half first-frame freeze",
        "full_protocol": (args.scenario == "all" and args.episodes == 20 and args.max_steps == 500
                          and args.seed == 42 and args.suite == "libero_10" and args.task_id == 9
                          and args.control_mode == "relative" and args.initial_state_ids is None),
        "platform": os.name, "torch": torch.__version__, "hip": torch.version.hip, "runtime_compatibility": "image LeRobot0.4.4; manual strict base+PEFT loader; original processors; software EGL bridge", "render_context_bridge": render_bridge, "vision_compatibility": vision_compat,
        "flow_matching_source_sha256": hashlib.sha256(Path(flow_matching.__file__).read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    previous_elapsed = 0
    if args.resume:
        previous = read_resume_report(out_path, metadata, scenarios)
        results = previous["per_episode"]
        episode_details = previous["episode_details"]
        previous_elapsed = previous["elapsed_seconds"]
        metadata["resumed_from"] = {"episodes_completed": {k: len(v) for k, v in results.items()},
                                     "metadata": previous["metadata"]}
    def save_results(complete=False):
        summary = {key: float(np.mean(values)) for key, values in results.items() if values}
        score = None
        if complete and all(key in summary for key in ("clean", "image", "image2")):
            score = 100 * (0.4 * summary["clean"] + 0.3 * summary["image"] + 0.3 * summary["image2"])
        by_fault = {}
        for key, episodes in episode_details.items():
            by_fault[key] = {}
            for mode in {ep["fault_mode"] for ep in episodes}:
                selected = [ep for ep in episodes if ep["fault_mode"] == mode]
                by_fault[key][mode] = {"successes": sum(ep["success"] for ep in selected), "episodes": len(selected)}
        report = {"per_episode": results, "episode_details": episode_details, "summary": summary,
                  "by_fault_mode": by_fault, "score": score, "complete": complete,
                  "metadata": metadata, "elapsed_seconds": previous_elapsed + time.time() - t0}
        temporary = out_path.with_suffix(out_path.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(out_path)
        return report
    t0 = time.time()
    try:
        for name, (camera_key, _) in scenarios.items():
            results.setdefault(name, [])
            episode_details.setdefault(name, [])
            for ep in range(len(results[name]), args.episodes):
                # Image0.4.4 constructs eagerly and cannot reset a closed wrapper.
                # Create an entirely new native object; do not patch LIBERO sampling.
                env.close()
                np.random.seed(args.seed)
                env = LiberoEnv(task_suite=suite, task_id=args.task_id, task_suite_name=args.suite,
                                episode_length=args.max_steps, obs_type="pixels_agent_pos",
                                init_states=True, control_mode=args.control_mode)
                actual_id = args.initial_state_ids[ep] if args.initial_state_ids is not None else ep
                env.init_state_id = actual_id  # explicit internal pilot subset
                mode = None if camera_key is None else ("zero" if (actual_id < 10 if args.initial_state_ids is not None else ep < args.episodes // 2) else "freeze")
                started = time.time()
                ok, steps = run_episode(
                    env, policy, preprocessor, postprocessor, libero_step,
                    camera_key, mode, args.max_steps, args.seed,
                    args.record_dir / f"{name}_{ep:02d}" if args.record_dir is not None else None,
                    recovery,
                    gripper,
                    phase_feedback,
                )
                results[name].append(ok)
                episode_details[name].append({"init_state_id": actual_id, "fault_mode": mode or "normal",
                                              "success": ok, "steps": steps, "seconds": time.time() - started})
                episode_details[name][-1]["native_environment_audit"] = dict(env._evaluation_initial_snapshot)
                if args.camera_health:
                    episode_details[name][-1]["camera_health"] = policy.health.summary()
                if adapter_selection is not None:
                    episode_details[name][-1]["adapter_selection"] = policy.summary()
                if recovery is not None:
                    episode_details[name][-1]["grasp_recovery"] = recovery.summary()
                if gripper is not None:
                    episode_details[name][-1]["gripper_hysteresis"] = gripper.summary()
                if phase_feedback is not None:
                    episode_details[name][-1]["grasp_phase_feedback"] = phase_feedback.summary()
                print(f"[{name}] ep {ep:02d} ({mode or 'normal'}): {'SUCCESS' if ok else 'FAIL'} @ {steps} steps")
                save_results()
    finally:
        env.close()
    report = save_results(complete=True)
    summary = report["summary"]
    print("\n===== RESULTS =====")
    for k, sr in summary.items():
        print(f"  SR_{k} = {sr:.3f} ({int(sr * args.episodes)}/{args.episodes})")
    if report["score"] is not None:
        label = "Full protocol score (local hardware)" if metadata["full_protocol"] else "Pilot score estimate"
        print(f"  {label}: {report['score']:.1f}")
    print(f"total wall time: {time.time() - t0:.0f}s")

    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
