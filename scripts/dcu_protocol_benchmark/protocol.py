"""LIBERO case initialization, settling and fixed-interval control."""
import hashlib
import random
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from dual_legacy_eval_20261025 import (
    LiberoEnv, LiberoProcessorStep, _batchify_robot_state, preprocess_observation,
)


K = 10
SETTLE_STEPS = 10


class ModelError(Exception):
    """Inference or action processing failed after initializing the case."""


def start_env(suite, case):
    random.seed(int(case['env_seed']))
    np.random.seed(int(case['env_seed']))
    raw = LiberoEnv(task_suite=suite, task_id=int(case['task_id']), task_suite_name=case['suite'],
                    episode_length=int(case['max_control_steps']) + SETTLE_STEPS,
                    obs_type='pixels_agent_pos', control_mode='relative', init_states=True)
    raw.num_steps_wait = 0
    raw.init_state_id = int(case['init_state_id'])
    try:
        obs, _ = raw.reset(seed=int(case['env_seed']))
        return raw, obs
    except BaseException:
        raw.close()
        raise


def native_step(raw, action):
    obs, _, done, _ = raw._env.step(action)
    return raw._format_raw_obs(obs), bool(done), bool(raw._env.check_success())


def settle(raw, obs):
    inner = raw._env.env
    robot = inner.robots[0]
    ctl, gripper, sim = robot.controller, robot.gripper, inner.sim
    if raw._env.check_success() or not ctl.use_delta:
        raise RuntimeError('Invalid starting success or non-relative controller')
    state = obs['robot_state']
    xyz, mat = state['eef']['pos'].copy(), state['eef']['mat'].copy()
    fingers = state['gripper']['qpos'].copy()
    ids = [sim.model.actuator_name2id(name) for name in gripper.actuators]
    bounds = sim.model.actuator_ctrlrange[ids]
    targets = np.clip(fingers, bounds[:, 0], bounds[:, 1])
    gripper.current_action = (2 * targets - bounds.sum(axis=1)) / (bounds[:, 1] - bounds[:, 0])
    zero = np.zeros(7, np.float32)
    with patch.object(ctl, 'set_goal', partial(ctl.set_goal, set_pos=xyz, set_ori=mat)):
        for _ in range(SETTLE_STEPS):
            obs, done, success = native_step(raw, zero)
            if done or success:
                raise RuntimeError('Environment terminated during settling')
    after = obs['robot_state']
    after_fingers, after_xyz = after['gripper']['qpos'], after['eef']['pos']
    gap_delta = abs(abs(after_fingers[0] - after_fingers[1]) - abs(fingers[0] - fingers[1]))
    pose_delta = np.linalg.norm(after_xyz - xyz)
    audit = {'steps': SETTLE_STEPS, 'action': zero.tolist(), 'fingers_before_m': fingers.tolist(),
             'fingers_after_m': after_fingers.tolist(), 'gripper_targets': targets.tolist(),
             'gap_delta_mm': float(1000 * gap_delta), 'eef_delta_mm': float(1000 * pose_delta),
             'eef_goal_position_m': xyz.tolist(), 'eef_goal_rotation': mat.tolist(),
             'eef_after_position_m': after_xyz.tolist(), 'controller': type(ctl).__name__,
             'kp': np.asarray(ctl.kp).tolist(), 'kd': np.asarray(ctl.kd).tolist(),
             'output_min': np.asarray(ctl.output_min).tolist(), 'output_max': np.asarray(ctl.output_max).tolist(),
             'control_hz': inner.control_freq, 'physics_timestep_seconds': float(sim.model.opt.timestep),
             'passed': bool(gap_delta <= 0.5e-3 and pose_delta <= 2e-3)}
    return obs, audit


def rollout(raw, obs, case, policy, preprocessor, postprocessor):
    policy.reset()
    libero_step = LiberoProcessorStep()
    mode = case['fault_type']
    camera = None if mode == 'none' else case['fault_camera'].rsplit('.', 1)[-1]
    frozen = obs['pixels'][camera].copy() if mode == 'freeze' else None
    sim_rng = [random.getstate(), np.random.get_state()]
    seed = int(case['policy_seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    steps, success = 0, False
    decisions = []
    while steps < int(case['max_control_steps']) and not success:
        pixels = obs['pixels'].copy()
        if camera is not None:
            raw_image = pixels[camera]
            if raw_image.dtype != np.uint8 or raw_image.shape[-1] != 3:
                raise RuntimeError('Expected uint8 RGB camera input')
            pixels[camera] = np.zeros_like(raw_image) if mode == 'zero' else frozen.copy()
        batch = preprocess_observation({**obs, 'pixels': pixels})
        batch['task'] = [raw.task_description]
        _batchify_robot_state(batch)
        try:
            batch = preprocessor(libero_step.observation(batch))
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(batch)
            if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] < K or chunk.shape[2] != 7:
                raise ValueError(f'Unexpected model action shape {tuple(chunk.shape)}')
            if not torch.isfinite(chunk).all().item():
                raise ValueError('Non-finite model action')
        except Exception as error:
            raise ModelError(f'Inference at control step {steps}: {error}') from error
        decision = {'at_control_step': steps, 'chunk_length': int(chunk.shape[1]), 'adapter': policy.active,
                    'input_sha256': {key: hashlib.sha256(img.tobytes()).hexdigest() for key, img in pixels.items()}}
        if camera is not None:
            decision['fault_input_all_zero'] = not np.any(pixels[camera]).item()
        decisions.append(decision)
        for index in range(K):
            try:
                action = postprocessor(chunk[:, index]).squeeze(0).detach().cpu().numpy()
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise ValueError('Invalid action after postprocessing')
            except Exception as error:
                raise ModelError(f'Invalid action at control step {steps}: {error}') from error
            policy_rng = random.getstate(), np.random.get_state()
            random.setstate(sim_rng[0])
            np.random.set_state(sim_rng[1])
            try:
                obs, done, success = native_step(raw, action)
                sim_rng[:] = random.getstate(), np.random.get_state()
            finally:
                random.setstate(policy_rng[0])
                np.random.set_state(policy_rng[1])
            steps += 1
            if success or steps == int(case['max_control_steps']):
                break
            if done:
                raise RuntimeError(f'Environment terminated before control limit at step {steps}')
    return {'success': success, 'control_steps': steps, 'inference_calls': decisions,
            'detected_fault': policy.detected_fault}
