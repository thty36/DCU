"""Measure control and physical outcome without using simulator truth in policy decisions."""
from contextlib import contextmanager
from math import ceil
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np


def first_goal(goals, predicate):
    return next((step for name, step in goals.items() if name.split()[0] == predicate), None)


def latency(values):
    samples = sorted(item['inference_ms'] for item in values)
    return {'calls': len(samples), 'mean_ms': sum(samples)/len(samples),
            'p95_ms': samples[ceil(.95*len(samples))-1]}


class ObserveInference:
    def reset(self):
        super().reset()
        self.measured_decisions = []

    def predict_action_chunk(self, batch):
        started = perf_counter_ns()
        old_route = self.active
        config = self.config
        # Keep the trained policy's ten-action aggregation distance horizon, independent of execution K.
        self.config = {**config, 'K': 10}
        try:
            chunk = super().predict_action_chunk(batch)
        finally:
            self.config = config
        self.measured_decisions.append({'step': self.control_step, 'inference_start_ns': started,
                                        'adapter': self.active, 'switched': old_route != self.active})
        return chunk

    def physical_output(self, post, action):
        decision = self.measured_decisions[-1]
        # protocol.rollout has already validated the tensor using .item(), which synchronizes GPU work.
        if 'inference_start_ns' in decision:
            decision['inference_ms'] = (perf_counter_ns() - decision.pop('inference_start_ns')) / 1e6
        return super().physical_output(post, action)


def drops(frames):
    """Apply the separation and height-loss indicators from the earlier replay audit."""
    held, confirmed = [], []
    contact_step, peak, stable = None, 0., 0
    for row in frames:
        if row['in_oven']:
            break
        step, z, contact = row['step'], row['cup_lift_m'], row['finger_cup_contact']
        stable = stable + 1 if contact and z >= .02 and row['action'][6] > 0 else 0
        if stable == 3:
            held.append(step - 2)
            if contact_step is None:
                peak = z
        if not held or (confirmed and held[-1] <= confirmed[-1]):
            continue
        peak = max(peak, z)
        if contact:
            contact_step = step
        elif (contact_step is not None and step - contact_step >= 5 and peak - z >= .02
              and row['eef_cup_m'] >= .075 and row['transport_entered']):
            confirmed.append(step)
            contact_step = None
    return held, confirmed


@contextmanager
def trace(baseline, raw, episode, policy):
    record = episode.record
    frames = []
    entered = False

    def control_frame(step, obs, action):
        nonlocal entered
        record(step, obs, action)
        cup = episode.sim.data.body_xpos[episode.mug_id]
        eef = obs['robot_state']['eef']['pos']
        pairs = ((episode.geoms[int(c.geom1)], episode.geoms[int(c.geom2)])
                 for c in episode.sim.data.contact[:episode.sim.data.ncon])
        touching = any(any('white_yellow_mug' in name for name in pair) and any('finger' in name for name in pair)
                       for pair in pairs)
        entered |= policy.transport
        frames.append({'step': step, 'action': action.tolist(), 'transport': policy.transport,
                       'transport_entered': entered, 'cup_lift_m': float(cup[2] - episode.z_start),
                       'eef_cup_m': float(np.linalg.norm(eef-cup)), 'finger_cup_contact': touching,
                       'in_oven': any(value for name, value in episode.summary['final_goal'].items() if name.startswith('in '))})

    with patch.object(episode, 'record', control_frame), baseline.trace(raw, episode, policy):
        yield
    action = np.array([frame['action'] for frame in frames], dtype=np.float64)
    second_diff = np.linalg.norm(np.diff(action[:, :6], n=2, axis=0), axis=1)
    gripper = np.sign(action[:, 6])
    commanded = gripper[gripper != 0]
    holding, drop_steps = drops(frames)
    goals = episode.summary['first_goal_true']
    decisions = policy.measured_decisions
    folder = baseline.ablation.ROOT / 'telemetry'
    folder.mkdir(exist_ok=True)
    case_file = folder / f"case_{baseline.ablation.CASE['case_id']}.json"
    baseline.ENGINE.write_json(case_file, {'action_frames':frames, 'inference_decisions':decisions})
    episode.summary['causal_metrics'] = {
        't_route': next((row['step'] for row in decisions if row['switched']), None),
        't_first_contact': episode.summary['first_mug_contact'], 't_grasp_stable_proxy': next(iter(holding), None),
        't_transport_enter': next((row['step'] for row in frames if row['transport']), None),
        't_cup_in_oven': first_goal(goals, 'in'), 't_door_closed': first_goal(goals, 'close'),
        'gripper_flips': int(np.count_nonzero(np.diff(commanded))), 'transport_drop_count': len(drop_steps),
        'transport_drop_steps': drop_steps,
        'second_difference_motion_l2': {'mean': float(second_diff.mean()), 'p95': float(np.percentile(second_diff, 95))}
        if len(second_diff) else None,
        'inference': latency(decisions), 'telemetry': str(case_file), 'telemetry_sha256': baseline.ENGINE.sha(case_file),
    }
