"""Record a targeted C01 probe of grasp damping and open-before-lift recovery."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'protocol_empty_grasp_recovery_videos_20261117'))
import record_recovery_examples as video


SOURCE = video.candidate
BASE = SOURCE.base
ENGINE = BASE.engine
CASE_IDS = ('44', '45', '49', '53', '59', '05', '19', '22')
WRIST = 'observation.images.camera2'
SETTINGS = {'fixed_K': 10, 'xy_scale': .25, 'grasp_box_m': [[-.05, .06], [-.075, .025], [.96, 1.08]],
            'open_gap_mm': 70, 'lift_goal_m': .045, 'open_limit_steps': 20, 'lift_limit_steps': 20,
            'lift_tolerance_m': .002, 'lift_command_cap': .35, 'grasp_settled_gap_mm': [15, 26],
            'stable_delta_mm': .5, 'stable_steps': 3, 'empty_grasp': SOURCE.SETTINGS}


class DampedGrasp(SOURCE.EmptyRecoveryPolicy):
    def reset(self):
        super().reset()
        self.xyz = None
        self.stable_run = 0
        self.grasp_settled = False
        self.damped_steps = []
        self.adapter_changes = []

    def predict_action_chunk(self, batch):
        if self.reset_before_inference:
            self.model.reset()
            self.reset_before_inference = False
        bad = self.health.update(batch)
        if bad and self.detected_fault is None:
            self.detected_fault = {'at_decision': self.health.observations - 1, 'cameras': bad}
        faults = self.detected_fault['cameras'] if self.detected_fault else {}
        role = 'default'
        if set(faults) == {WRIST}:
            role = 'wrist' if self.held_proxy_seen else 'default'
        elif faults:
            role = 'fault'
        if role != self.active:
            self.model.set_adapter(role)
            self.model.requires_grad_(False)
            self.active = role
            self.adapter_changes.append({'step': self.control_step, 'head': role})
        if bad:
            batch = {**batch, **{key: torch.zeros_like(batch[key]) for key in bad}}
        self.model.config.num_steps = self.config['phase_ns'] if self.transport else self.config['NS']
        actions = self.model.predict_action_chunk(batch)
        if len(self.first_chunks) < 10:
            self.first_chunks.append(actions[0].detach().cpu().tolist())
        return actions

    def note_action(self, obs, action):
        previous_gap = self.gap
        self.xyz = tuple(float(x) for x in obs['robot_state']['eef']['pos'])
        self.height = self.xyz[2]
        BASE.AblationPolicy.note_action(self, obs, action)
        self.held_proxy_seen |= self.transport
        if self.recovery is not None:
            self.advance_recovery()
            return

        gap_mm = self.gap * 1000
        low, high = SETTINGS['grasp_settled_gap_mm']
        stable = (action[-1] > 0 and low <= gap_mm <= high and previous_gap is not None
                  and abs(self.gap - previous_gap) * 1000 <= SETTINGS['stable_delta_mm'])
        self.stable_run = self.stable_run + 1 if stable else 0
        self.grasp_settled = bool(self.close_run and (self.grasp_settled or self.stable_run >= SETTINGS['stable_steps']))
        cfg = SOURCE.SETTINGS
        self.low_gap_run = self.low_gap_run + 1 if action[-1] > 0 and gap_mm < cfg['empty_gap_mm'] else 0
        if (not self.held_proxy_seen and self.retries < cfg['max_retries']
                and cfg['minimum_close_steps'] <= self.close_run <= cfg['attempt_window_steps']
                and self.low_gap_run >= cfg['low_gap_steps']):
            self.recovery = {'trigger': self.control_step, 'stage': 'open', 'trigger_gap_mm': gap_mm}
            self.recovery_events.append(self.recovery)
            self.retries += 1
            self.low_gap_run = self.stable_run = 0
            self.grasp_settled = False

    def advance_recovery(self):
        event = self.recovery
        step = self.control_step
        stage = event['stage']
        if stage == 'open':
            if self.gap * 1000 >= SETTINGS['open_gap_mm']:
                event.update(stage='lift', opened_step=step, opened_gap_mm=self.gap * 1000, lift_origin_m=self.height)
            elif step - event['trigger'] >= SETTINGS['open_limit_steps']:
                event.update(stage='wait', outcome='open_timeout')
        elif stage == 'lift':
            lift = self.height - event['lift_origin_m']
            if lift >= SETTINGS['lift_goal_m'] - SETTINGS['lift_tolerance_m']:
                event.update(stage='wait', outcome='lift_reached')
            elif step - event['opened_step'] >= SETTINGS['lift_limit_steps']:
                event.update(stage='wait', outcome='lift_timeout')
        if event['stage'] == 'wait' and step % SETTINGS['fixed_K'] == 0:
            event.update(end=step, actual_lift_m=self.height - event.get('lift_origin_m', self.height),
                         final_gap_mm=self.gap * 1000)
            self.recovery = None
            self.reset_before_inference = True

    def physical_output(self, post, action):
        value = post(action)
        if self.recovery is not None:
            output = torch.zeros_like(value)
            output[..., 6] = -1
            if self.recovery['stage'] == 'lift':
                error = self.recovery['lift_origin_m'] + SETTINGS['lift_goal_m'] - self.height
                output[..., 2] = max(0, min(SETTINGS['lift_command_cap'], error / .05))
            return output
        in_box = self.xyz is not None and all(lo <= x <= hi for x, (lo, hi) in
                                              zip(self.xyz, SETTINGS['grasp_box_m'], strict=True))
        if (in_box and not self.held_proxy_seen and not self.grasp_settled
                and float(value[..., 6].item()) > 0 and self.close_run < SOURCE.SETTINGS['attempt_window_steps']):
            value = value.clone()
            value[..., :2] *= SETTINGS['xy_scale']
            self.damped_steps.append(self.control_step + 1)
        return value


@contextmanager
def record_telemetry(raw, trace, policy):
    data = trace.sim.data
    mug_id = trace.mug_id
    origin = data.body_xpos[mug_id].copy()
    upright = data.body_xmat[mug_id].reshape(3, 3)[:, 2].copy()
    frames = []
    original = trace.record

    def captured(step, obs, action):
        original(step, obs, action)
        delta = data.body_xpos[mug_id] - origin
        axis = data.body_xmat[mug_id].reshape(3, 3)[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(upright @ axis, -1, 1))))
        sides = set()
        for contact in data.contact[:data.ncon]:
            pair = (trace.geoms[int(contact.geom1)], trace.geoms[int(contact.geom2)])
            if any('white_yellow_mug' in name for name in pair):
                sides.update(i for i in (1, 2) if any(f'gripper0_finger{i}_' in name for name in pair))
        frames.append({'step': step, 'cup_xy_mm': float(np.linalg.norm(delta[:2])*1000), 'tilt_deg': tilt,
                       'cup_rise_mm': float(delta[2]*1000), 'both_fingers': len(sides) == 2,
                       'action_xyz': action[:3].tolist(), 'gripper': float(action[-1]), 'gap_mm': policy.gap * 1000})

    with patch.object(trace, 'record', captured), BASE.record_rollout(raw, trace, policy):
        yield
    trace.summary.update(empty_grasp_recovery=policy.recovery_events, damped_steps=policy.damped_steps,
                         adapter_changes=policy.adapter_changes, grasp_probe_frames=frames)


def summarize(result):
    frames = result['diagnostic']['grasp_probe_frames']
    streak = 0
    confirmed = None
    for frame in frames:
        held = frame['both_fingers'] and frame['cup_rise_mm'] >= 20
        streak = streak + 1 if held else 0
        if streak == 3:
            confirmed = frame['step'] - 2
            break
    approach = frames if confirmed is None else frames[:confirmed]
    tipped = next((r['step'] for r in approach if r['tilt_deg'] >= 35), None)
    return {'confirmed_lift': confirmed, 'first_tilt_35deg_before_hold': tipped,
            'peak_xy_mm_before_hold': round(max(r['cup_xy_mm'] for r in approach), 2),
            'peak_tilt_deg_before_hold': round(max(r['tilt_deg'] for r in approach), 2)}


def main():
    formal = json.loads((video.SOURCE / 'diagnosis.json').read_text())
    if formal['status'] != 'complete' or len(formal['results']) != 60:
        raise RuntimeError('Missing complete matched-config screen')
    selected = {row['case']['case_id']: row for row in formal['results'] if row['case']['case_id'] in CASE_IDS}
    if set(selected) != set(CASE_IDS):
        raise RuntimeError('Missing targeted official case rows')
    report_path = ROOT / 'probe_report.json'
    report = {'status': 'running', 'settings': SETTINGS, 'plan': CASE_IDS, 'results': []}
    ENGINE.write_json(report_path, report)
    try:
        suite, model, roles = video.load_frozen(formal)
        with patch.multiple(SOURCE, EmptyRecoveryPolicy=DampedGrasp, record_rollout=record_telemetry):
            for case_id in CASE_IDS:
                report['active'] = case_id
                ENGINE.write_json(report_path, report)
                row = selected[case_id]
                print('START', case_id, flush=True)
                temp = ROOT / f'case_{case_id}.partial.mp4'
                result = video.record(row, suite, model, roles, temp)
                destination = ROOT / f'case_{case_id}.mp4'
                temp.replace(destination)
                diagnostic = result['diagnostic']
                telemetry = ROOT / f'case_{case_id}.json'
                ENGINE.write_json(telemetry, result)
                report['results'].append({'case': row['case'], 'previous_success': row['success'],
                                          'success': result['success'], 'steps': result['control_steps'],
                                          'xy_damped_steps': len(diagnostic['damped_steps']),
                                          'recovery': diagnostic['empty_grasp_recovery'],
                                          'adapter_changes': diagnostic['adapter_changes'], **summarize(result),
                                          'video': destination.name, 'telemetry': telemetry.name})
                ENGINE.write_json(report_path, report)
                print('END', case_id, result['success'], flush=True)
        report.update(status='complete', active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(report_path, report)


if __name__ == '__main__':
    main()
