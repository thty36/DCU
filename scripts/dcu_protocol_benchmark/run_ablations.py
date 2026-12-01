"""Run single-variable C01 inference ablations against the full official manifest."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent / 'protocol_c01_ns1_three_20261116'
sys.path.insert(0, str(FORMAL))
import diagnose_protocol as engine

import torch


EXTRA = {'phase_ns', 'early_freeze', 'grip_hold'}
PARENT_PLAN = engine.full60_plan
CASE = None
LIVE_OBS = None
PREPROCESSOR = None


def plan(cases, variants):
    if any(len(changes) != 1 for changes in variants.values()):
        raise RuntimeError('Change exactly one policy setting per candidate')
    plain = {name: {key: value for key, value in changes.items() if key not in EXTRA}
             for name, changes in variants.items()}
    rows = PARENT_PLAN(cases, plain)
    for row in rows:
        row['config'].update({key: value for key, value in variants[row['arm']].items() if key in EXTRA})
    return rows


class AblationPolicy(engine.DiagnosticPolicy):
    def reset(self):
        super().reset()
        self.control_step = 0
        self.pending = None
        self.current_bad = {}
        self.close_height = None
        self.transport = False
        self.open_streak = 0
        self.suppressed_opens = 0

    def note_health(self, batch, step):
        self.current_bad = self.health.update(batch)
        if self.current_bad and self.pending is None:
            self.pending = {'detected_at_control_step': step, 'cameras': self.current_bad}

    def camera_policy(self, batch):
        if self.control_step == 0:
            self.note_health(batch, 0)
        if self.active == 'default' and self.pending:
            bad = self.pending['cameras']
            self.active = 'wrist' if set(bad) == {'observation.images.camera2'} else 'fault'
            self.detected_fault = {**self.pending, 'at_decision': self.control_step // self.config['K'],
                                   'switched_at_control_step': self.control_step}
            self.model.set_adapter(self.active)
            self.model.requires_grad_(False)
        if self.current_bad and self.active != 'default':
            batch = {**batch, **{key: torch.zeros_like(batch[key]) for key in self.current_bad}}
        return self.model.predict_action_chunk(batch)

    def predict_action_chunk(self, batch):
        if self.config.get('early_freeze'):
            return self.camera_policy(batch)
        # Both values and the phase transition rule are fixed when this diagnostic starts.
        if self.config.get('phase_ns'):
            self.model.config.num_steps = self.config['phase_ns'] if self.transport else self.config['NS']
        return super().predict_action_chunk(batch)

    def physical_output(self, post, action):
        value = super().physical_output(post, action)
        if self.config.get('grip_hold') and self.transport:
            proposed = float(value[..., 6].item())
            self.open_streak = self.open_streak + 1 if proposed < 0 else 0
            if 0 < self.open_streak <= 3:
                value = value.clone()
                value[..., 6] = 1.0
                self.suppressed_opens += 1
            if self.open_streak > 3:
                self.close_height = None
                self.transport = False
        return value

    def note_action(self, obs, action):
        fingers = obs['robot_state']['gripper']['qpos']
        self.observe_action(fingers, action)
        height = float(obs['robot_state']['eef']['pos'][2])
        if self.close_run and self.close_height is None:
            self.close_height = height
        if (self.close_run >= 8 and self.close_height is not None and height - self.close_height >= .03
                and .014 <= self.gap <= .065):
            self.transport = True
        if action[6] < 0:
            self.close_height = None
            self.transport = False


def initialize(suite, case, config):
    global LIVE_OBS
    raw, obs, audit = ORIGINAL_INITIALIZE(suite, case, config)
    LIVE_OBS = obs
    return raw, obs, audit


def processors(*args, **kwargs):
    global PREPROCESSOR
    pre, post = ORIGINAL_PROCESSORS(*args, **kwargs)
    PREPROCESSOR = pre
    return pre, post


def run_episode(suite, case, config, model, roles, clean):
    global CASE
    CASE = case
    result = ORIGINAL_EPISODE(suite, case, config, model, roles, clean)
    return result


@contextmanager
def record_rollout(raw, trace, policy):
    native = engine.protocol.native_step
    step_processor = engine.protocol.LiberoProcessorStep()
    mode = CASE['fault_type']
    camera = CASE['fault_camera'].rsplit('.', 1)[-1] if mode != 'none' else None
    frozen = LIVE_OBS['pixels'][camera].copy() if mode == 'freeze' else None

    def after_control(env, action):
        obs, done, success = native(env, action)
        policy.control_step += 1
        if policy.config.get('phase_ns') or policy.config.get('grip_hold'):
            policy.note_action(obs, action)
        if policy.config.get('early_freeze') and not (done or success) and policy.control_step < 500:
            pixels = obs['pixels'].copy()
            if mode == 'freeze':
                pixels[camera] = frozen.copy()
            elif mode == 'zero':
                pixels[camera] = pixels[camera] * 0
            batch = engine.protocol.preprocess_observation({**obs, 'pixels': pixels})
            batch['task'] = [raw.task_description]
            engine.protocol._batchify_robot_state(batch)
            policy.note_health(PREPROCESSOR(step_processor.observation(batch)), policy.control_step)
        trace.record(policy.control_step, obs, action)
        return obs, done, success

    with patch.object(engine.protocol, 'native_step', after_control), patch.object(engine.protocol, 'K', policy.config['K']):
        yield
    trace.summary['suppressed_opens'] = policy.suppressed_opens


ORIGINAL_INITIALIZE = engine.initialize
ORIGINAL_PROCESSORS = engine.make_pre_post_processors
ORIGINAL_EPISODE = engine.run_episode


def main():
    recipe = ROOT / 'confirmation.json'
    manifest = {'recipe_sha256': engine.sha(recipe), 'ablation_sha256': engine.sha(Path(__file__)),
                'engine_sha256': engine.sha(FORMAL / 'diagnose_protocol.py')}
    engine.write_json(ROOT / 'ablation_manifest.json', manifest)
    engine.ROOT = ROOT
    engine.full60_plan = plan
    engine.DiagnosticPolicy = AblationPolicy
    engine.record_rollout = record_rollout
    engine.run_episode = run_episode
    engine.initialize = initialize
    engine.make_pre_post_processors = processors
    engine.main()
    report = json.loads((ROOT / 'diagnosis.json').read_text())
    passed = [name for name, score in report['scores'].items() if score['C'] >= 15 and score['score'] > 58]
    engine.write_json(ROOT / 'gate.json', {**manifest, 'scores': report['scores'], 'screened_in': passed})


if __name__ == '__main__':
    main()
