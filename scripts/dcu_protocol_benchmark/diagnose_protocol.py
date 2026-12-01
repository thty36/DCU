"""Matched diagnostic runs for the b0154 LIBERO protocol. No training."""
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent / 'protocol_comparison_20261115/submission'
sys.path.insert(0, str(PACKAGE / 'scripts'))
sys.path.append(str(PACKAGE))

import numpy as np
import torch
from libero.libero import benchmark, get_libero_path

import protocol
from dual_adapter_loading import validate_adapter_pair, verify_loaded_adapter
from dual_legacy_eval_20261025 import load_image_compatible_config, load_image_compatible_policy, make_pre_post_processors
from run_comparison import verify_package
import run_comparison
from run_model import CSV_SHA, FixedChunkPolicy, TOKENIZER, sha, write_json
from software_render_context import install_software_egl_context
from vision_position_compat import install_training_vision_positions


NORMAL_IDS = (0, 1, 2, 4, 7, 10, 14, 18)
WRIST_IDS = (0, 1, 2, 6, 7, 14, 16, 17)
BASELINE = {'K': 10, 'NS': 10, 'legacy_open': False, 'fixed_seed42': False, 'normal_only': False, 'recovery': False,
            'wrist_default': False}
NORMAL = {'official': {}, 'legacy_open': {'legacy_open': True}, 'seed42': {'fixed_seed42': True}, 'K5': {'K': 5}}
WRIST = {'official': {}, 'NS1': {'NS': 1}, 'NS5': {'NS': 5}, 'normal_head': {'normal_only': True},
         'K5': {'K': 5}, 'recovery': {'recovery': True}}


class DiagnosticPolicy(FixedChunkPolicy):
    def __init__(self, model, roles, config):
        super().__init__(model, roles)
        self.config = config

    def reset(self):
        self.model.set_adapter('default')
        self.model.requires_grad_(False)
        super().reset()
        self.close_run = 0
        self.gap = None
        self.recovering = False
        self.retries = 0
        self.first_chunks = []

    def predict_action_chunk(self, batch):
        self.recovering = (self.config['recovery'] and self.close_run >= 8 and self.gap is not None and
                           self.gap < 0.01 and self.retries < 3)
        if self.recovering:
            self.retries += 1
        actions = self.predict_with_wrist_default(batch) if self.config['wrist_default'] else super().predict_action_chunk(batch)
        if len(self.first_chunks) < 10:
            self.first_chunks.append(actions[0].detach().cpu().tolist())
        return actions

    def predict_with_wrist_default(self, batch):
        bad = self.health.update(batch)
        if bad and self.detected_fault is None:
            self.detected_fault = {'at_decision': self.health.observations - 1, 'cameras': bad}
            if set(bad) != {'observation.images.camera2'}:
                self.active = 'fault'
                self.model.set_adapter(self.active)
                self.model.requires_grad_(False)
        if bad and self.active == 'fault':
            batch = {**batch, **{key: torch.zeros_like(batch[key]) for key in bad}}
        return self.model.predict_action_chunk(batch)

    def physical_output(self, post, action):
        physical = post(action)
        if self.recovering:
            physical = torch.zeros_like(physical)
            physical[..., -1] = -1
        return physical

    def observe_action(self, fingers, action):
        self.gap = abs(float(fingers[0] - fingers[1]))
        self.close_run = self.close_run + 1 if action[-1] > 0 else 0


class EpisodeTrace:
    """Ground-truth contacts and task predicates are logged outside the policy."""

    def __init__(self, raw, obs):
        self.inner = raw._env.env
        self.sim = self.inner.sim
        model = self.sim.model
        names = [str(model.body_id2name(i)) for i in range(model.nbody)]
        self.mug_id = next(i for i, name in enumerate(names) if 'white_yellow_mug' in name and name.endswith('_main'))
        self.geoms = [str(model.geom_id2name(i)).lower() for i in range(model.ngeom)]
        self.goals = self.inner.parsed_problem['goal_state']
        self.z_start = float(self.sim.data.body_xpos[self.mug_id][2])
        self.initial_fingers = obs['robot_state']['gripper']['qpos'].tolist()
        self.summary = {'first_close': None, 'first_mug_contact': None, 'first_mug_lift_2cm': None,
                        'mug_contact_steps': 0, 'max_mug_lift_m': 0.0, 'min_eef_mug_distance_m': None,
                        'first_goal_true': {}, 'final_goal': {}, 'first_50_actions': []}

    def record(self, step, obs, action):
        fingers = obs['robot_state']['gripper']['qpos']
        eef = obs['robot_state']['eef']['pos']
        mug = self.sim.data.body_xpos[self.mug_id]
        lift = float(mug[2] - self.z_start)
        distance = float(np.linalg.norm(eef - mug))
        summary = self.summary
        contacts = []
        for contact in self.sim.data.contact[:self.sim.data.ncon]:
            pair = [self.geoms[int(contact.geom1)], self.geoms[int(contact.geom2)]]
            if any('white_yellow_mug' in name for name in pair) and any('finger' in name for name in pair):
                contacts.append(pair)
        if step <= 50:
            summary['first_50_actions'].append({'step': step, 'action': action.tolist(), 'eef_m': eef.tolist(),
                                                'fingers_m': fingers.tolist(), 'mug_m': mug.tolist(), 'contacts': contacts})
        if action[-1] > 0 and summary['first_close'] is None:
            summary['first_close'] = step
        if contacts and summary['first_mug_contact'] is None:
            summary['first_mug_contact'] = step
        if lift >= 0.02 and summary['first_mug_lift_2cm'] is None:
            summary['first_mug_lift_2cm'] = step
        summary['mug_contact_steps'] += bool(contacts)
        summary['max_mug_lift_m'] = max(summary['max_mug_lift_m'], lift)
        minimum = summary['min_eef_mug_distance_m']
        summary['min_eef_mug_distance_m'] = distance if minimum is None else min(minimum, distance)
        for goal in self.goals:
            name = ' '.join(goal)
            truth = bool(self.inner._eval_predicate(goal))
            summary['final_goal'][name] = truth
            if truth:
                summary['first_goal_true'].setdefault(name, step)


@contextmanager
def record_rollout(raw, trace, policy):
    native_step = protocol.native_step
    step = 0

    def readback(env, action):
        nonlocal step
        if env is not raw:
            raise RuntimeError('Diagnostic trace attached to wrong environment')
        obs, done, success = native_step(env, action)
        step += 1
        policy.observe_action(obs['robot_state']['gripper']['qpos'], action)
        trace.record(step, obs, action)
        return obs, done, success

    with patch.object(protocol, 'native_step', readback), patch.object(protocol, 'K', policy.config['K']):
        yield


def initialize(suite, case, config):
    parameters = dict(case, env_seed='42') if config['fixed_seed42'] else case
    raw, obs = protocol.start_env(suite, parameters)
    try:
        if not config['legacy_open']:
            obs, audit = protocol.settle(raw, obs)
            if not audit['passed']:
                raise RuntimeError('Official stabilization failed')
            return raw, obs, audit
        before = obs['robot_state']['gripper']['qpos'].tolist()
        open_action = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        for _ in range(10):
            obs, done, success = protocol.native_step(raw, open_action)
            if done or success:
                raise RuntimeError('Legacy diagnostic initialization terminated')
        audit = {'steps': 10, 'action': open_action.tolist(), 'fingers_before_m': before,
                 'fingers_after_m': obs['robot_state']['gripper']['qpos'].tolist(), 'official': False}
        return raw, obs, audit
    except BaseException:
        raw.close()
        raise


def run_episode(suite, case, config, model, roles, clean):
    torch.cuda.synchronize()
    model.config.num_steps = config['NS']
    model.config.n_action_steps = config['K']
    policy = DiagnosticPolicy(model, {} if config['normal_only'] else roles, config)
    pre, post = make_pre_post_processors(
        model.config, str(clean), preprocessor_overrides={'device_processor': {'device': 'cuda'},
                                                        'tokenizer_processor': {'tokenizer_name': str(TOKENIZER)}})
    raw, obs, audit = initialize(suite, case, config)
    try:
        trace = EpisodeTrace(raw, obs)
        with record_rollout(raw, trace, policy):
            result = protocol.rollout(raw, obs, case, policy, pre, lambda action: policy.physical_output(post, action))
        return {**result, 'settling': audit, 'diagnostic': trace.summary, 'first_action_chunks': policy.first_chunks,
                'recovery_retries': policy.retries,
                'initial_gap_mm': 1000 * abs(trace.initial_fingers[0] - trace.initial_fingers[1])}
    finally:
        raw.close()


def make_plan(cases):
    plan = []
    for stage, scenario, ids, arms in (('normal', 'clean', NORMAL_IDS, NORMAL), ('wrist', 'wrist_fault', WRIST_IDS, WRIST)):
        for index, init_id in enumerate(ids):
            case = next(row for row in cases if int(row['init_state_id']) == init_id and row['condition'] == scenario)
            names = list(arms)
            shift = index % len(names)
            for arm in names[shift:] + names[:shift]:
                config = {**BASELINE, 'normal_only': stage == 'normal', **arms[arm]}
                plan.append({'stage': stage, 'arm': arm, 'case': case, 'config': config})
    return plan


def full60_plan(cases, variants):
    if len(cases) != 60 or len({case['case_id'] for case in cases}) != 60:
        raise RuntimeError('Confirmation requires all sixty official cases')
    if not variants:
        raise RuntimeError('Missing confirmation variants')
    plan = []
    for name, changes in variants.items():
        if not name.replace('_', '').isalnum() or set(changes) - {'K', 'NS', 'recovery', 'wrist_default'}:
            raise RuntimeError(f'Unsupported confirmation configuration: {name}')
        config = {**BASELINE, **changes}
        if config['K'] not in (5, 10) or config['NS'] not in (1, 5, 10):
            raise RuntimeError(f'Unexpected K or NS: {name}')
        plan.extend({'stage': 'full60', 'arm': name, 'case': case, 'config': config} for case in cases)
    return plan


def scores(results):
    by_arm = {}
    for row in results:
        counts = by_arm.setdefault(row['arm'], {group: [] for group in ('clean', 'main_fault', 'wrist_fault')})
        counts[row['case']['condition']].append(row['success'])
    if any(len(values) != 20 for groups in by_arm.values() for values in groups.values()):
        raise RuntimeError('Confirmation scores require 20 complete cases per group')
    return {arm: {'C': c, 'M': m, 'W': w, 'score': 2*c + 1.5*(m+w)}
            for arm, groups in by_arm.items() for c, m, w in [tuple(map(sum, groups.values()))]}


def main():
    output = ROOT / 'diagnosis.json'
    source = PACKAGE / 'cases60.csv'
    assert sha(source) == CSV_SHA
    run_comparison.PACKAGE = PACKAGE
    package_sha = verify_package()
    with source.open(encoding='utf-8-sig', newline='') as stream:
        cases = list(csv.DictReader(stream))
    bundle = json.loads((PACKAGE / 'candidates.json').read_text())
    confirmation = ROOT / 'confirmation.json'
    full = confirmation.is_file()
    plan = full60_plan(cases, json.loads(confirmation.read_text())) if full else make_plan(cases)
    if output.exists():
        raise RuntimeError('Report already exists; preserve previously collected data')
    report = {'status': 'running', 'package_sha256': package_sha, 'source_sha256': sha(Path(__file__)),
              'diagnostic_only': not full, 'plan': plan, 'results': []}
    if full:
        report['confirmation_sha256'] = sha(confirmation)
    write_json(output, report)
    try:
        suite = benchmark.get_benchmark_dict()['libero_10']()
        task = suite.get_task(9)
        paths = {'task': Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file,
                 'initial_states': Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file}
        assert {name: sha(path) for name, path in paths.items()} == bundle['asset_sha256']
        install_software_egl_context()
        install_training_vision_positions()
        roles = {role: PACKAGE / 'heads' / name for role, name in bundle['candidates']['c01_triple'].items()}
        override = ROOT / 'head_override.json'
        frozen_override = None
        if override.exists():
            record = json.loads(override.read_text())
            role = record['role']
            if role not in ('default', 'wrist'):
                raise RuntimeError('Unsupported trained head role')
            directory = ROOT / 'trained_head'
            frozen_override = {file.name: sha(file) for file in directory.iterdir() if file.is_file()}
            if frozen_override != record['files_sha256'] or frozen_override['adapter_model.safetensors'] != record['trained_sha256']:
                raise RuntimeError('Trained head package differs from frozen manifest')
            roles[role] = directory
            report['head_override'] = record
        clean = roles['default']
        cfg = load_image_compatible_config(clean)
        cfg.pretrained_path = str(clean)
        model = load_image_compatible_policy(cfg, clean)
        for role, path in roles.items():
            if role != 'default':
                validate_adapter_pair(clean, path)
                model.load_adapter(str(path), adapter_name=role, is_trainable=False)
        report['loaded'] = {role: verify_loaded_adapter(model, path, role) for role, path in roles.items()}
        model.eval()
        write_json(output, report)

        for item in plan:
            report['active'] = item
            write_json(output, report)
            identity = item['stage'], item['arm'], item['case']['case_id']
            print('START', *identity, flush=True)
            result = run_episode(suite, item['case'], item['config'], model, roles, clean)
            (ROOT / 'episodes').mkdir(exist_ok=True)
            path = ROOT / 'episodes' / ('_'.join(identity) + '.json')
            write_json(path, {**item, **result})
            report['results'].append({**item, 'success': result['success'], 'steps': result['control_steps'],
                'diagnostic': {k: v for k, v in result['diagnostic'].items() if k != 'first_50_actions'},
                'initial_gap_mm': result['initial_gap_mm'], 'detected_fault': result['detected_fault'],
                'recovery_retries': result['recovery_retries'], 'artifact': str(path), 'sha256': sha(path)})
            write_json(output, report)
            print('END', *identity, int(result['success']), result['control_steps'], flush=True)
        assert verify_package() == package_sha
        if frozen_override is not None:
            assert {file.name: sha(file) for file in (ROOT / 'trained_head').iterdir() if file.is_file()} == frozen_override
        if full:
            report['scores'] = scores(report['results'])
        report.update(status='complete', active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(output, report)


if __name__ == '__main__':
    main()
