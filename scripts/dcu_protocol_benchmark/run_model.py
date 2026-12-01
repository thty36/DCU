"""Evaluate one immutable candidate over all 60 official cases."""
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import traceback

import mujoco
import robosuite
import torch
from libero.libero import benchmark, get_libero_path

from camera_health_policy import InitialFrameHealth
from dual_adapter_loading import validate_adapter_pair, verify_loaded_adapter
from dual_legacy_eval_20261025 import load_image_compatible_config, load_image_compatible_policy, make_pre_post_processors
from protocol import K, ModelError, rollout, settle, start_env
from software_render_context import install_software_egl_context
from vision_position_compat import install_training_vision_positions


PACKAGE = Path(__file__).resolve().parents[1]
TOKENIZER = PACKAGE / 'models/SmolVLM2-500M-Video-Instruct'
CSV_SHA = '45832146c8e6fe86b5d179d14fb2870fdb54cbde04523c24046b7e20f3bfad48'
NS = 10


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class FixedChunkPolicy:
    """Apply the existing image/state detector at decision boundaries only."""

    def __init__(self, model, roles):
        self.model = model
        self.roles = roles
        self.health = InitialFrameHealth(model.config.image_features) if 'fault' in roles else None

    def reset(self):
        self.active = 'default'
        self.detected_fault = None
        if self.health is not None:
            self.health.reset()
            self.model.set_adapter(self.active)
        self.model.reset()

    def predict_action_chunk(self, batch):
        if self.health is not None:
            bad = self.health.update(batch)
            if bad and self.active == 'default':
                wrist_only = set(bad) == {'observation.images.camera2'}
                self.active = 'wrist' if wrist_only and 'wrist' in self.roles else 'fault'
                self.detected_fault = {'at_decision': self.health.observations - 1, 'cameras': bad}
                self.model.set_adapter(self.active)
                self.model.requires_grad_(False)
            if bad and self.active != 'default':
                batch = {**batch, **{key: torch.zeros_like(batch[key]) for key in bad}}
        return self.model.predict_action_chunk(batch)


def main(candidate, output):
    source = PACKAGE / 'cases60.csv'
    if sha(source) != CSV_SHA:
        raise RuntimeError('Official cases60.csv hash mismatch')
    with source.open(encoding='utf-8-sig', newline='') as stream:
        cases = list(csv.DictReader(stream))
    if [case['case_id'] for case in cases] != [f'{i:02d}' for i in range(1, 61)]:
        raise RuntimeError('Expected 60 ordered, unique cases')

    bundle = json.loads((PACKAGE / 'candidates.json').read_text())
    roles = {role: PACKAGE / 'heads' / head for role, head in bundle['candidates'][candidate].items()}
    clean = roles['default']
    suite = benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(9)
    assets = {'task': Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file,
              'initial_states': Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file}
    hashes = {key: sha(path) for key, path in assets.items()}
    if hashes != bundle['asset_sha256']:
        raise RuntimeError(f'LIBERO task or initial-state hash mismatch: {hashes}')

    env_info = {'packages': {name: metadata.version(name) for name in
                             ('lerobot', 'numpy', 'gymnasium', 'peft', 'transformers')},
                'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                'hip': torch.version.hip, 'robosuite': robosuite.__version__, 'mujoco': mujoco.__version__,
                'python': sys.version.split()[0], 'assets': hashes,
                'software_render': install_software_egl_context(),
                'cameras': {'image': 'agentview', 'image2': 'robot0_eye_in_hand', 'size': [256, 256, 3], 'dtype': 'uint8 RGB'},
                'state': 'EEF xyz, axis-angle orientation, two gripper joint positions',
                'action': '7D relative OSC: xyz, rotation, gripper'}
    manifest_sha = sha(PACKAGE / 'manifest.json')
    if output.exists():
        report = json.loads(output.read_text())
        if report['status'] not in ('running', 'interrupted'):
            raise RuntimeError(f"Cannot resume {candidate} in state {report['status']}")
        if report['package_sha256'] != manifest_sha or report['candidate'] != candidate or report['environment'] != env_info:
            raise RuntimeError('Resume package or environment mismatch')
        if [row['case_id'] for row in report['cases']] != [case['case_id'] for case in cases[:len(report['cases'])]]:
            raise RuntimeError('Invalid completed case prefix')
    else:
        report = {'candidate': candidate, 'protocol': 'BW1000-TASK2-EVAL-v1', 'package_sha256': manifest_sha,
                  'K': K, 'flow_matching_steps': NS, 'environment': env_info, 'cases': [],
                  'started_at': datetime.now(timezone.utc).isoformat()}
    report['status'] = 'running'
    write_json(output, report)

    install_training_vision_positions()
    cfg = load_image_compatible_config(clean)
    cfg.pretrained_path, cfg.n_action_steps, cfg.num_steps = str(clean), K, NS
    model = load_image_compatible_policy(cfg, clean)
    for role, path in roles.items():
        if role != 'default':
            validate_adapter_pair(clean, path)
            model.load_adapter(str(path), adapter_name=role, is_trainable=False)
    report['weights_loaded'] = {role: verify_loaded_adapter(model, path, role) for role, path in roles.items()}
    model.eval()
    model.requires_grad_(False)
    policy = FixedChunkPolicy(model, roles)
    write_json(output, report)

    for case in cases[len(report['cases']):]:
        print('CASE_START', candidate, case['case_id'], flush=True)
        raw = None
        audit = None
        try:
            raw, obs = start_env(suite, case)
            obs, audit = settle(raw, obs)
            if not audit['passed']:
                raise RuntimeError('Stabilization exceeded official tolerances')
            pre, post = make_pre_post_processors(
                cfg, str(clean), preprocessor_overrides={'device_processor': {'device': 'cuda'},
                                                         'tokenizer_processor': {'tokenizer_name': str(TOKENIZER)}})
            try:
                result = rollout(raw, obs, case, policy, pre, post)
                result['status'] = 'success' if result['success'] else 'control_limit'
            except ModelError as error:
                traceback.print_exc()
                result = {'status': 'model_error', 'success': False, 'error': str(error)}
        except Exception as error:
            report['status'] = 'evaluation_error'
            report['error'] = {'case': case, 'settling': audit, 'message': str(error)}
            write_json(output, report)
            raise
        finally:
            if raw is not None:
                raw.close()
        report['cases'].append({**case, 'settling': audit, **result})
        write_json(output, report)
        print('CASE_END', candidate, case['case_id'], result['status'], result.get('control_steps'), flush=True)

    groups = ('clean', 'main_fault', 'wrist_fault')
    if any(sum(row['condition'] == group for row in report['cases']) != 20 for group in groups):
        raise RuntimeError('Cannot score an incomplete run')
    c, m, w = (sum(row['success'] for row in report['cases'] if row['condition'] == group) for group in groups)
    report.update(status='complete', C=c, M=m, W=w, score=2 * c + 1.5 * m + 1.5 * w,
                  finished_at=datetime.now(timezone.utc).isoformat())
    write_json(output, report)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
