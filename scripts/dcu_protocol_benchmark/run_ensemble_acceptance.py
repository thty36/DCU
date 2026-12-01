"""Extend the frozen 63.5-point ensemble screen to three official rounds."""
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'protocol_phase_ensemble_20261118'
SOURCE_INDEX = SOURCE / 'comparison.json'
MANIFEST = SOURCE / 'manifest.json'
INDEX = ROOT / 'comparison.json'
BASELINE = 'baseline'
ARM = 'phase_ns5'
SOURCE_REPORT_SHA = 'b435736ff8a51c8f9c979f5c8ec000f0052691b812c25634b23709dde0a70561'
SOURCE_MANIFEST_SHA = 'c909198fc13fc7b48f44306d58ba0f065bce8f56b1b750629fb1f7312cd7d62f'
CASES_SHA = '45832146c8e6fe86b5d179d14fb2870fdb54cbde04523c24046b7e20f3bfad48'

sys.path.insert(0, str(SOURCE))
import run_phase_ensemble_comparison as ensemble

ENGINE = ensemble.ENGINE


def read(path):
    return json.loads(path.read_text())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_source():
    source_index = read(SOURCE_INDEX)
    if (source_index['status'] != 'complete' or source_index['manifest_sha256'] != SOURCE_MANIFEST_SHA
            or ENGINE.sha(MANIFEST) != SOURCE_MANIFEST_SHA):
        raise RuntimeError('The original ensemble manifest differs from the 63.5-point screen')
    manifest = read(MANIFEST)
    ensemble.pair.validate_sources(manifest)
    if manifest['ensemble'] != {'batch': 4, 'phase': 'approach_and_grasp_until_first_transport',
                                'retained_samples': 3, 'motion': 'mean', 'gripper': 'median'}:
        raise RuntimeError('Original ensemble settings differ')
    original = source_index['results'][BASELINE]
    path = SOURCE / BASELINE / 'diagnosis.json'
    if original['report_sha256'] != SOURCE_REPORT_SHA or ENGINE.sha(path) != SOURCE_REPORT_SHA:
        raise RuntimeError('Original 60-case report changed')
    report = read(path)
    return manifest, original, report


def official_cases():
    path = ENGINE.PACKAGE / 'cases60.csv'
    if ENGINE.sha(path) != CASES_SHA:
        raise RuntimeError('Official case manifest changed')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def validate_episodes(report, cases):
    if [row['case'] for row in report['results']] != cases or len(cases) != 60:
        raise RuntimeError('The round does not contain all 60 official cases in manifest order')
    calls = 0
    for row in report['results']:
        case = row['case']
        path = Path(row['artifact'])
        episode = read(path)
        settling = episode['settling']
        steps = episode['control_steps']
        ensemble_calls = row['diagnostic']['ensemble_calls']
        if (settling['steps'] != 10 or settling['action'] != [0] * 7
                or not 0 < steps <= 500 or (not row['success'] and steps != 500) or ensemble_calls < 1):
            raise RuntimeError(f'Invalid startup, control budget, or ensemble trace in {path}')
        if any(value for key, value in row['config'].items() if key not in ('K', 'NS', 'phase_ns')):
            raise RuntimeError(f'Unexpected intervention in {path}')
        if tuple(row['config'][key] for key in ('K', 'NS', 'phase_ns')) != (10, 10, 5):
            raise RuntimeError(f'Unexpected inference settings in {path}')
        if case['fault_type'] != 'none':
            camera = case['fault_camera'].rsplit('.', 1)[-1]
            inputs = episode['inference_calls']
            if (len({item['input_sha256'][camera] for item in inputs}) != 1
                    or any(item['fault_input_all_zero'] != (case['fault_type'] == 'zero') for item in inputs)):
                raise RuntimeError(f'Fault injection differs in {path}')
        calls += ensemble_calls
    return calls


def runtime():
    import mujoco
    import robosuite
    import torch

    return {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'hip': torch.version.hip,
            'robosuite': robosuite.__version__, 'mujoco': mujoco.__version__, 'python': sys.version.split()[0]}


def run_round(directory):
    environment = runtime()
    if environment != read(INDEX)['environment']:
        raise RuntimeError('Runtime differs from the acceptance supervisor')
    ENGINE.write_json(directory / 'runtime.json', environment)
    with patch.object(ensemble, 'ROOT', directory):
        ensemble.run_arm(BASELINE)


def audit_round(directory, ordinal, manifest, original, cases):
    with patch.object(ensemble.pair, 'ROOT', directory):
        report, score = ensemble.pair.audit(BASELINE, manifest, original)
    path = directory / BASELINE / 'diagnosis.json'
    return {'round': ordinal, **score, 'ensemble_calls': validate_episodes(report, cases), 'report': str(path)}


def main():
    if INDEX.exists():
        raise RuntimeError('Acceptance was already started in this directory')
    state = {'status': 'validating', 'active': None, 'rounds': [], 'planned_rounds': 3,
             'planned_cases': 180, 'started_at': utc_now(), 'supervisor_pid': os.getpid()}
    ENGINE.write_json(INDEX, state)
    try:
        manifest, original_index, original = validate_source()
        cases = official_cases()
        first = audit_round(SOURCE, 1, manifest, original, cases)
        if first['score'] != 63.5 or any(first[key] != original_index[key] for key in (
                'C', 'M', 'W', 'score', 'evaluation_pid', 'report_sha256', 'ensemble_calls')):
            raise RuntimeError('Original ensemble round failed the acceptance audit')
        environment = runtime()
        official = read(ENGINE.PACKAGE.parent / 'comparison.json')['environment']
        if any(environment[key] != official[key] for key in ('device', 'torch', 'hip', 'robosuite', 'mujoco')):
            raise RuntimeError('Runtime differs from the official DCU benchmark')
        state.update(status='running', rounds=[{**first, 'reused': True}], environment=environment,
                     protocol='BW1000-TASK2-EVAL-v1', cases_sha256=CASES_SHA,
                     source_manifest_sha256=SOURCE_MANIFEST_SHA, settings=manifest['ensemble'],
                     NS=[10, 5], K=10)
        lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
        for ordinal in (2, 3):
            directory = ROOT / f'round_{ordinal}'
            (directory / BASELINE).mkdir(parents=True)
            state['active'] = directory.name
            ENGINE.write_json(INDEX, state)
            print(f'Starting round {ordinal}', flush=True)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--round', directory.name],
                               check=True, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            validate_source()
            score = audit_round(directory, ordinal, manifest, original, cases)
            state['rounds'].append({**score, 'reused': False})
            ENGINE.write_json(INDEX, state)
            print(f'Finished round {ordinal}: {score}', flush=True)
        if len({row['evaluation_pid'] for row in state['rounds']}) != 3:
            raise RuntimeError('Three distinct rollout processes were expected')
        values = [Decimal(str(row['score'])) for row in state['rounds']]
        totals = {key: sum(row[key] for row in state['rounds']) for key in ('C', 'M', 'W')}
        state.update(status='complete', active=None, finished_at=utc_now(), completed_cases=180,
                     scene_successes=totals, minimum=float(min(values)), maximum=float(max(values)),
                     mean=str((sum(values) / 3).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)),
                     mean_above_60=sum(values) > 3 * 60, all_rounds_above_60=min(values) > 60)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--round' and sys.argv[2] in ('round_2', 'round_3'):
        run_round(ROOT / sys.argv[2])
    else:
        main()
