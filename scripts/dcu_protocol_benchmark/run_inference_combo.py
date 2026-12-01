"""Evaluate the frozen C01 inference combo in three fresh 60-case processes."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_three_rounds import now, runtime, save, sha


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'protocol_comparison_20261115/submission'
INDEX = ROOT / 'comparison.json'
MANIFEST = ROOT / 'package_manifest.json'
FILES = ('diagnose_protocol.py', 'inference_combo.py', 'run_inference_combo.py', 'run_three_rounds.py',
         'confirmation.json')


def verify_frozen(frozen):
    if sha(BASE / 'manifest.json') != frozen['base_package_sha256']:
        raise RuntimeError('C01 base package changed')
    if any(sha(ROOT / name) != digest for name, digest in frozen['files_sha256'].items()):
        raise RuntimeError('Candidate source or settings changed')


def run_round(directory):
    import inference_combo as combo

    frozen = json.loads(MANIFEST.read_text())
    verify_frozen(frozen)
    if runtime() != frozen['environment']:
        raise RuntimeError('Runtime differs from frozen configuration')
    save(directory / 'execution.json', {'pid': os.getpid(), 'runtime': frozen['environment']})
    combo.evaluate(directory)


def audit_round(directory, frozen, cases):
    report_path = directory / 'diagnosis.json'
    report = json.loads(report_path.read_text())
    execution = json.loads((directory / 'execution.json').read_text())
    if (report['status'] != 'complete' or report['package_sha256'] != frozen['base_package_sha256']
            or report['source_sha256'] != frozen['files_sha256']['diagnose_protocol.py']
            or report['confirmation_sha256'] != frozen['files_sha256']['confirmation.json']
            or execution['runtime'] != frozen['environment'] or 'head_override' in report
            or {role: values['max_error'] for role, values in report['loaded'].items()}
            != {'default': 0, 'fault': 0, 'wrist': 0}):
        raise RuntimeError(f'Inconsistent evaluation report: {directory}')
    ((candidate, settings),) = frozen['settings'].items()
    counts = dict.fromkeys(('clean', 'main_fault', 'wrist_fault'), 0)
    for case, row in zip(cases, report['results'], strict=True):
        path = Path(row['artifact'])
        if path.parent != directory / 'episodes' or sha(path) != row['sha256']:
            raise RuntimeError(f'Invalid episode artifact: {path}')
        episode = json.loads(path.read_text())
        calls = episode['inference_calls']
        fault = case['fault_type']
        steps = episode['control_steps']
        if (case != row['case'] or row['config'] != episode['config'] or row['arm'] != candidate
                or any(row['config'][k] != v for k, v in settings.items())
                or not episode['settling']['passed'] or not 0 < steps <= 500
                or steps != row['steps'] or episode['success'] != row['success']
                or (not row['success'] and steps != 500)
                or [call['at_control_step'] for call in calls] != list(range(0, steps, settings['K']))):
            raise RuntimeError(f'Protocol verification failed: {path}')
        if fault != 'none':
            camera = case['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (fault == 'zero') for call in calls)):
                raise RuntimeError(f'Fault injection verification failed: {path}')
        counts[case['condition']] += row['success']
    c, m, w = (counts[key] for key in ('clean', 'main_fault', 'wrist_fault'))
    score = {'C': c, 'M': m, 'W': w, 'score': 2*c + 1.5*(m+w)}
    if report['scores'] != {candidate: score}:
        raise RuntimeError(f'Score mismatch: {directory}')
    return {**score, 'evaluation_pid': execution['pid'], 'report_sha256': sha(report_path), 'cases': len(cases)}


def main():
    import inference_combo as combo

    if INDEX.exists() or MANIFEST.exists():
        raise RuntimeError('Use a new directory to preserve previously collected records')
    lock_fd = int(os.environ['DCU_COMPARISON_LOCK_FD'])
    with (BASE / 'cases60.csv').open(encoding='utf-8-sig', newline='') as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 60 or len({case['case_id'] for case in cases}) != 60:
        raise RuntimeError('Expected all 60 distinct official cases')
    settings = {combo.CANDIDATE: combo.SETTINGS}
    save(ROOT / 'confirmation.json', settings)
    frozen = {'files_sha256': {name: sha(ROOT / name) for name in FILES},
              'base_package_sha256': sha(BASE / 'manifest.json'), 'settings': settings,
              'environment': runtime(), 'rounds': 3, 'official_cases_per_round': 60}
    save(MANIFEST, frozen)
    manifest_sha = sha(MANIFEST)
    state = {'status': 'running', 'package_sha256': manifest_sha, 'started_at': now(),
             'rounds': [], 'supervisor_pid': os.getpid()}
    try:
        for ordinal in (1, 2, 3):
            directory = ROOT / f'round_{ordinal}'
            directory.mkdir()
            shutil.copy2(ROOT / 'confirmation.json', directory / 'confirmation.json')
            state['active'] = directory.name
            save(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--round', directory.name],
                               check=True, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            verify_frozen(frozen)
            if sha(MANIFEST) != manifest_sha:
                raise RuntimeError('Frozen manifest changed')
            state['rounds'].append({'round': ordinal, **audit_round(directory, frozen, cases)})
            save(INDEX, state)
        values = [Decimal(str(row['score'])) for row in state['rounds']]
        mean = (sum(values)/3).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        state.update(status='complete', active=None, finished_at=now(), mean=str(mean),
                     minimum=float(min(values)), maximum=float(max(values)))
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        save(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--round' and sys.argv[2] in ('round_1', 'round_2', 'round_3'):
        run_round(ROOT / sys.argv[2])
    else:
        main()
