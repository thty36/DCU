"""Repeat the original phase-NS5 baseline and the current recovery policy once each."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
CURRENT_SOURCE = ROOT.parent / 'protocol_low_approach_full60_20261117'
sys.path.insert(0, str(CURRENT_SOURCE))
import run_low_approach_full60 as current


BASE = current.BASE
ENGINE = current.ENGINE
INDEX = ROOT / 'comparison.json'
MANIFEST = ROOT / 'manifest.json'
ARMS = {'baseline': 'phase_ns5', 'recovery': current.NAME}


def validate_sources(manifest):
    if any(ENGINE.sha(Path(name)) != digest for name, digest in manifest['source_sha256'].items()):
        raise RuntimeError('Frozen policy source changed')
    if ENGINE.sha(ENGINE.PACKAGE / 'manifest.json') != manifest['package_sha256']:
        raise RuntimeError('Frozen C01 package changed')


def run_arm(arm):
    manifest = json.loads(MANIFEST.read_text())
    validate_sources(manifest)
    directory = ROOT / arm
    ENGINE.write_json(directory / 'execution.json', {'pid': os.getpid()})
    if arm == 'baseline':
        ENGINE.write_json(directory / 'confirmation.json', {ARMS[arm]: {'phase_ns': 5}})
        with patch.object(BASE, 'ROOT', directory):
            BASE.main()
    else:
        with patch.object(current, 'ROOT', directory):
            current.main()


def audit(arm, manifest, reference):
    directory = ROOT / arm
    path = directory / 'diagnosis.json'
    report = json.loads(path.read_text())
    if (report['status'] != 'complete' or len(report['results']) != 60 or len(reference['results']) != 60
            or report['package_sha256'] != manifest['package_sha256'] or report['loaded'] != reference['loaded']):
        raise RuntimeError(f'Incomplete or inconsistent report: {arm}')
    counts = Counter()
    for row, prior in zip(report['results'], reference['results'], strict=True):
        if row['case'] != prior['case'] or row['config'] != prior['config'] or row['arm'] != ARMS[arm]:
            raise RuntimeError(f'Official case or frozen settings differ: {arm}')
        artifact = Path(row['artifact'])
        if artifact.parent != directory / 'episodes' or ENGINE.sha(artifact) != row['sha256']:
            raise RuntimeError(f'Episode artifact differs: {artifact}')
        rollout = json.loads(artifact.read_text())
        calls = rollout['inference_calls']
        steps = rollout['control_steps']
        if ([entry['at_control_step'] for entry in calls] != list(range(0, steps, 10))
                or not rollout['settling']['passed'] or row['steps'] != steps or row['success'] != rollout['success']):
            raise RuntimeError(f'Control protocol mismatch: {artifact}')
        counts[row['case']['condition']] += row['success']
    c, m, w = [counts[group] for group in current.GROUPS]
    score = {'C': c, 'M': m, 'W': w, 'score': 2*c + 1.5*(m+w)}
    if score != report['scores'][ARMS[arm]]:
        raise RuntimeError(f'Round score differs from per-episode recount: {arm}')
    return report, {**score, 'cases': 60, 'report_sha256': ENGINE.sha(path),
                    'evaluation_pid': json.loads((directory / 'execution.json').read_text())['pid']}


def pairing(baseline, recovery):
    pairs = []
    counts = {group: {'gained': 0, 'lost': 0} for group in current.GROUPS}
    for old, new in zip(baseline['results'], recovery['results'], strict=True):
        if old['case'] != new['case']:
            raise RuntimeError('Paired manifests differ')
        group = new['case']['condition']
        if old['success'] != new['success']:
            key = 'gained' if new['success'] else 'lost'
            counts[group][key] += 1
        pairs.append({'case': new['case']['case_id'], 'scenario': group, 'baseline_success': old['success'],
                      'recovery_success': new['success'],
                      'recovery_triggers': len(new['diagnostic']['empty_grasp_recovery'])})
    return {'by_scenario': counts, 'gained': sum(v['gained'] for v in counts.values()),
            'lost': sum(v['lost'] for v in counts.values()), 'cases': pairs}


def main():
    if INDEX.exists() or MANIFEST.exists():
        raise RuntimeError('The retest directory has already been used')
    lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    baseline_path = BASE.ROOT / 'diagnosis.json'
    ablation = json.loads(baseline_path.read_text())
    gate = json.loads((BASE.ROOT / 'gate.json').read_text())
    ablation['results'] = [row for row in ablation['results'] if row['arm'] == ARMS['baseline']]
    original_path = CURRENT_SOURCE / 'diagnosis.json'
    original = json.loads(original_path.read_text())
    current_freeze = json.loads((CURRENT_SOURCE / 'manifest.json').read_text())
    if (gate['ablation_sha256'] != ENGINE.sha(Path(BASE.__file__)) or gate['engine_sha256'] != ENGINE.sha(Path(ENGINE.__file__))
            or gate['scores'][ARMS['baseline']]['score'] != 64 or original['scores'][ARMS['recovery']]['score'] != 55.5
            or original['package_sha256'] != ablation['package_sha256'] or original['status'] != 'complete'):
        raise RuntimeError('Historical retest references differ')
    validate_sources({'source_sha256': current_freeze['source_sha256'], 'package_sha256': original['package_sha256']})
    sources = (Path(__file__).resolve(), Path(current.__file__).resolve(), *current.SOURCES)
    manifest = {'source_sha256': {str(path): ENGINE.sha(path) for path in sources},
                'package_sha256': original['package_sha256'], 'cases_per_arm': 60, 'K': 10, 'phase_NS': [10, 5],
                'historical_reports_sha256': {'baseline': ENGINE.sha(baseline_path), 'recovery': ENGINE.sha(original_path)}}
    ENGINE.write_json(MANIFEST, manifest)
    manifest_sha = ENGINE.sha(MANIFEST)
    state = {'status': 'running', 'active': None, 'results': {}, 'manifest_sha256': manifest_sha}
    reports = {}
    try:
        for arm, reference in (('baseline', ablation), ('recovery', original)):
            directory = ROOT / arm
            directory.mkdir()
            state['active'] = arm
            ENGINE.write_json(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--arm', arm], check=True,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            validate_sources(manifest)
            if ENGINE.sha(MANIFEST) != manifest_sha:
                raise RuntimeError('Retest manifest changed')
            reports[arm], state['results'][arm] = audit(arm, manifest, reference)
            ENGINE.write_json(INDEX, state)
        result = pairing(reports['baseline'], reports['recovery'])
        ENGINE.write_json(ROOT / 'paired_cases.json', result)
        progress = json.loads((ROOT / 'recovery/progress.json').read_text())
        state.update(status='complete', active=None, paired={k: v for k, v in result.items() if k != 'cases'},
                     recovery_statistics=progress['recovery'],
                     score_delta=state['results']['recovery']['score'] - state['results']['baseline']['score'])
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--arm' and sys.argv[2] in ARMS:
        run_arm(sys.argv[2])
    else:
        main()
