"""After the paired retest, screen two grasp-phase ensemble policies on 60 cases each."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from phase_action_ensemble import ApproachEnsemble, BATCH_SIZE


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'protocol_phase_ns5_paired_retest_20261117'
sys.path.insert(0, str(REFERENCE))
import run_phase_ns5_paired_retest as pair


CURRENT = pair.current
BASE = pair.BASE
ENGINE = pair.ENGINE
INDEX = ROOT / 'comparison.json'
MANIFEST = ROOT / 'manifest.json'
ARMS = pair.ARMS
BASE_TRACE = BASE.record_rollout
RECOVERY_TRACE = CURRENT.candidate.record


class BaselineEnsemble(ApproachEnsemble, BASE.AblationPolicy):
    pass


class RecoveryEnsemble(ApproachEnsemble, CURRENT.candidate.LowApproach):
    pass


@contextmanager
def baseline_trace(raw, trace, policy):
    with BASE_TRACE(raw, trace, policy):
        yield
    trace.summary['ensemble_calls'] = policy.ensemble_calls


@contextmanager
def recovery_trace(raw, trace, policy):
    with RECOVERY_TRACE(raw, trace, policy):
        yield
    trace.summary['ensemble_calls'] = policy.ensemble_calls


def run_arm(arm):
    manifest = json.loads(MANIFEST.read_text())
    pair.validate_sources(manifest)
    directory = ROOT / arm
    ENGINE.write_json(directory / 'execution.json', {'pid': os.getpid()})
    if arm == 'baseline':
        ENGINE.write_json(directory / 'confirmation.json', {ARMS[arm]: {'phase_ns': 5}})
        with patch.multiple(BASE, ROOT=directory, AblationPolicy=BaselineEnsemble, record_rollout=baseline_trace):
            BASE.main()
    else:
        with patch.object(CURRENT, 'ROOT', directory), patch.multiple(
                CURRENT.candidate, LowApproach=RecoveryEnsemble, record=recovery_trace):
            CURRENT.main()


def main():
    source = json.loads((REFERENCE / 'comparison.json').read_text())
    if source['status'] != 'complete' or set(source['results']) != set(ARMS):
        raise RuntimeError('The prerequisite paired retest did not complete')
    frozen = json.loads((REFERENCE / 'manifest.json').read_text())
    pair.validate_sources(frozen)
    references = {}
    for arm in ARMS:
        reference = REFERENCE / arm / 'diagnosis.json'
        if ENGINE.sha(reference) != source['results'][arm]['report_sha256']:
            raise RuntimeError(f'Paired reference report changed: {arm}')
        references[arm] = json.loads(reference.read_text())
    paths = (Path(__file__).resolve(), ROOT / 'phase_action_ensemble.py')
    manifest = {**frozen, 'source_sha256': {**frozen['source_sha256'], **{str(p): ENGINE.sha(p) for p in paths}},
                'ensemble': {'batch': BATCH_SIZE, 'phase': 'approach_and_grasp_until_first_transport',
                             'retained_samples': 3, 'motion': 'mean', 'gripper': 'median'}}
    ENGINE.write_json(MANIFEST, manifest)
    manifest_sha = ENGINE.sha(MANIFEST)
    lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    state = {'status': 'running', 'active': None, 'results': {}, 'manifest_sha256': manifest_sha}
    try:
        for arm in ARMS:
            directory = ROOT / arm
            directory.mkdir()
            state['active'] = arm
            ENGINE.write_json(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--arm', arm], check=True,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            pair.validate_sources(manifest)
            if ENGINE.sha(MANIFEST) != manifest_sha:
                raise RuntimeError('Ensemble manifest changed')
            with patch.object(pair, 'ROOT', ROOT):
                report, score = pair.audit(arm, manifest, references[arm])
            if any(r['diagnostic']['ensemble_calls'] < 1 for r in report['results']):
                raise RuntimeError(f'A case missed grasp-phase sampling in {arm}')
            score['without_ensemble'] = source['results'][arm]['score']
            score['ensemble_calls'] = sum(r['diagnostic']['ensemble_calls'] for r in report['results'])
            state['results'][arm] = score
            ENGINE.write_json(INDEX, state)
        recovery = json.loads((ROOT / 'recovery/progress.json').read_text())
        state.update(status='complete', active=None, recovery_statistics=recovery['recovery'],
                     clean_ensemble_above_60=state['results']['baseline']['score'] > 60)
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
