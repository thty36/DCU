"""Retest the historical category leaders with the previous frozen protocol package."""
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'protocol_comparison_20261115'
PACKAGE = PRIOR / 'submission'
sys.path.insert(0, str(PACKAGE))
import run_comparison as runner


LEADERS = {'C': {'candidate': 'step3100_dual', 'successes': 19, 'source': 'M00_reference_repeat', 'full60_score': 75.5},
           'M': {'candidate': 'step3100_dual', 'successes': 18, 'source': 'old_continue_3100_3300_20261029_1935/baseline', 'full60_score': 75.0},
           'W': {'candidate': 'c01_triple', 'successes': 13, 'source': 'C01_reference_middle', 'full60_score': 72.5}}


def main():
    if (ROOT / 'comparison.json').exists():
        raise RuntimeError('Retest already started; preserve the existing reports')
    prior = json.loads((PRIOR / 'comparison.json').read_text())
    if prior['status'] != 'complete':
        raise RuntimeError('Prior comparison is incomplete')
    runner.ROOT = ROOT
    runner.PACKAGE = PACKAGE
    runner.STATE = ROOT / 'comparison.json'
    package_sha = runner.verify_package()
    if package_sha != prior['package_sha256']:
        raise RuntimeError('Frozen package does not match previous comparison')

    bundle = json.loads((PACKAGE / 'candidates.json').read_text())
    scores = prior['results']
    if set(scores) != set(bundle['candidates']):
        raise RuntimeError('Previous comparison is missing model results')
    for name, result in scores.items():
        if result['cases'] != 60 or runner.sha(PRIOR / 'results' / f'{name}.json') != result['report_sha256']:
            raise RuntimeError(f'Previous model report does not match summary: {name}')
    chosen = dict.fromkeys(record['candidate'] for record in LEADERS.values())
    subset = {'candidates': {name: bundle['candidates'][name] for name in chosen}}
    (ROOT / 'candidates.json').write_text(json.dumps(subset, indent=2) + '\n')
    state = {'status': 'preparing', 'started_at': runner.now(), 'results': {}, 'supervisor_pid': os.getpid(),
             'package_sha256': package_sha, 'environment': prior['environment'], 'historical_leaders': LEADERS,
             'baseline': {name: scores[name] for name in chosen}}
    runner.save(state)
    try:
        runner.run(state)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        runner.save(state)
        raise


if __name__ == '__main__':
    main()
