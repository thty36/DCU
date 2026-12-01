"""Advance a wrist expert by wrist-only repeats and three full official rounds."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
WORK = ROOT/'evaluation'
INDEX = WORK/'comparison.json'
sys.path.insert(0,str(CASE/'protocol_c01_sprint_20261120'))
import run_c01_sprint as sprint


READ, WRITE, ENGINE = sprint.previous.read, sprint.WRITE, sprint.ENGINE


def baseline_wrist():
    report = READ(sprint.SEALED/'evidence/protocol_c01_causal_suite_20261120.json')
    rounds = report['historical_audit']['k10_per_case']
    wins = Counter(row['id'] for round_ in rounds for row in round_ if row['condition']=='wrist_fault' and row['success'])
    if sum(wins.values()) != 38 or len(rounds) != 3:
        raise RuntimeError('Unexpected 72.17 wrist reference')
    return sorted(key for key,count in wins.items() if count==3)


def validate_wrist_repeats(results, stable):
    if len(results) != 3 or any(row['cases'] != 20 for row in results):
        raise ValueError('The advancement gate requires three full wrist-only rounds')
    wrist_cases = {f'{i:02d}' for i in range(41,61)}
    wins = Counter()
    for result in results:
        report = READ(Path(result['report']))
        cases = report['results']
        if len(cases) != 20 or {row['case']['case_id'] for row in cases} != wrist_cases:
            raise RuntimeError('Unexpected cases in wrist-only result')
        wins.update(row['case']['case_id'] for row in cases if row['success'])
    stable_results = {case:wins[case] for case in stable}
    dropped = [case for case,count in stable_results.items() if count<2]
    total = sum(wins.values())
    return {'successes':total,'net_vs_72_17':total-38,'stable_case_success_counts':stable_results,
            'stable_cases_at_most_1_of_3':dropped,'passed':total>=42 and not dropped,
            'zero':sum(row['by_fault']['wrist_fault/zero'] for row in results),
            'freeze':sum(row['by_fault']['wrist_fault/freeze'] for row in results)}


def stage(name, subset, checkpoint, state, lock):
    branch = WORK/name
    branch.mkdir()
    export = Path(checkpoint['path']).resolve()
    assets = export.parent.parent
    wrist = READ(export.parent/'head_override.json')
    if (not export.is_relative_to(ROOT) or checkpoint['stacked_vs_merged']['max_abs']>=1e-4
            or ENGINE.sha(export/'adapter_model.safetensors') != checkpoint['trained_sha256']
            or wrist['trained_sha256'] != checkpoint['trained_sha256']):
        raise RuntimeError('Exported wrist checkpoint differs from training audit')
    (branch/'assets').symlink_to(assets,target_is_directory=True)
    state['trials'][name] = {'configuration':{'kind':'wrist_merge','condition':'wrist_fault'},
                             'wrist_sha256':wrist['trained_sha256'],'package_sha256':state['package_sha256']}
    with patch.multiple(sprint, ROOT=WORK,INDEX=INDEX,__file__=__file__):
        return sprint.stage(name,'screen20' if subset else 'official60',state,lock)


def run(training_path):
    recipe = READ(training_path)
    if (not training_path.resolve().is_relative_to(ROOT) or recipe['status']!='complete'
            or recipe['steps'] not in (120,160,240) or recipe['updates']!=recipe['steps']):
        raise RuntimeError('Expected a completed full training recipe and exported checkpoints')
    if sprint.reference.verify() != sprint.SEALED_SHA:
        raise RuntimeError('Unexpected champion seal')
    lock = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    os.fstat(lock)
    WORK.mkdir()
    state = {'status':'running','trials':{},'active':None,'baseline_mean':'72.17',
             'package_sha256':ENGINE.sha(sprint.PACKAGE/'manifest.json'),'promotion_mean':'74.00'}
    WRITE(INDEX,state)
    try:
        stable = baseline_wrist()
        screens = []
        for step,checkpoint in recipe['checkpoints'].items():
            first = stage(f'rank8_{step}_w1',True,checkpoint,state,lock)
            with_zero = first['by_fault']['wrist_fault/zero']
            wrist = first['counts']['wrist_fault']
            if wrist>=14 and with_zero>=6:
                screens.append((wrist,with_zero,-int(step),step,checkpoint,first))
        for _,_,_,step,checkpoint,first in sorted(screens,reverse=True):
            wrist_rounds = [first,*[stage(f'rank8_{step}_w{i}',True,checkpoint,state,lock) for i in (2,3)]]
            gate = validate_wrist_repeats(wrist_rounds,stable)
            state.setdefault('wrist60',{})[step] = gate
            WRITE(INDEX,state)
            if not gate['passed']:
                continue
            full = [stage(f'rank8_{step}_full{i}',False,checkpoint,state,lock) for i in (1,2,3)]
            average = sum(Decimal(str(one['score'])) for one in full)/3
            state.setdefault('formal180',{})[step] = {'mean':str(average.quantize(Decimal('.01'),ROUND_HALF_UP)),
                                                      'scores':[one['score'] for one in full],
                                                      'eligible_to_seal':average>=Decimal('74.00')}
            WRITE(INDEX,state)
            if average>=Decimal('74.00'):
                break
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        state['active'] = None
        WRITE(INDEX,state)


if __name__ == '__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        with patch.multiple(sprint,ROOT=WORK,INDEX=INDEX):
            sprint.run_worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--training-result',required=True,type=Path)
        run(parser.parse_args().training_result)
