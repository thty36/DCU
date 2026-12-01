"""Run the official K comparison and same-weight component ablation."""
import csv
from datetime import datetime
from decimal import Decimal
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from c01_causal_telemetry import ObserveInference, trace
from panel_runner import ARM, BASE, ENGINE, FROZEN, GROUPS, ROOT, WRITE, baseline, clock, read


SOURCE = ROOT.parent / 'protocol_c01_overnight_phase2_20261119'
INDEX = ROOT / 'comparison.json'
BASELINE_MEAN = Decimal('72.17')
CASE_IDS = [f'{i:02d}' for i in range(1, 61)]


class InstrumentedEnsemble(ObserveInference, baseline.FrozenPolicy):
    pass


class InstrumentedSingle(ObserveInference, BASE.AblationPolicy):
    def reset(self):
        super().reset()
        self.ensemble_calls = 0


def run_trial(name):
    state = read(INDEX)
    profile = state['panel'][name]
    package = Path(state['package'])
    if ENGINE.sha(package/'manifest.json') != state['package_sha256']:
        raise RuntimeError('The double 70/30 package changed')
    folder = ROOT/name/'official60'
    folder.mkdir(parents=True)
    shutil.copyfile(FROZEN/'wrist/head_override.json', folder/'head_override.json')
    shutil.copytree(FROZEN/'wrist/trained_head', folder/'trained_head')
    WRITE(folder/'confirmation.json', {ARM: {'phase_ns': 5}})
    original_plan = BASE.plan

    def planned(cases, variants):
        rows = original_plan(cases, variants)
        for row in rows:
            row['config']['K'] = profile['K']
            # Preserve phase telemetry and the B=4 cutoff under fixed noise-step sampling.
            row['config']['phase_ns'] = 5 if profile['phase_ns'] else 10
        return rows

    def record(raw, episode, policy):
        return trace(baseline, raw, episode, policy)

    policy = InstrumentedEnsemble if profile['batch'] == 4 else InstrumentedSingle
    with patch.object(ENGINE, 'PACKAGE', package), patch.multiple(
            BASE, ROOT=folder, AblationPolicy=policy, record_rollout=record, plan=planned):
        BASE.main()


def validate(name, state):
    folder = ROOT/name/'official60'
    path = folder/'diagnosis.json'
    report = read(path)
    profile = state['panel'][name]
    results = report['results']
    if (report['status'] != 'complete' or report['package_sha256'] != state['package_sha256']
            or report['head_override']['trained_sha256'] != state['wrist_sha256']
            or [row['case']['case_id'] for row in results] != CASE_IDS):
        raise RuntimeError('Official result or fixed weight coverage differs')
    rows = []
    for row, expected in zip(results, state['official_cases'], strict=True):
        evidence = Path(row['artifact'])
        episode = read(evidence)
        steps, k = row['steps'], profile['K']
        calls = episode['inference_calls']
        settle = episode['settling']
        d = row['diagnostic']['causal_metrics']
        telemetry = Path(d['telemetry'])
        if (row['case'] != expected or ENGINE.sha(evidence) != row['sha256'] or row['config']['K'] != k
                or not settle['passed'] or settle['steps'] != 10 or settle['action'] != [0]*7
                or not 0 < steps <= 500 or (not row['success'] and steps != 500)
                or [call['at_control_step'] for call in calls] != list(range(0, steps, k))
                or d['inference']['calls'] != len(calls) or ENGINE.sha(telemetry) != d['telemetry_sha256']):
            raise RuntimeError(f'Invalid official execution for case {expected["case_id"]}')
        if expected['fault_type'] != 'none':
            camera = expected['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (expected['fault_type'] == 'zero') for call in calls)):
                raise RuntimeError(f'Injected camera input differs for case {expected["case_id"]}')
        rows.append({'case_id': expected['case_id'], 'condition':expected['condition'],
                     'fault_type':expected['fault_type'], 'success':row['success'], 'steps':steps, **d})
    counts = {group: sum(row['success'] for row in rows if row['condition'] == group) for group in GROUPS}
    c, m, w = counts.values()
    score = {'C':c,'M':m,'W':w,'score':2*c+1.5*(m+w)}
    if score != report['scores'][ARM]:
        raise RuntimeError('Incorrect official score')
    normal_misroutes = [row['case_id'] for row in rows if row['condition'] == 'clean' and row['t_route'] is not None]
    summary = {**score, 'cases':60, 'normal_misroutes':normal_misroutes, 'report':str(path),
               'report_sha256':ENGINE.sha(path), 'diagnostics':str(folder/'case_diagnostics.json')}
    WRITE(folder/'case_diagnostics.json', {'configuration':profile, 'summary':summary, 'cases':rows})
    return summary


def execute(state, name, deadline, lock):
    if (deadline - clock()).total_seconds() < 120:
        return None
    folder = ROOT/name
    folder.mkdir()
    state['active'] = {'name':name, 'started_at':clock().isoformat()}
    WRITE(INDEX, state)
    with (folder/'evaluation.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--trial', name], stdout=log,
                                 stderr=subprocess.STDOUT, pass_fds=(lock,))
        state['active']['pid'] = child.pid
        WRITE(INDEX, state)
        try:
            code = child.wait(timeout=max(1, (deadline - clock()).total_seconds()))
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            report = folder/'official60/diagnosis.json'
            state['interrupted'] = {'name':name, 'cases':len(read(report)['results']) if report.is_file() else 0}
            return None
    if code:
        raise subprocess.CalledProcessError(code, child.args)
    result = validate(name, state)
    state['finished'][name] = result
    state['active'] = None
    WRITE(INDEX, state)
    return result


def main():
    deadline = datetime.fromisoformat(read(ROOT/'task.json')['deadline'])
    with (ENGINE.PACKAGE/'cases60.csv').open(newline='', encoding='utf-8-sig') as stream:
        cases = list(csv.DictReader(stream))
    trial = read(SOURCE/'comparison.json')['trials']['main_70_30']
    package = SOURCE/'main_70_30/submission'
    if (Decimal(trial['formal_mean']) != BASELINE_MEAN or ENGINE.sha(package/'manifest.json') != trial['package_sha256']
            or trial['main_override']['weights'] != {'step3100':.7,'step3200':.3}
            or trial['wrist_sha256'] != read(FROZEN/'wrist/head_override.json')['trained_sha256']
            or ENGINE.sha(package/'cases60.csv') != ENGINE.CSV_SHA or ENGINE.sha(ENGINE.PACKAGE/'cases60.csv') != ENGINE.CSV_SHA
            or [row['case_id'] for row in cases] != CASE_IDS or any(row['policy_seed'] != '42' for row in cases)):
        raise RuntimeError('Expected identical double 70/30 and the verified 60-case official manifest')
    state = {'status':'running', 'experiment':'single-variable-K-and-batch-NS-2x2', 'active':None, 'finished':{},
             'official_cases':cases, 'deadline':deadline.isoformat(), 'package':str(package),
             'package_sha256':trial['package_sha256'], 'wrist_sha256':trial['wrist_sha256'],
             'fallback_manifest_sha256':baseline.verify(), 'k10_formal_mean':str(BASELINE_MEAN),
             'k10_references':[trial[f'round_{i}'] for i in (1,2,3)],
             'panel':{f'k1_round_{i}':{'K':1,'batch':4,'phase_ns':True} for i in (1,2,3)}}
    WRITE(INDEX,state)
    lock = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    with (ROOT/'offline_causal_audit.log').open('x') as log:
        offline = subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'audit_c01_causal_history.py')],
                                   stdout=log, stderr=subprocess.STDOUT)
    state['offline_audit_pid'] = offline.pid
    try:
        screen = execute(state, 'k1_round_1', deadline, lock)
        if not screen:
            state['status'] = 'deadline'
            return
        winner, ref = 10, trial['round_1']
        if Decimal(str(screen['score'])) > BASELINE_MEAN:
            rounds = [screen]
            for i in (2,3):
                result = execute(state, f'k1_round_{i}', deadline, lock)
                if not result:
                    state['status'] = 'deadline'
                    return
                rounds.append(result)
            mean = sum(Decimal(str(row['score'])) for row in rounds) / 3
            state['k1_formal_mean'] = f'{mean:.2f}'
            if mean > BASELINE_MEAN:
                winner, ref = 1, screen
        state['winning_K'] = winner
        state['ablation_reference'] = ref
        for batch, phase in ((1,True),(4,False),(1,False)):
            name = f'k{winner}_b{batch}_ns' + ('10_to_5' if phase else '10')
            state['panel'][name] = {'K':winner, 'batch':batch, 'phase_ns':phase}
            if not execute(state, name, deadline, lock):
                state['status'] = 'deadline'
                return
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        state.update(active=None,finished_at=clock().isoformat())
        state['offline_audit_exit_code'] = offline.poll()
        WRITE(INDEX,state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--trial':
        run_trial(sys.argv[2])
    else:
        main()
