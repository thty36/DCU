"""Compare execution K=1 on the historical 3100 and three strongest formal profiles."""
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
FROZEN = PROJECT / 'protocol_c01_fallback_6567_20261118/C01_70_30_NS10_5_B4_65_67'
MAIN80 = PROJECT / 'protocol_c01_main_fault_experiments_retry_20261118/main_soup_3100_3200_80_20/submission'
STATES = ('protocol_c01_overnight_20261119', 'protocol_c01_overnight_phase2_20261119',
          'protocol_c01_overnight_phase3_20261119')
INDEX = ROOT / 'comparison.json'
sys.path.insert(0, str(FROZEN))
import evaluate as baseline


BASE = baseline.ablation
ENGINE = baseline.ENGINE
ORIGINAL_PACKAGE = ENGINE.PACKAGE
GROUPS = ('clean', 'main_fault', 'wrist_fault')
ARM = 'phase_ns5'
WRITE = ENGINE.write_json


def read(path):
    return json.loads(path.read_text())


def clock():
    return datetime.now(timezone.utc)


def package_identity(package):
    return ENGINE.sha(package/'manifest.json')


def prepare_dual():
    dest = ROOT/'historical_3100/submission'
    manifest = read(ORIGINAL_PACKAGE/'manifest.json')
    for name in manifest['files_sha256']:
        if name == 'candidates.json':
            continue
        out = dest/name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith('heads/'):
            shutil.copyfile(ORIGINAL_PACKAGE/name, out)
        else:
            out.symlink_to(ORIGINAL_PACKAGE/name)
    bundle = read(ORIGINAL_PACKAGE/'candidates.json')
    roles = bundle['candidates']['step3100_dual']
    if roles != {'default':'clean', 'fault':'step3100'}:
        raise RuntimeError('Unexpected historical 3100 head mapping')
    bundle['candidates']['c01_triple'] = roles
    WRITE(dest/'candidates.json', bundle)
    manifest['files_sha256']['candidates.json'] = ENGINE.sha(dest/'candidates.json')
    WRITE(dest/'manifest.json', manifest)
    return dest


def candidate(name, mean, package, wrist=None, ensembling=True, phase=True, policy=None, source=None):
    return {'name': name, 'previous_formal_mean': mean, 'package': str(package),
            'package_sha256': package_identity(package), 'wrist': str(wrist) if wrist else None,
            'wrist_sha256': read(wrist/'head_override.json')['trained_sha256'] if wrist else None,
            'batch4_grasp': ensembling, 'ns10_to_5': phase, 'policy_kind': policy, 'policy_source': source}


def select_panel():
    wrist = FROZEN/'wrist'
    recorded = [candidate('main80_wrist70', '67.83', MAIN80, wrist),
                candidate('original_main_wrist70', '65.67', ORIGINAL_PACKAGE, wrist),
                candidate('original_three_head_ensemble', '62.00', ORIGINAL_PACKAGE)]
    for name in STATES:
        folder = PROJECT/name
        report = read(folder/'comparison.json')
        script = folder/'run_c01_overnight_search.py'
        script_sha = read(folder/'launch.json')['script_sha256']
        if not any(result.get('formal_mean') for result in report.get('trials', {}).values()):
            continue
        if ENGINE.sha(script) != script_sha:
            raise RuntimeError(f'Historical evaluated source changed: {folder}')
        for variant, result in report.get('trials', {}).items():
            if not result.get('formal_mean'):
                continue
            variant_dir = folder/variant
            configuration = result['configuration']
            kind = configuration['kind']
            package = variant_dir/'submission' if kind in ('main_merge', 'normal_residual') else MAIN80
            actual_wrist = variant_dir/'assets/wrist' if kind == 'wrist_merge' else wrist
            profile = candidate(variant, result['formal_mean'], package, actual_wrist, policy=kind,
                                source={'path':str(script),'sha256':script_sha})
            if (profile['wrist_sha256'] != result['wrist_sha256']
                    or profile['package_sha256'] != result['package_sha256']):
                raise RuntimeError(f'Historical policy artifact changed: {variant}')
            recorded.append(profile)
    top = sorted(recorded, key=lambda row: -Decimal(row['previous_formal_mean']))[:3]
    return [candidate('historical_3100', None, prepare_dual(), ensembling=False, phase=False), *top]


def selected_policy(profile):
    if not profile['batch4_grasp']:
        return BASE.AblationPolicy, BASE.record_rollout
    kind = profile['policy_kind']
    if not kind or kind in ('wrist_merge', 'main_merge', 'baseline_repeat', 'normal_residual'):
        return baseline.FrozenPolicy, baseline.trace
    path = Path(profile['policy_source']['path'])
    if ENGINE.sha(path) != profile['policy_source']['sha256']:
        raise RuntimeError('Profile implementation changed since selection')
    spec = importlib.util.spec_from_file_location('evaluated_experimental_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = {'normal_brightness':'NormalBrightness', 'main_black_medoid':'MainBlackMedoid',
              'main_transport_ns10':'MainTransportNS10', 'main_transport_b4':'MainTransportBatch4',
              'normal_transport_ns10':'NormalTransportNS10', 'wrist_transport_b4':'WristTransportBatch4'}[kind]
    return getattr(module, policy), module.trial_trace


def run_trial(name):
    profile = next(item for item in read(INDEX)['panel'] if item['name'] == name)
    package = Path(profile['package'])
    if package_identity(package) != profile['package_sha256']:
        raise RuntimeError('A selected package changed')
    folder = ROOT/name/'official60'
    folder.mkdir(parents=True)
    if profile['wrist']:
        wrist = Path(profile['wrist'])
        shutil.copyfile(wrist/'head_override.json', folder/'head_override.json')
        shutil.copytree(wrist/'trained_head', folder/'trained_head', copy_function=shutil.copyfile)
    WRITE(folder/'confirmation.json', {ARM:{'phase_ns':5}})
    policy, trace = selected_policy(profile)
    frozen_plan = BASE.plan

    class K1Policy(policy):
        def predict_action_chunk(self, batch):
            if not profile['batch4_grasp']:
                return super().predict_action_chunk(batch)
            # Preserve the candidate's ten-step distance metric when selecting samples.
            # The rollout still executes a single action from the selected chunk.
            config = self.config
            self.config = {**config, 'K': 10}
            try:
                return super().predict_action_chunk(batch)
            finally:
                self.config = config

    def k1_plan(cases, variants):
        plan = frozen_plan(cases, variants)
        for row in plan:
            row['config']['K'] = 1
            if not profile['ns10_to_5']:
                row['config'].pop('phase_ns')
        return plan

    with patch.object(ENGINE, 'PACKAGE', package), patch.multiple(
            BASE, ROOT=folder, AblationPolicy=K1Policy, record_rollout=trace, plan=k1_plan):
        BASE.main()


def audit(profile, chosen):
    path = ROOT / profile['name'] / 'official60/diagnosis.json'
    report = read(path)
    if (report['status'] != 'complete' or report['package_sha256'] != profile['package_sha256']
            or [row['case'] for row in report['results']] != chosen
            or (report.get('head_override') or {}).get('trained_sha256') != profile['wrist_sha256']):
        raise RuntimeError('Wrong run, checkpoint or case coverage')
    success, decisions = Counter(), 0
    for row in report['results']:
        case = row['case']
        source = Path(row['artifact'])
        if ENGINE.sha(source) != row['sha256']:
            raise RuntimeError(f'Episode artifact differs: {source}')
        item = read(source)
        settled, calls = item['settling'], item['inference_calls']
        if (row['config']['K'] != 1 or [call['at_control_step'] for call in calls] != list(range(row['steps']))
                or not settled['passed'] or settled['steps'] != 10 or settled['action'] != [0]*7
                or item['success'] != row['success'] or item['control_steps'] != row['steps']
                or not 0 < row['steps'] <= 500 or (not row['success'] and row['steps'] != 500)):
            raise RuntimeError(f'Wrong K=1 official control behavior: {source}')
        if case['fault_type'] != 'none':
            camera = case['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (case['fault_type'] == 'zero') for call in calls)):
                raise RuntimeError(f'Official fault input differs: {source}')
        decisions += len(calls)
        success[case['condition']] += row['success']
    c, m, w = (success[group] for group in GROUPS)
    score = {'C':c, 'M':m, 'W':w, 'score':2*c+1.5*(m+w)}
    if score != report['scores'][ARM]:
        raise RuntimeError('K=1 score differs from case count')
    return {**score, 'cases':60, 'decisions':decisions, 'report':str(path),'report_sha256':ENGINE.sha(path)}


def main():
    deadline = datetime.fromisoformat(read(ROOT/'task.json')['deadline'])
    fallback_sha = baseline.verify()
    case_file = ORIGINAL_PACKAGE/'cases60.csv'
    if ENGINE.sha(case_file) != '45832146c8e6fe86b5d179d14fb2870fdb54cbde04523c24046b7e20f3bfad48':
        raise RuntimeError('The official case manifest changed')
    with case_file.open(encoding='utf-8-sig', newline='') as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 60 or any(row['policy_seed'] != '42' for row in cases):
        raise RuntimeError('Expected official seed and case count')
    state = {'status':'running','K':1,'deadline':deadline.isoformat(),'active':None,'panel':select_panel(),
             'finished':{},'deferred':[], 'errors':{},'fallback_manifest_sha256':fallback_sha}
    WRITE(INDEX, state)
    lock = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        for profile in state['panel']:
            name = profile['name']
            remaining = (deadline - clock()).total_seconds()
            if remaining < 120:
                state['deferred'].append(name)
                continue
            folder = ROOT/name
            folder.mkdir(exist_ok=True)
            state['active'] = {'name':name,'started_at':clock().isoformat()}
            WRITE(INDEX, state)
            with (folder/'evaluation.log').open('x') as log:
                child = subprocess.Popen([sys.executable,'-B','-u',__file__,'--trial',name],stdout=log,
                                         stderr=subprocess.STDOUT,pass_fds=(lock,))
                state['active']['pid'] = child.pid
                WRITE(INDEX,state)
                try:
                    code = child.wait(timeout=max(1, (deadline - clock()).total_seconds()))
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    archive = folder/'official60/diagnosis.json'
                    state['interrupted'] = {'name':name,'cases':len(read(archive)['results']) if archive.is_file() else 0}
                    continue
            try:
                if code:
                    raise subprocess.CalledProcessError(code,child.args)
                state['finished'][name] = audit(profile,cases)
            except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
                state['errors'][name] = repr(error)
            WRITE(INDEX,state)
        status = 'deadline' if 'interrupted' in state or state['deferred'] else 'complete'
        state.update(status='failed' if state['errors'] and status == 'complete' else status, active=None)
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        state['finished_at'] = clock().isoformat()
        WRITE(INDEX,state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--trial':
        run_trial(sys.argv[2])
    else:
        main()
