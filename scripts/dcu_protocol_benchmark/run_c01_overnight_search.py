"""Run independent, time-bounded official screens from the evaluated C01 dual-soup branch."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
FALLBACK = CASE / 'protocol_c01_fallback_6567_20261118/C01_70_30_NS10_5_B4_65_67'
MAIN_RESULTS = CASE / 'protocol_c01_main_fault_experiments_retry_20261118'
MAIN_VARIANT = MAIN_RESULTS / 'main_soup_3100_3200_80_20'
MAIN_PACKAGE = MAIN_VARIANT / 'submission'
WRIST_MERGE = CASE / 'protocol_c01_wrist_soup_retry_20261118'
STEP3200 = CASE.parent / 'smolvla_start/document_runs/old_midpoint_3100_3200_20261029_2255/old_candidate3200/pretrained_model'
STEP3200_SHA = '2074cb89f3c0cdd20473001944dc0118b631725e60ae66c34f28a120cb18909a'
INDEX = ROOT / 'comparison.json'
SPEC = ROOT / 'trials.json'
GROUPS = ('clean', 'main_fault', 'wrist_fault')
sys.path.insert(0, str(FALLBACK))
import evaluate as reference


ENGINE = reference.ENGINE
ORIGINAL_TRACE = reference.trace
ORIGINAL_REPEAT = reference.sampler.repeat_observation
ORIGINAL_AGGREGATE = reference.sampler.aggregate
POLICY = reference.FrozenPolicy
WRITE = ENGINE.write_json


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc)


class NormalBrightness(POLICY):
    def reset(self):
        super().reset()
        self.brightness_calls = 0

    def predict_action_chunk(self, batch):
        def repeat(processed):
            copied = ORIGINAL_REPEAT(processed)
            if self.active == 'default' and set(self.health.cameras) <= self.health.changed_from_initial:
                for key, pixels in copied.items():
                    if key.startswith('observation.images.') and isinstance(pixels, torch.Tensor):
                        changed = pixels.clone()
                        changed[2:3] = (changed[2:3] * .98).clamp(0, 1)
                        changed[3:4] = (changed[3:4] * 1.02).clamp(0, 1)
                        copied[key] = changed
                self.brightness_calls += 1
            return copied

        with patch.object(reference.sampler, 'repeat_observation', repeat):
            return super().predict_action_chunk(batch)


class MainTransportNS10(POLICY):
    def reset(self):
        super().reset()
        self.main_transport_ns10_calls = 0

    def predict_action_chunk(self, batch):
        predict = self.model.predict_action_chunk

        def after_route(processed):
            if self.active == 'fault' and self.transport:
                self.model.config.num_steps = 10
                self.main_transport_ns10_calls += 1
            return predict(processed)

        with patch.object(self.model, 'predict_action_chunk', after_route):
            return super().predict_action_chunk(batch)


class MainBlackMedoid(POLICY):
    def reset(self):
        super().reset()
        self.main_black_medoid_calls = 0

    def predict_action_chunk(self, batch):
        def aggregate(chunks, k):
            cameras = (self.detected_fault or {}).get('cameras', {})
            if self.active != 'fault' or cameras.get('observation.images.camera1') != 'zero':
                return ORIGINAL_AGGREGATE(chunks, k)
            self.main_black_medoid_calls += 1
            motion = chunks[:, :k, :6].float().flatten(1)
            distances = (motion[:, None] - motion[None, :]).square().mean(dim=-1).sqrt()
            center = distances.sum(dim=1).argmin()
            return chunks.index_select(0, center.reshape(1))

        with patch.object(reference.sampler, 'aggregate', aggregate):
            return super().predict_action_chunk(batch)


class MainTransportBatch4(POLICY):
    transport_role = 'fault'

    def reset(self):
        super().reset()
        self.transport_b4_calls = 0

    def predict_action_chunk(self, batch):
        if self.active != self.transport_role or not self.transport or not self.ensemble_finished_approach:
            return super().predict_action_chunk(batch)
        self.ensemble_finished_approach = False
        try:
            block = super().predict_action_chunk(batch)
            self.transport_b4_calls += 1
            return block
        finally:
            self.ensemble_finished_approach = True


class WristTransportBatch4(MainTransportBatch4):
    transport_role = 'wrist'


class NormalTransportNS10(POLICY):
    def reset(self):
        super().reset()
        self.normal_transport_ns10_calls = 0

    def predict_action_chunk(self, batch):
        predict = self.model.predict_action_chunk

        def after_route(processed):
            if (self.active == 'default' and self.transport
                    and set(self.health.cameras) <= self.health.changed_from_initial):
                self.model.config.num_steps = 10
                self.normal_transport_ns10_calls += 1
            return predict(processed)

        with patch.object(self.model, 'predict_action_chunk', after_route):
            return super().predict_action_chunk(batch)


@contextmanager
def trial_trace(raw, episode, policy):
    with ORIGINAL_TRACE(raw, episode, policy):
        yield
    for key in ('brightness_calls', 'main_transport_ns10_calls', 'main_black_medoid_calls',
                'normal_transport_ns10_calls'):
        if hasattr(policy, key):
            episode.summary[key] = getattr(policy, key)
    if hasattr(policy, 'transport_b4_calls'):
        prefix = 'main' if policy.transport_role == 'fault' else 'wrist'
        episode.summary[f'{prefix}_transport_b4_calls'] = policy.transport_b4_calls


def merge_module():
    sys.path.insert(0, str(WRIST_MERGE))
    import run_wrist_soup as merge_tool

    entry = WRIST_MERGE / 'run_wrist_soup.py'
    if ENGINE.sha(entry) != '5f6b2c2df000d9eeba34cb612b4c8454cd157b2572da5f74e6967f48eddd55b3':
        raise RuntimeError('The verified wrist merge code changed')
    return merge_tool


def wrist_assets(branch, trial):
    merge_tool = merge_module()
    assets = branch / 'assets/wrist'
    assets.mkdir(parents=True)
    with patch.object(merge_tool, 'WEIGHTS', tuple(trial['weights'])):
        override = merge_tool.merge(assets / 'trained_head')
    WRITE(assets / 'head_override.json', override)
    return override


def clone_package(base, dest):
    manifest = read(base / 'manifest.json')
    for name in manifest['files_sha256']:
        if name == 'candidates.json':
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith('heads/'):
            shutil.copyfile(base / name, target)
        else:
            target.symlink_to(base / name)
    return manifest


def main_assets(branch, trial):
    merge_tool = merge_module()
    base = FALLBACK / 'protocol_comparison_20261115/submission'
    dest = branch / 'submission'
    frozen = clone_package(base, dest)
    files = frozen['files_sha256']
    current = base / 'heads/step3100'
    digest = ENGINE.sha(current / 'adapter_model.safetensors')
    with patch.multiple(merge_tool, C01=current, PRIOR=STEP3200, C01_SHA=digest, PRIOR_SHA=STEP3200_SHA,
                        WEIGHTS=tuple(trial['weights'])):
        override = merge_tool.merge(dest / 'heads/main_blend')
    override.update(role='fault', weights=dict(zip(('step3100', 'step3200'), trial['weights'], strict=True)),
                    source_sha256={'step3100': digest, 'step3200': STEP3200_SHA})
    candidates = read(base/'candidates.json')
    candidates['candidates']['c01_triple']['fault'] = 'main_blend'
    candidates['heads']['main_blend'] = {'path': 'heads/main_blend', 'sha256': override['trained_sha256']}
    WRITE(dest/'candidates.json', candidates)
    files['candidates.json'] = ENGINE.sha(dest/'candidates.json')
    files.update({f'heads/main_blend/{name}': value for name, value in override['files_sha256'].items()})
    WRITE(dest/'manifest.json', frozen)
    WRITE(branch/'main_override.json', override)
    return override


def normal_assets(branch, trial):
    checkpoint = read(ROOT/'training.json')['checkpoints'][str(trial['step'])]
    export = Path(checkpoint['path'])
    if (not export.resolve().is_relative_to(ROOT.resolve())
            or ENGINE.sha(export/'adapter_model.safetensors') != checkpoint['sha256']):
        raise RuntimeError('The independent rank-four checkpoint changed')
    dest = branch/'submission'
    manifest = clone_package(MAIN_PACKAGE, dest)
    folder = dest/'heads/normal_residual'
    shutil.copytree(export, folder, copy_function=shutil.copyfile)
    candidates = read(MAIN_PACKAGE/'candidates.json')
    candidates['candidates']['c01_triple']['default'] = 'normal_residual'
    candidates['heads']['normal_residual'] = {'path': 'heads/normal_residual', 'sha256': checkpoint['sha256']}
    WRITE(dest/'candidates.json', candidates)
    files = manifest['files_sha256']
    files['candidates.json'] = ENGINE.sha(dest/'candidates.json')
    files.update({f'heads/normal_residual/{item.name}': ENGINE.sha(item) for item in folder.iterdir()})
    WRITE(dest/'manifest.json', manifest)
    return checkpoint


def load_cases():
    listing = MAIN_PACKAGE / 'cases60.csv'
    if ENGINE.sha(listing) != '45832146c8e6fe86b5d179d14fb2870fdb54cbde04523c24046b7e20f3bfad48':
        raise RuntimeError('Official cases changed')
    with listing.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def run_worker(name, stage):
    state = read(INDEX)
    if ENGINE.sha(FALLBACK / 'seal_manifest.json') != state['fallback_manifest_sha256']:
        raise RuntimeError('A worker could not verify its sealed fallback identity')
    if ENGINE.sha(MAIN_PACKAGE / 'manifest.json') != state['starting_model_package_sha256']:
        raise RuntimeError('A worker could not verify the experimental starting model')
    trial_record = state['trials'][name]
    trial = trial_record['configuration']
    stage_root = ROOT / name
    package = stage_root / 'submission' if trial['kind'] in ('main_merge', 'normal_residual') else MAIN_PACKAGE
    if ENGINE.sha(package / 'manifest.json') != trial_record['package_sha256']:
        raise RuntimeError('A worker could not verify its experimental main adapter package')
    ids = tuple(row['case_id'] for row in load_cases() if row['condition'] == trial['condition']) if stage == 'screen20' else ()
    if ids and len(ids) != 20:
        raise RuntimeError('The selective screen must use all 20 official scene cases')
    policy = {'wrist_merge': POLICY, 'normal_brightness': NormalBrightness,
              'main_transport_ns10': MainTransportNS10, 'main_black_medoid': MainBlackMedoid,
              'main_transport_b4': MainTransportBatch4, 'normal_transport_ns10': NormalTransportNS10,
              'wrist_transport_b4': WristTransportBatch4, 'main_merge': POLICY,
              'normal_residual': POLICY, 'baseline_repeat': POLICY}[trial['kind']]
    different_wrist = patch.object(reference, 'ROOT', stage_root / 'assets') if trial['kind'] == 'wrist_merge' else nullcontext()
    with different_wrist, patch.object(ENGINE, 'PACKAGE', package), patch.multiple(
            reference, FrozenPolicy=policy, trace=trial_trace):
        reference.run(stage_root / stage, ids)


def audit(name, stage, trial_record, state):
    path = ROOT / name / stage / 'diagnosis.json'
    report = read(path)
    trial = trial_record['configuration']
    cases = load_cases()
    if stage == 'screen20':
        cases = [row for row in cases if row['condition'] == trial['condition']]
    if (report['status'] != 'complete' or report['package_sha256'] != trial_record['package_sha256']
            or [row['case'] for row in report['results']] != cases
            or report['head_override']['trained_sha256'] != trial_record['wrist_sha256']
            or any(entry['max_error'] for entry in report['loaded'].values())):
        raise RuntimeError(f'Evaluation or adapter binding differs in {path}')
    counts, fault_counts, effect_counts = Counter(), Counter(), Counter()
    for row in report['results']:
        case = row['case']
        ep = Path(row['artifact'])
        if ENGINE.sha(ep) != row['sha256']:
            raise RuntimeError(f'Episode checksum differs: {ep}')
        rollout = read(ep)
        settling = rollout['settling']
        calls = rollout['inference_calls']
        if (not settling['passed'] or settling['steps'] != 10 or settling['action'] != [0]*7
                or [event['at_control_step'] for event in calls] != list(range(0, row['steps'], 10))
                or row['steps'] != rollout['control_steps'] or row['success'] != rollout['success']
                or not 0 < row['steps'] <= 500 or (not row['success'] and row['steps'] != 500)):
            raise RuntimeError(f'Official control contract differs: {ep}')
        mode = case['fault_type']
        condition = case['condition']
        if mode != 'none':
            camera = case['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (mode == 'zero') for call in calls)):
                raise RuntimeError(f'Fault injection differs: {ep}')
        used = {call['adapter'] for call in calls}
        assigned = dict(zip(GROUPS, ('default', 'fault', 'wrist'), strict=True))[condition]
        if assigned not in used or not used <= {'default', assigned}:
            raise RuntimeError(f'Unexpected camera-head route: {ep}')
        for key, target in (('brightness_calls', 'clean'), ('main_transport_ns10_calls', 'main_fault'),
                            ('main_transport_b4_calls', 'main_fault'), ('normal_transport_ns10_calls', 'clean'),
                            ('wrist_transport_b4_calls', 'wrist_fault')):
            activated = row['diagnostic'].get(key, 0) > 0
            if activated and condition != target:
                raise RuntimeError(f'Unexpected experimental activation: {ep}')
            effect_counts[key] += activated
        black_medoid = row['diagnostic'].get('main_black_medoid_calls', 0) > 0
        if black_medoid and (condition != 'main_fault' or mode != 'zero'):
            raise RuntimeError(f'Black-camera aggregation activated outside its routing: {ep}')
        effect_counts['main_black_medoid_calls'] += black_medoid
        counts[condition] += row['success']
        fault_counts[f'{condition}/{mode}'] += row['success']
    result = {'cases': len(cases), 'counts': dict(counts), 'by_fault': dict(fault_counts), 'activated_episodes': dict(effect_counts),
              'report': str(path), 'report_sha256': ENGINE.sha(path)}
    if len(cases) == 60:
        c, m, w = [counts[group] for group in GROUPS]
        result.update(C=c, M=m, W=w, score=2*c+1.5*(m+w))
        if report['scores'][reference.ARM] != {key: result[key] for key in ('C', 'M', 'W', 'score')}:
            raise RuntimeError('Independent score recount differs')
    return result


def run_stage(name, stage, state, deadline, lock_fd):
    state['active'] = {'branch': name, 'stage': stage, 'started_at': now().isoformat()}
    WRITE(INDEX, state)
    with (ROOT / name / f'{stage}.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--worker', name, stage], stdout=log,
                                 stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        state['active']['pid'] = child.pid
        WRITE(INDEX, state)
        try:
            code = child.wait(timeout=max(1, (deadline - now()).total_seconds()))
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return None
        if code:
            raise subprocess.CalledProcessError(code, child.args)
    result = audit(name, stage, state['trials'][name], state)
    state['trials'][name][stage] = {**result, 'evaluation_pid': child.pid}
    WRITE(INDEX, state)
    return result


def attempt(name, stage, state, deadline, lock_fd):
    try:
        return run_stage(name, stage, state, deadline, lock_fd)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        state['trials'][name].setdefault('errors', {})[stage] = repr(error)
        WRITE(INDEX, state)
        print(f'Failed {name}/{stage}: {error}', flush=True)
        return None


def reuse_screen(trial, current):
    origin = trial['reuse_screen']
    if not origin.replace('_', '').isalnum() or not origin.startswith('protocol_c01_overnight'):
        raise ValueError('Unexpected archived screen location')
    index = read(CASE / origin / 'comparison.json')
    previous = index['trials'][trial['name']]
    result = previous['screen20']
    if (index['status'] != 'complete' or index['fallback_manifest_sha256'] != current['fallback_manifest_sha256']
            or index['starting_model_package_sha256'] != current['starting_model_package_sha256']
            or previous['wrist_sha256'] != current['trials'][trial['name']]['wrist_sha256']
            or any(previous['configuration'].get(key) != trial.get(key) for key in ('kind', 'condition', 'weights'))
            or ENGINE.sha(Path(result['report'])) != result['report_sha256'] or result['cases'] != 20):
        raise RuntimeError('The archived trial does not match the independent screen')
    return {**result, 'reused': True}


def run_training(state, deadline, lock_fd):
    state['active'] = {'branch': 'normal_rank4', 'stage': 'training', 'started_at': now().isoformat()}
    WRITE(INDEX, state)
    with (ROOT/'training.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-B', '-u', str(ROOT/'train_c01_normal_rank4_short.py')], stdout=log,
                                 stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        try:
            code = child.wait(timeout=max(1, (deadline - now()).total_seconds()))
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return False
        if code:
            raise subprocess.CalledProcessError(code, child.args)
    state['training'] = read(ROOT/'training.json')
    if state['training']['status'] != 'complete' or state['training']['updates'] != 80:
        raise RuntimeError('The short residual training did not complete')
    return True


def main():
    spec = read(SPEC)
    deadline = datetime.fromisoformat(spec['deadline'])
    fallback_sha = reference.verify()
    main_run = read(MAIN_RESULTS / 'comparison.json')
    if (main_run['status'] != 'complete' or main_run['formal_mean'] != '67.83'
            or main_run['fallback_manifest_sha256'] != fallback_sha):
        raise RuntimeError('The independently evaluated main-soup starting point changed')
    baseline_wrist = read(FALLBACK / 'wrist/head_override.json')['trained_sha256']
    main_sha = ENGINE.sha(MAIN_PACKAGE / 'heads/main_3100_3200/adapter_model.safetensors')
    if main_sha != 'b315d4408987ad8e8aab3d790774abdeaf7acb3b23e464ee3acdd1ae3f5c1200':
        raise RuntimeError('The starting main-fault adapter changed')
    state = {'status': 'running', 'active': None, 'started_at': now().isoformat(), 'deadline': spec['deadline'],
             'fallback_manifest_sha256': fallback_sha, 'starting_model_package_sha256': ENGINE.sha(MAIN_PACKAGE/'manifest.json'),
             'trials': {}, 'eligible_to_replace': [], 'promotion_mean': '68.00', 'deferred': []}
    WRITE(INDEX, state)
    try:
        lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
        if spec.get('train_normal_rank4'):
            prerequisites = [read(CASE / folder / 'comparison.json') for folder in (
                'protocol_c01_overnight_20261119', 'protocol_c01_overnight_phase2_20261119',
                'protocol_c01_overnight_phase3_20261119')]
            if any(value['status'] != 'complete' or value['eligible_to_replace'] for value in prerequisites):
                state.update(status='skipped', reason='zero-training search requirement')
                return
            if (deadline - now()).total_seconds() < 36000:
                state.update(status='skipped', reason='less than ten hours remain for checkpoint screening and formal runs')
                return
            if not run_training(state, deadline, lock_fd):
                state.update(status='deadline', active=None)
                return
        screened = []
        full = []
        for trial in spec['trials']:
            name = trial['name']
            if not name.replace('_', '').isalnum() or name in state['trials']:
                raise ValueError('Invalid or duplicate trial name')
            if (deadline - now()).total_seconds() < 2400:
                state['deferred'].append({'trial': name, 'stage': 'screen20', 'reason': 'deadline'})
                continue
            branch = ROOT / name
            branch.mkdir()
            wrist = wrist_assets(branch, trial)['trained_sha256'] if trial['kind'] == 'wrist_merge' else baseline_wrist
            state['trials'][name] = {'configuration': trial, 'wrist_sha256': wrist,
                                      'package_sha256': state['starting_model_package_sha256']}
            if trial['kind'] == 'main_merge':
                state['trials'][name]['main_override'] = main_assets(branch, trial)
                state['trials'][name]['package_sha256'] = ENGINE.sha(branch/'submission/manifest.json')
            if trial['kind'] == 'normal_residual':
                state['trials'][name]['normal_override'] = normal_assets(branch, trial)
                state['trials'][name]['package_sha256'] = ENGINE.sha(branch/'submission/manifest.json')
            if 'reuse_screen' in trial:
                result = reuse_screen(trial, state)
                state['trials'][name]['screen20'] = result
                WRITE(INDEX, state)
            else:
                result = attempt(name, 'screen20', state, deadline, lock_fd)
            if result is None:
                continue
            if result['counts'].get(trial['condition'], 0) >= trial['gate']:
                if 'reuse_screen' in trial and spec.get('priority_full_after_reused_screen'):
                    if (deadline - now()).total_seconds() < 7200:
                        state['deferred'].append({'trial': name, 'stage': 'full60', 'reason': 'deadline'})
                        continue
                    validation = attempt(name, 'full60', state, deadline, lock_fd)
                    if validation and validation['score'] >= 67:
                        full.append((validation['score'], name))
                else:
                    screened.append(name)
        if spec.get('train_normal_rank4'):
            screened.sort(key=lambda name: (-state['trials'][name]['screen20']['counts']['clean'],
                                            state['trials'][name]['configuration']['step']))
            screened = screened[:2]
        for name in screened:
            if (deadline - now()).total_seconds() < 7200:
                state['deferred'].append({'trial': name, 'stage': 'full60', 'reason': 'deadline'})
                continue
            result = attempt(name, 'full60', state, deadline, lock_fd)
            if result and result['score'] >= 67:
                full.append((result['score'], name))
        ranked = sorted(full, key=lambda item: (-item[0], item[1]))
        if spec.get('train_normal_rank4'):
            ranked = ranked[:1]
        for _, name in ranked:
            if (deadline - now()).total_seconds() < 21600:
                state['deferred'].append({'trial': name, 'stage': 'formal180', 'reason': 'deadline'})
                continue
            rounds = []
            for ordinal in (1, 2, 3):
                result = attempt(name, f'round_{ordinal}', state, deadline, lock_fd)
                if result is None:
                    break
                rounds.append(Decimal(str(result['score'])))
            if len(rounds) == 3:
                mean = sum(rounds) / 3
                state['trials'][name]['formal_mean'] = str(mean.quantize(Decimal('.01'), rounding=ROUND_HALF_UP))
                if mean >= Decimal(state['promotion_mean']):
                    state['eligible_to_replace'].append(name)
                WRITE(INDEX, state)
        state.update(status='complete' if now() < deadline else 'deadline', active=None, finished_at=now().isoformat())
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        WRITE(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        run_worker(*sys.argv[2:])
    else:
        main()
