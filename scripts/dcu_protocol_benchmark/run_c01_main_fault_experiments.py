"""Test two isolated main-camera changes from the sealed 65.67-point policy."""
from collections import Counter
from contextlib import contextmanager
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
FALLBACK = ROOT.parent / 'protocol_c01_fallback_6567_20261118'
FROZEN = FALLBACK / 'C01_70_30_NS10_5_B4_65_67'
PRIOR_EXPERIMENT = ROOT.parent / 'protocol_c01_main_fault_experiments_20261118'
INDEX = ROOT / 'comparison.json'
SCREEN_THRESHOLD = 14
FULL_THRESHOLD = 67
PROMOTION_MEAN = Decimal('68.00')
BRANCHES = ('main_medoid', 'main_soup_3100_3200_80_20')
sys.path.insert(0, str(FROZEN))
import evaluate as baseline


ENGINE = baseline.ENGINE
BASE_PACKAGE = ENGINE.PACKAGE
NORMAL = BASE_PACKAGE / 'heads/clean'
MAIN = BASE_PACKAGE / 'heads/step3100'
STEP3200 = ROOT.parents[1] / 'smolvla_start/document_runs/old_midpoint_3100_3200_20261029_2255/old_candidate3200/pretrained_model'
STEP3200_SHA = '2074cb89f3c0cdd20473001944dc0118b631725e60ae66c34f28a120cb18909a'
ORIGINAL_AGGREGATE = baseline.sampler.aggregate
ORIGINAL_TRACE = baseline.trace


def read(path):
    return json.loads(path.read_text())


def prepare_main_soup(branch):
    verified = ROOT.parent / 'protocol_c01_wrist_soup_retry_20261118'
    path = verified / 'run_wrist_soup.py'
    if ENGINE.sha(path) != '5f6b2c2df000d9eeba34cb612b4c8454cd157b2572da5f74e6967f48eddd55b3':
        raise RuntimeError('The audited LoRA merge implementation changed')
    sys.path.insert(0, str(verified))
    import run_wrist_soup as merge_tool

    dest = branch / 'submission'
    source_manifest = read(BASE_PACKAGE / 'manifest.json')
    files = source_manifest['files_sha256']
    for name in files:
        if name == 'candidates.json':
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith('heads/'):
            shutil.copyfile(BASE_PACKAGE / name, target)
        else:
            target.symlink_to(BASE_PACKAGE / name)
    normal_sha = ENGINE.sha(NORMAL / 'adapter_model.safetensors')
    main_sha = ENGINE.sha(MAIN / 'adapter_model.safetensors')
    manifest = read(FROZEN / 'seal_manifest.json')
    if (normal_sha, main_sha) != (manifest['weights']['normal'], manifest['weights']['main_fault']):
        raise RuntimeError('Sealed C01 adapter identity differs')
    tag = 'main_3100_3200'
    merged = dest / 'heads' / tag
    with patch.multiple(merge_tool, C01=MAIN, PRIOR=STEP3200, C01_SHA=main_sha, PRIOR_SHA=STEP3200_SHA, WEIGHTS=(.8, .2)):
        weights = merge_tool.merge(merged)
    weights.update(role='fault', weights={'step3100': .8, 'step3200': .2},
                   source_sha256={'step3100': main_sha, 'step3200': STEP3200_SHA})
    ENGINE.write_json(branch / 'main_override.json', weights)
    candidates = read(BASE_PACKAGE / 'candidates.json')
    candidates['candidates']['c01_triple']['fault'] = tag
    candidates['heads'][tag] = {'path': 'heads/' + tag, 'sha256': weights['trained_sha256']}
    ENGINE.write_json(dest / 'candidates.json', candidates)
    files['candidates.json'] = ENGINE.sha(dest / 'candidates.json')
    for name, digest in weights['files_sha256'].items():
        files[f'heads/{tag}/{name}'] = digest
    ENGINE.write_json(dest / 'manifest.json', source_manifest)
    return weights


def medoid(chunks, k):
    if chunks.ndim != 3 or chunks.shape[0] != 4 or chunks.shape[2] != 7 or chunks.shape[1] < k:
        raise ValueError('Expected four full action samples')
    if not torch.isfinite(chunks).all().item():
        raise ValueError('Non-finite action sample')
    motion = chunks[:, :k, :6].float().flatten(1)
    distances = (motion[:, None] - motion[None, :]).square().mean(dim=-1).sqrt()
    center = distances.sum(dim=1).argmin()
    return chunks.index_select(0, center.reshape(1))


class MainMedoid(baseline.FrozenPolicy):
    def reset(self):
        super().reset()
        self.main_medoid_calls = 0

    def predict_action_chunk(self, batch):
        def aggregate(chunks, k):
            if self.active == 'fault':
                self.main_medoid_calls += 1
                return medoid(chunks, k)
            return ORIGINAL_AGGREGATE(chunks, k)

        with patch.object(baseline.sampler, 'aggregate', aggregate):
            return super().predict_action_chunk(batch)


@contextmanager
def medoid_trace(raw, episode, policy):
    with ORIGINAL_TRACE(raw, episode, policy):
        yield
    episode.summary['main_medoid_calls'] = policy.main_medoid_calls


def run_worker(branch, stage):
    name = branch.name
    output = branch / stage
    ids = tuple(f'{case:02d}' for case in range(21, 41)) if stage == 'main20' else ()
    checksum = ENGINE.sha(FROZEN / 'seal_manifest.json')
    if checksum != read(INDEX)['fallback_manifest_sha256']:
        raise RuntimeError('A run started with the wrong fallback package')
    if name == BRANCHES[0]:
        with patch.multiple(baseline, FrozenPolicy=MainMedoid, trace=medoid_trace):
            baseline.run(output, ids)
    else:
        alternate = branch / 'submission'
        record = read(branch / 'main_override.json')
        expected = alternate / 'heads/main_3100_3200/adapter_model.safetensors'
        if ENGINE.sha(expected) != record['trained_sha256']:
            raise RuntimeError('The experiment does not contain the pinned main-fault merge')
        verify = ENGINE.verify_loaded_adapter

        def verify_role(model, path, role):
            if role == 'fault' and path / 'adapter_model.safetensors' != expected:
                raise RuntimeError('The main-fault experiment did not load its merged adapter')
            return verify(model, path, role)

        with patch.multiple(ENGINE, PACKAGE=alternate, verify_loaded_adapter=verify_role):
            baseline.run(output, ids)


def audit(branch, stage, reference):
    path = branch / stage / 'diagnosis.json'
    report = read(path)
    main_only = stage == 'main20'
    expected = [row for row in reference['results'] if not main_only or row['case']['condition'] == 'main_fault']
    if report['status'] != 'complete' or len(report['results']) != len(expected) or report['head_override'] != reference['head_override']:
        raise RuntimeError('Official run incomplete or wrist adapter changed')
    if any(report['loaded'][role] != reference['loaded'][role] for role in ('default', 'wrist')):
        raise RuntimeError('Normal or wrist adapter loading differs')
    counts, breakdown = Counter(), Counter()
    main_routes, medoid_episodes = 0, 0
    for row, before in zip(report['results'], expected, strict=True):
        if row['case'] != before['case'] or row['config'] != before['config']:
            raise RuntimeError('Official case order or phase settings differ')
        artifact = Path(row['artifact'])
        if ENGINE.sha(artifact) != row['sha256']:
            raise RuntimeError(f'Invalid episode evidence {artifact}')
        episode = read(artifact)
        calls = episode['inference_calls']
        settled = episode['settling']
        if (row['success'] != episode['success'] or row['steps'] != episode['control_steps']
                or not settled['passed'] or settled['steps'] != 10 or settled['action'] != [0] * 7
                or [call['at_control_step'] for call in calls] != list(range(0, row['steps'], 10))
                or not 0 < row['steps'] <= 500 or (not row['success'] and row['steps'] != 500)):
            raise RuntimeError(f'Official rollout differs: {artifact}')
        group = row['case']['condition']
        mode = row['case']['fault_type']
        if mode != 'none':
            camera = row['case']['fault_camera'].rsplit('.', 1)[-1]
            if (len({call['input_sha256'][camera] for call in calls}) != 1
                    or any(call['fault_input_all_zero'] != (mode == 'zero') for call in calls)):
                raise RuntimeError(f'Fault injection differs: {artifact}')
        used_main = any(call['adapter'] == 'fault' for call in calls)
        used_medoid = row['diagnostic'].get('main_medoid_calls', 0) > 0
        if (used_main or used_medoid) and group != 'main_fault':
            raise RuntimeError('Main-only change activated outside the main-fault scene')
        main_routes += used_main
        medoid_episodes += used_medoid
        counts[group] += row['success']
        if group == 'main_fault':
            breakdown[mode] += row['success']
    if main_routes != 20 or (branch.name == BRANCHES[0] and medoid_episodes == 0):
        raise RuntimeError('The requested main camera branch was not activated')
    result = {'cases': len(expected), 'M': counts['main_fault'], 'main_by_fault': dict(breakdown),
              'main_policy_episodes': main_routes, 'medoid_episodes': medoid_episodes,
              'report': str(path), 'report_sha256': ENGINE.sha(path)}
    if not main_only:
        c, m, w = [counts[k] for k in ('clean', 'main_fault', 'wrist_fault')]
        result.update(C=c, W=w, score=2*c + 1.5*(m+w))
        if report['scores'][baseline.ARM] != {k: result[k] for k in ('C', 'M', 'W', 'score')}:
            raise RuntimeError('Official score differs from independent counts')
    return result


def run_stage(branch, stage, state, reference, lock):
    state['active'] = {'branch': branch.name, 'stage': stage}
    ENGINE.write_json(INDEX, state)
    with (branch / f'{stage}.log').open('x') as log:
        subprocess.run([sys.executable, '-B', '-u', __file__, '--worker', branch.name, stage], check=True,
                       stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock,))
    result = audit(branch, stage, reference)
    state['branches'][branch.name][stage] = result
    ENGINE.write_json(INDEX, state)
    return result


def main():
    checksum = baseline.verify()
    if read(FALLBACK / 'status.json')['status'] != 'complete':
        raise RuntimeError('Wait for standalone verification of the sealed fallback')
    state = {'status': 'running', 'active': None, 'branches': {}, 'fallback_manifest_sha256': checksum,
             'gates': {'main20': SCREEN_THRESHOLD, 'full60': FULL_THRESHOLD, 'formal180_mean': str(PROMOTION_MEAN)}}
    ENGINE.write_json(INDEX, state)
    reference = read(FROZEN / 'evidence/round_1/diagnosis.json')
    lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        prior = read(PRIOR_EXPERIMENT / 'comparison.json') if ROOT != PRIOR_EXPERIMENT else None
        prior_medoid = prior['branches'][BRANCHES[0]]['main20'] if prior else None
        eligible = []
        for name in BRANCHES:
            branch = ROOT / name
            if name == BRANCHES[0] and prior_medoid is not None:
                if (prior['fallback_manifest_sha256'] != checksum or prior_medoid['M'] >= SCREEN_THRESHOLD
                        or ENGINE.sha(Path(prior_medoid['report'])) != prior_medoid['report_sha256']):
                    raise RuntimeError('The completed Medoid screen cannot be reused')
                state['branches'][name] = {'main20': prior_medoid, 'reused': True}
                continue
            branch.mkdir()
            state['branches'][name] = {}
            if name == BRANCHES[1]:
                state['branches'][name]['main_override'] = prepare_main_soup(branch)
            result = run_stage(branch, 'main20', state, reference, lock_fd)
            if result['M'] >= SCREEN_THRESHOLD:
                eligible.append(branch)
        finalists = []
        for branch in eligible:
            result = run_stage(branch, 'full60', state, reference, lock_fd)
            if result['score'] >= FULL_THRESHOLD:
                finalists.append((result['score'], result['M'], branch))
        if finalists:
            selected = max(finalists, key=lambda item: item[:2])[-1]
            rounds = [run_stage(selected, f'round_{ordinal}', state, reference, lock_fd) for ordinal in (1, 2, 3)]
            avg = sum(Decimal(str(round_['score'])) for round_ in rounds) / 3
            state.update(finalist=selected.name, formal_mean=str(avg.quantize(Decimal('.01'), rounding=ROUND_HALF_UP)),
                         eligible_to_replace=avg >= PROMOTION_MEAN)
        state.update(status='complete', active=None)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker' and sys.argv[2] in BRANCHES:
        run_worker(ROOT / sys.argv[2], sys.argv[3])
    else:
        main()
