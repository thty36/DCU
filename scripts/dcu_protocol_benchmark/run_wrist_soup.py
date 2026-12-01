"""Screen a 70/30 wrist-only LoRA interpolation after ensemble acceptance."""
import ast
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import FunctionType
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parent
ACCEPTANCE = ROOT.parent / 'protocol_c01_ensemble_three_20261118'
INDEX = ROOT / 'comparison.json'
OVERRIDE_ENGINE = ROOT.parent / 'protocol_wrist_grasp_three_20261117' / 'diagnose_protocol.py'
sys.path.insert(0, str(ACCEPTANCE))
import run_ensemble_acceptance as acceptance


ENGINE = acceptance.ENGINE
ENSEMBLE = acceptance.ensemble
BASE = ENSEMBLE.BASE
BASELINE = acceptance.BASELINE
C01 = ENGINE.PACKAGE / 'heads/c01_wrist'
PRIOR = ROOT.parent / 'protocol_ranked_seven_20261118/submission/heads/prior300'
C01_SHA = '94ddbeb5b600ab161ce5ef2becf2b010b82e105d7cb198084ed20bc2722cf8cd'
PRIOR_SHA = 'ddc47f3e68fe7588aa61429589f7891589d70d079ff693fdf92ab4e0dbc77f16'
WEIGHTS = (.7, .3)
STAGES = ('wrist20', 'official60')


def frozen_config(path):
    config = acceptance.read(path / 'adapter_config.json')
    if (config['peft_type'] != 'LORA' or config['r'] != 64 or config['lora_alpha'] != 64
            or any(config.get(key) for key in ('rank_pattern', 'alpha_pattern', 'use_dora', 'use_rslora',
                                               'fan_in_fan_out', 'lora_bias', 'modules_to_save'))):
        raise RuntimeError(f'Expected standard rank-64 LoRA in {path}')
    return config


def merge(destination):
    ENGINE.validate_adapter_pair(C01, PRIOR)
    dest_config = frozen_config(C01)
    if dest_config != frozen_config(PRIOR):
        raise RuntimeError('The input adapters have different configuration')
    paths = [folder / 'adapter_model.safetensors' for folder in (C01, PRIOR)]
    if [ENGINE.sha(path) for path in paths] != [C01_SHA, PRIOR_SHA]:
        raise RuntimeError('The original wrist or continuation weight identity differs')
    torch.set_num_threads(2)
    wrist, prior = [load_file(path, device='cpu') for path in paths]
    a_keys = sorted(key for key in wrist if key.endswith('.lora_A.weight'))
    b_keys = [key.replace('.lora_A.weight', '.lora_B.weight') for key in a_keys]
    if not a_keys or set(wrist) != set(prior) or set(wrist) != set(a_keys + b_keys):
        raise RuntimeError('The source adapters do not have matching linear LoRA A/B pairs')

    output = {}
    generator = torch.Generator().manual_seed(0)
    for a_key, b_key in zip(a_keys, b_keys, strict=True):
        a1, a2, b1, b2 = wrist[a_key], prior[a_key], wrist[b_key], prior[b_key]
        if (a1.ndim != 2 or b1.ndim != 2 or a1.shape != a2.shape or b1.shape != b2.shape
                or a1.shape[0] != 64 or b1.shape[1] != 64
                or any(tensor.dtype != torch.float32 for tensor in (a1, a2, b1, b2))):
            raise RuntimeError(f'Unexpected LoRA factor structure in {a_key}')
        # With alpha/r = 1, this represents 0.7 B1 A1 + 0.3 B2 A2 exactly up to float rounding.
        output[a_key] = torch.cat((a1, a2), dim=0)
        output[b_key] = torch.cat((WEIGHTS[0] * b1, WEIGHTS[1] * b2), dim=1)
        probe = torch.randn(a1.shape[1], 4, generator=generator, dtype=torch.float64)
        expected = WEIGHTS[0] * (b1.double() @ (a1.double() @ probe))
        expected += WEIGHTS[1] * (b2.double() @ (a2.double() @ probe))
        torch.testing.assert_close(output[b_key].double() @ (output[a_key].double() @ probe), expected,
                                   atol=1e-7, rtol=1e-6)

    destination.mkdir()
    for file in C01.iterdir():
        if file.name == 'config.json' or (file.is_file() and file.name.startswith('policy_')):
            shutil.copy2(file, destination / file.name)
    dest_config.update(r=128, lora_alpha=128)
    ENGINE.write_json(destination / 'adapter_config.json', dest_config)
    save_file(output, destination / 'adapter_model.safetensors', metadata={'format': 'pt'})
    files = {file.name: ENGINE.sha(file) for file in destination.iterdir()}
    return {'role': 'wrist', 'trained_sha256': files['adapter_model.safetensors'], 'files_sha256': files,
            'method': 'weighted_delta_concatenation', 'weights': {'c01_wrist': WEIGHTS[0], 'prior300': WEIGHTS[1]},
            'source_sha256': {'c01_wrist': C01_SHA, 'prior300': PRIOR_SHA}, 'rank': 128}


def load_override_entry_point():
    manifest = acceptance.read(OVERRIDE_ENGINE.with_name('package_manifest.json'))
    if ENGINE.sha(OVERRIDE_ENGINE) != manifest['files_sha256'][OVERRIDE_ENGINE.name]:
        raise RuntimeError('The previously audited override-capable evaluator changed')
    original = ast.parse(Path(ENGINE.__file__).read_text())
    updated = ast.parse(OVERRIDE_ENGINE.read_text())
    original_main = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    updated_main = next(node for node in updated.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    original.body.remove(original_main)
    updated.body.remove(updated_main)
    if ast.dump(original) != ast.dump(updated):
        raise RuntimeError('The override-capable evaluator also changes rollout behavior')

    entry = next(node for node in updated_main.body if isinstance(node, ast.Try))
    new_body = entry.body
    starts = [i for i, node in enumerate(new_body) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'override' for target in node.targets)]
    ends = [i for i, node in enumerate(new_body) if isinstance(node, ast.If)
            and ast.unparse(node.test) == 'frozen_override is not None']
    if len(starts) != 1 or len(ends) != 1:
        raise RuntimeError('Could not identify the adapter setup and verification in the supported evaluator')
    entry.body = new_body[:starts[0]] + new_body[starts[0]+3:ends[0]] + new_body[ends[0]+1:]
    if ast.dump(original_main) != ast.dump(updated_main):
        raise RuntimeError('The alternate entry point differs beyond adapter setup and verification')
    entry.body = new_body
    block = ast.Module(body=[updated_main], type_ignores=[])
    scope = {}
    exec(compile(block, str(OVERRIDE_ENGINE), 'exec'), scope)
    return FunctionType(scope['main'].__code__, vars(ENGINE))


def run_worker(stage):
    directory = ROOT / stage
    settings = acceptance.read(INDEX)
    if acceptance.runtime() != settings['environment']:
        raise RuntimeError('Runtime differs from the ensemble acceptance')
    entry = load_override_entry_point()
    verify = ENGINE.verify_loaded_adapter

    def verify_role(policy, path, adapter):
        if adapter == 'wrist' and (path != directory / BASELINE / 'trained_head'
                                  or ENGINE.sha(path / 'adapter_model.safetensors') != settings['wrist_override']['trained_sha256']):
            raise RuntimeError('The worker did not load the merged wrist adapter')
        return verify(policy, path, adapter)

    full_plan = BASE.plan

    def wrist_plan(cases, variants):
        return [row for row in full_plan(cases, variants) if row['case']['condition'] == 'wrist_fault']

    context = (patch.multiple(BASE, plan=wrist_plan) if stage == 'wrist20' else nullcontext())
    scoring = (patch.object(ENGINE, 'scores', return_value={}) if stage == 'wrist20' else nullcontext())
    with context, scoring, patch.object(ENSEMBLE, 'ROOT', directory), patch.multiple(
            ENGINE, main=entry, __file__=str(OVERRIDE_ENGINE), verify_loaded_adapter=verify_role):
        ENSEMBLE.run_arm(BASELINE)


def audit(directory, lookup, override, original_loaded, wrist_only):
    path = directory / BASELINE / 'diagnosis.json'
    report = acceptance.read(path)
    if (report['status'] != 'complete' or report.get('head_override') != override
            or report['source_sha256'] != ENGINE.sha(OVERRIDE_ENGINE)
            or report['package_sha256'] != lookup['package_sha256']):
        raise RuntimeError('Unexpected wrist interpolation report')
    cases = [row for row in lookup['results'] if not wrist_only or row['case']['condition'] == 'wrist_fault']
    if len(report['results']) != len(cases) or len(cases) != (20 if wrist_only else 60):
        raise RuntimeError('Official case coverage differs from the frozen baseline')
    if report['loaded']['default'] != original_loaded['default'] or report['loaded']['fault'] != original_loaded['fault']:
        raise RuntimeError('Normal or main-camera adapter differs')
    counts, by_fault = Counter(), Counter()
    wrist_routes = 0
    for row, base in zip(report['results'], cases, strict=True):
        if row['case'] != base['case'] or row['config'] != base['config'] or row['arm'] != base['arm']:
            raise RuntimeError('Case manifest or policy settings changed')
        artifact = Path(row['artifact'])
        if ENGINE.sha(artifact) != row['sha256']:
            raise RuntimeError(f'Episode hash differs for {artifact}')
        episode = acceptance.read(artifact)
        steps = episode['control_steps']
        calls = episode['inference_calls']
        settled = episode['settling']
        if (row['steps'] != steps or row['success'] != episode['success'] or not settled['passed']
                or settled['steps'] != 10 or settled['action'] != [0] * 7
                or not 0 < steps <= 500 or (not row['success'] and steps != 500)
                or [entry['at_control_step'] for entry in calls] != list(range(0, steps, 10))
                or row['diagnostic']['ensemble_calls'] < 1):
            raise RuntimeError(f'Official rollout settings differ in {artifact}')
        condition = row['case']['condition']
        fault_type = row['case']['fault_type']
        if fault_type != 'none':
            camera = row['case']['fault_camera'].rsplit('.', 1)[-1]
            if (len({item['input_sha256'][camera] for item in calls}) != 1
                    or any(item['fault_input_all_zero'] != (fault_type == 'zero') for item in calls)):
                raise RuntimeError(f'Fault injection differs in {artifact}')
        used_wrist = any(entry['adapter'] == 'wrist' for entry in calls)
        if used_wrist and condition != 'wrist_fault':
            raise RuntimeError(f'Interpolated adapter activated outside wrist-only fault in {artifact}')
        wrist_routes += used_wrist
        counts[condition] += row['success']
        if condition == 'wrist_fault':
            by_fault[fault_type] += row['success']
    result = {'cases': len(cases), 'W': counts['wrist_fault'], 'wrist_by_fault': dict(by_fault),
              'wrist_episodes_using_merge': wrist_routes, 'report': str(path), 'report_sha256': ENGINE.sha(path)}
    if not wrist_only:
        c, m, w = [counts[key] for key in ('clean', 'main_fault', 'wrist_fault')]
        score = {'C': c, 'M': m, 'W': w, 'score': 2*c + 1.5*(m+w)}
        if report['scores'][acceptance.ARM] != score:
            raise RuntimeError('Full score disagrees with individual official outcomes')
        result.update(score)
    return result


def main():
    if INDEX.exists():
        raise RuntimeError('Wrist interpolation was already started in this directory')
    prior = acceptance.read(ACCEPTANCE / 'comparison.json')
    if prior['status'] != 'complete' or prior['completed_cases'] != 180:
        raise RuntimeError('The 180-case ensemble acceptance prerequisite has not finished')
    acceptance.validate_source()
    original_path = Path(prior['rounds'][0]['report'])
    if ENGINE.sha(original_path) != acceptance.SOURCE_REPORT_SHA:
        raise RuntimeError('Original acceptance baseline changed')
    original = acceptance.read(original_path)
    baseline_wrist = [round_['W'] for round_ in prior['rounds']]
    state = {'status': 'preparing', 'active': None, 'results': {}, 'environment': prior['environment'],
             'baseline_wrist_counts': baseline_wrist, 'min_wrist_screen': 11,
             'started_at': acceptance.utc_now(), 'acceptance_sha256': ENGINE.sha(ACCEPTANCE / 'comparison.json')}
    ENGINE.write_json(INDEX, state)
    try:
        load_override_entry_point()
        override = merge(ROOT / 'trained_head')
        state.update(status='running', wrist_override=override)
        lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
        for stage in STAGES:
            directory = ROOT / stage
            target = directory / BASELINE
            target.mkdir(parents=True)
            shutil.copytree(ROOT / 'trained_head', target / 'trained_head', copy_function=os.link)
            ENGINE.write_json(target / 'head_override.json', override)
            state['active'] = stage
            ENGINE.write_json(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--stage', stage], check=True,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            result = audit(directory, original, override, original['loaded'], wrist_only=stage == 'wrist20')
            state['results'][stage] = result
            if stage == 'wrist20':
                w = result['W']
                state['promoted'] = w >= state['min_wrist_screen'] and 3*w > sum(baseline_wrist)
                if not state['promoted']:
                    break
            ENGINE.write_json(INDEX, state)
        state.update(status='complete', active=None, finished_at=acceptance.utc_now())
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--stage' and sys.argv[2] in STAGES:
        run_worker(sys.argv[2])
    else:
        main()
