"""Independently inspect saved checkpoints on CPU and optionally archive final models."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path('/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01')
HOME = Path('/public/home/xdzs2026_b0154')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def arrays(path):
    from safetensors import safe_open
    with safe_open(path, framework='numpy') as stream:
        return {key: stream.get_tensor(key) for key in stream.keys()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete', action='store_true')
    parser.add_argument('--bundle', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(2)
    state = json.loads((ROOT / 'state.json').read_text())
    if args.complete:
        assert state['status'] == 'completed'
    assert all(sha(Path(path)) == digest for path, digest in state['protected_files_sha256'].items())
    source = HOME / 'smolvla_start/runs/experiment_document_resume2000_20261025_01/checkpoints/002000'
    original = arrays(source / 'pretrained_model/adapter_model.safetensors')
    native = []
    for target in (3000, 4000, 5000):
        if target == 3000:
            ready = json.loads((ROOT / 'checkpoint_validation_2500_3000.json').read_text())['status'] == 'passed'
        else:
            audit = ROOT / f'audits/native_{target - 1000}_{target}/resume_audit.json'
            ready = audit.exists() and json.loads(audit.read_text()).get('training_completed', False)
        if not ready:
            continue
        for step in (target - 500, target):
            directory = ROOT / f'new_training/step{target}/checkpoints/{step:06d}'
            model = arrays(directory / 'pretrained_model/adapter_model.safetensors')
            assert set(model) == set(original) and len(model) == 74
            assert all(np.isfinite(value).all() for value in model.values())
            changed = sum(not np.array_equal(value, original[name]) for name, value in model.items())
            assert changed > 0
            optimizer = arrays(directory / 'training_state/optimizer_state.safetensors')
            counters = [float(value) for name, value in optimizer.items() if name.endswith('/step')]
            assert len(counters) == 74 and set(counters) == {step}
            scheduler = json.loads((directory / 'training_state/scheduler_state.json').read_text())
            assert scheduler['last_epoch'] == step and scheduler['_last_lr'] == [1e-5]
            assert json.loads((directory / 'training_state/training_step.json').read_text()) == {'step': step}
            for name in ('policy_preprocessor_step_5_normalizer_processor.safetensors',
                         'policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
                assert sha(directory / 'pretrained_model' / name) == sha(source / 'pretrained_model' / name)
            native.append({'step': step, 'tensors': 74, 'changed_tensors_from2000': changed,
                           'optimizer_counters': 74, 'optimizer_step': step,
                           'sha256': sha(directory / 'pretrained_model/adapter_model.safetensors')})
    if args.complete:
        assert [row['step'] for row in native] == [2500, 3000, 3500, 4000, 4500, 5000]
    original_old = arrays(HOME / 'dcu_workspace/payload/fault/adapter_model.safetensors')
    old = []
    old_checkpoints = Path(state.get('old_candidate', str(ROOT / 'old_training/checkpoints/000300/pretrained_model'))).parent.parent
    for step in (100, 200, 300):
        directory = old_checkpoints / f'{step:06d}'
        model = arrays(directory / 'pretrained_model/adapter_model.safetensors')
        assert len(model) == 234 and set(model) == set(original_old)
        assert all(np.isfinite(value).all() for value in model.values())
        saved = torch.load(directory / 'training_state.pt', map_location='cpu', weights_only=True)
        counters = [int(value['step'].item()) for value in saved['optimizer']['state'].values()]
        assert saved['step'] == step and len(counters) == 234 and set(counters) == {step}
        changed = sum(not np.array_equal(value, original_old[name]) for name, value in model.items())
        assert changed > 0
        old.append({'step': step, 'tensors': 234, 'changed_tensors_from_stable': changed,
                    'optimizer_counters': 234, 'optimizer_step': step,
                    'sha256': sha(directory / 'pretrained_model/adapter_model.safetensors')})
    result = {'status': 'passed', 'native': native, 'old': old,
              'protected_files_unchanged': True, 'cpu_only': True, 'complete': args.complete}
    if args.bundle:
        assert args.complete
        paths = []
        for prefix, directory in [('old_clean', HOME / 'dcu_workspace/payload/clean'),
                                  ('old_000300', old_checkpoints / '000300'),
                                  ('new_005000', ROOT / 'new_training/step5000/checkpoints/005000')]:
            paths.extend((path, prefix + '/' + str(path.relative_to(directory)))
                         for path in sorted(directory.rglob('*')) if path.is_file())
        evidence = [ROOT / 'state.json', ROOT / 'ablation_state.json', ROOT / 'artifact_validation.json',
                    ROOT / 'checkpoint_validation_2500_3000.json', ROOT / 'results_view.ipynb',
                    ROOT / 'experiment_summary.json', ROOT / 'display_validation.json', ROOT / 'README_results.md',
                    ROOT / 'environment_comparison.json']
        evidence.extend(ROOT.glob('state.failed*.json'))
        evidence.extend(ROOT.glob('state.completed_before*.json'))
        evidence.extend(ROOT.glob('audits/native_*/resume_audit.json'))
        evidence.extend(ROOT.glob('evaluations/*/eval_info.json'))
        evidence.extend(ROOT.glob('evaluations/*/result.json'))
        paths.extend((path, 'evidence/' + str(path.relative_to(ROOT))) for path in evidence)
        for name in ('dual_adapter_loading.py', 'vision_position_compat.py', 'training_loss_compat.py',
                     'camera_adapter_policy.py', 'camera_health_policy.py', 'grasp_recovery.py',
                     'eval_libero_image_fresh_20261024.py', 'dual_legacy_eval_20261025.py',
                     'dual_native_eval_20261025.py', 'dual_native_resume_v2_20261025.py',
                     'dual_runtime_manifest_20261025.json', 'run_dual_finish_verified_env_20261025.py'):
            paths.append((HOME / 'dcu_workspace/scripts' / name, 'runtime/' + name))
        manifest = {name: {'bytes': path.stat().st_size, 'sha256': sha(path)} for path, name in paths}
        bundle = ROOT / 'final_checkpoints_and_evidence.zip'
        if not bundle.exists():
            temporary = bundle.with_suffix('.zip.part')
            assert not temporary.exists()
            with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for path, name in paths:
                    archive.write(path, name)
                archive.writestr('files_manifest.json', json.dumps(manifest, indent=2))
            temporary.replace(bundle)
        with zipfile.ZipFile(bundle) as archive:
            assert json.loads(archive.read('files_manifest.json')) == manifest
            for name, expected in manifest.items():
                contents = archive.read(name)
                assert len(contents) == expected['bytes'] and hashlib.sha256(contents).hexdigest() == expected['sha256']
        result['bundle'] = {'path': str(bundle), 'bytes': bundle.stat().st_size,
                            'sha256': sha(bundle), 'files': len(manifest)}
    name = 'independent_final_checkpoint_audit.json' if args.complete else 'independent_partial_checkpoint_audit.json'
    (ROOT / name).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
