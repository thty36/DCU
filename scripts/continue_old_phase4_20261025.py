"""Continue the verified fault adapter, then evaluate one complete candidate.

Uses unchanged official task-2 data, home-only outputs and the existing runtime.
Optimizer state starts anew; the verified adapter supplies the initial weights.
"""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

HOME_ROOT = Path('/public/home/xdzs2026_b0154')
WORKSPACE = HOME_ROOT / 'dcu_workspace'
RUN = HOME_ROOT / 'smolvla_start/document_runs/dual_continue_20261025_04/old_training'
SOURCE_CHECKPOINT = HOME_ROOT / 'smolvla_start/document_runs/dual_continue_20261025_03/old_training/checkpoints/000900'
INITIAL_STEP = 900
STATE = RUN / 'state.json'
ARCHIVE_SHA = 'aaffe53651e2d442fae1739cec38d5297a6d48fe6ad7d15454c838156245a7fd'
FAULT_SHA = '8b63cb45f2eefaaea1482e0309fb35c72ef75ac9f35cefb3b73d4da285b7a30c'
CLEAN_SHA = 'e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227'
STEPS, BATCH = 1500, 8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    sys.path.insert(0, str(WORKSPACE / 'scripts'))
    assert Path(sys.prefix).resolve().is_relative_to(HOME_ROOT), sys.prefix
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    assert not RUN.exists() and not STATE.exists(), 'Preserve existing experiment'
    lock = os.fdopen(os.dup(int(os.environ['DCU_MODEL_LOCK_FD'])), 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            parts = (p / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        names = [Path(x.decode(errors='replace')).name for x in parts if x.endswith(b'.py')]
        assert not any(any(t in n for t in ('eval_libero', 'audit_adapters', 'train_fault',
                                            'train_dcu', 'lerobot_train')) for n in names), f'Other model PID {p.name}'
    RUN.mkdir(parents=True)
    state = {'status': 'running', 'phase': 'verifying_training_data', 'pid': os.getpid(),
             'started_at': datetime.now(timezone.utc).isoformat(), 'run': str(RUN),
             'training': {'steps_planned': STEPS - INITIAL_STEP, 'initial_step': INITIAL_STEP, 'target_step': STEPS, 'batch_size': BATCH, 'seed': 42,
                          'precision': 'bfloat16', 'optimizer_state': 'full saved optimizer and RNG restored at900; constant endpointLR1e-6; rebalanced main and wrist sampling',
                          'learning_rate': 1e-6, 'final_learning_rate': 1e-6,
                          'camera_mix': {'clean': 0.125, 'main_zero': 0.375, 'wrist_zero': 0.5},
                          'sampling': 'uniform with replacement over 9990 allowed frames',
                          'labels_modified': False,
                          'reason': 'Replay main faults more often while retaining wrist-fault exposure'},
             'original_checkpoints_modified': False, 'competition_submission': False,
             'source_sha256': sha(__file__), 'checkpoints': []}
    runtime_names = ('eval_libero_image_fresh_20261024.py', 'dual_adapter_loading.py',
                     'vision_position_compat.py', 'training_loss_compat.py',
                     'camera_adapter_policy.py', 'camera_health_policy.py', 'grasp_recovery.py')
    state['runtime_source_sha256'] = {name: sha(WORKSPACE / 'scripts' / name) for name in runtime_names}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        tmp = STATE.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(STATE)

    save()
    try:
        archive = WORKSPACE / 'task2_training_data.zip'
        assert sha(archive) == ARCHIVE_SHA
        data_root = WORKSPACE / 'data/libero'
        assert data_root.resolve().is_relative_to(HOME_ROOT.resolve())
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read('task2_training_manifest.json'))
            for item in z.infolist():
                target = (data_root / item.filename).resolve()
                assert target.is_relative_to(data_root.resolve()) and not target.is_symlink()
                if item.is_dir():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                data = z.read(item)
                if target.exists():
                    assert target.read_bytes() == data, f'Preserve existing data {item.filename}'
                else:
                    with target.open('xb') as f:
                        f.write(data)
        for name, info in manifest['files'].items():
            p = data_root / name
            assert p.stat().st_size == info['bytes'] and sha(p) == info['sha256'], name
        episodes = manifest['episodes']
        assert len(episodes) == len(set(episodes)) == 34 and manifest['frames'] == 9990
        state['dataset'] = {'root': str(data_root), 'revision': manifest['revision'],
                            'episodes': episodes, 'frames': 9990, 'task_index': 2,
                            'verified_files': len(manifest['files']), 'archive_sha256': ARCHIVE_SHA}
        state['phase'] = 'loading_dataset_and_model'
        save()

        import numpy as np
        import torch
        from torch.utils.data import default_collate
        from peft import PeftModel
        from safetensors.torch import load_file
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from eval_libero_image_fresh_20261024 import load_image_compatible_config
        from dual_adapter_loading import validate_adapter_pair, verify_loaded_adapter
        from vision_position_compat import install_training_vision_positions
        from training_loss_compat import install_training_loss_semantics

        torch.set_num_threads(2)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        state['vision_compatibility'] = install_training_vision_positions()
        state['training_loss_compatibility'] = install_training_loss_semantics()
        assert torch.cuda.is_available() and torch.version.hip
        state['device'] = torch.cuda.get_device_name(0)
        dataset = LeRobotDataset('lerobot/libero', root=data_root, revision=manifest['revision'],
                                 episodes=episodes, delta_timestamps={'action': [i / 10 for i in range(10)]},
                                 video_backend='pyav')
        assert len(dataset) == 9990
        table = dataset.hf_dataset.with_format(None)
        assert {int(x) for x in table['task_index']} == {2}
        assert sorted({int(x) for x in table['episode_index']}) == episodes
        source, clean = SOURCE_CHECKPOINT / 'pretrained_model', WORKSPACE / 'payload/clean'
        assert sha(source / 'adapter_model.safetensors') == FAULT_SHA
        assert sha(clean / 'adapter_model.safetensors') == CLEAN_SHA
        assert Path(validate_adapter_pair.__code__.co_filename).resolve() == (WORKSPACE / 'scripts/dual_adapter_loading.py').resolve()
        state['base_path_preflight'] = validate_adapter_pair(clean, source)
        cfg = load_image_compatible_config(source)
        assert cfg.chunk_size == 10 and list(cfg.action_feature.shape) == [7]
        pre, _ = make_pre_post_processors(cfg, source, preprocessor_overrides={
            'device_processor': {'device': 'cuda'},
            'tokenizer_processor': {'tokenizer_name': str(HOME_ROOT / 'smolvla/models/SmolVLM2-500M-Video-Instruct')}})
        reference_keys = ('action', 'action_is_pad', 'observation.state',
                          'observation.images.camera1', 'observation.images.camera2',
                          'observation.language.tokens', 'observation.language.attention_mask')
        state['preprocessing_reference_max_errors'] = {}
        for index in (0, 50, 100, 150, 200):
            batch = pre(default_collate([dataset[index]]))
            with np.load(WORKSPACE / f'payload/fixtures/frame_{index:03d}.npz', allow_pickle=False) as ref:
                errors = {}
                for key in reference_keys:
                    actual = batch[key].detach().cpu().numpy()
                    assert actual.shape == ref[key].shape, key
                    error = float(np.max(np.abs(actual.astype(np.float64) - ref[key].astype(np.float64))))
                    assert error <= (2e-6 if key in ('action', 'observation.state') else 0), (index, key, error)
                    errors[key] = error
            state['preprocessing_reference_max_errors'][str(index)] = errors
        save()
        base = SmolVLAPolicy.from_pretrained(str(HOME_ROOT / 'smolvla/models/smolvla_base'),
                                            config=cfg, local_files_only=True, strict=True)
        policy = PeftModel.from_pretrained(base, str(source), is_trainable=True).to('cuda')
        state['load_audit'] = verify_loaded_adapter(policy, source, 'default')
        parameters = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        assert len(parameters) == 234 and all('lora_' in n for n, _ in parameters)
        optimizer = torch.optim.AdamW([p for _, p in parameters], lr=1e-6, betas=(0.9, 0.95),
                                      eps=1e-8, weight_decay=1e-6, foreach=False)
        rng = np.random.default_rng(42)
        counts = Counter()
        import peft
        assert peft.__version__ == '0.21.2', 'Old branch requires its original vendor runtime'
        saved = torch.load(SOURCE_CHECKPOINT / 'training_state.pt', map_location='cpu', weights_only=True)
        assert saved['step'] == INITIAL_STEP
        assert saved['trainable_parameter_names'] == [n for n, _ in parameters], 'Optimizer parameter-name mapping must match source'
        optimizer.load_state_dict(saved['optimizer'])
        checked = {'tensors': 0}
        def equal_tree(a, b):
            if torch.is_tensor(a):
                assert torch.is_tensor(b) and torch.equal(a.cpu(), b.cpu())
                checked['tensors'] += 1
            elif isinstance(a, dict):
                assert set(a) == set(b)
                for k in a: equal_tree(a[k], b[k])
            elif isinstance(a, (tuple, list)):
                assert len(a) == len(b)
                for x, y in zip(a, b, strict=True): equal_tree(x, y)
            else: assert a == b
        equal_tree(saved['optimizer'], optimizer.state_dict())
        counters = [int(v['step'].item()) for v in optimizer.state.values()]
        assert len(counters) == 234 and set(counters) == {INITIAL_STEP}
        assert all(math.isclose(group['lr'], 1e-6) for group in optimizer.param_groups)
        rng.bit_generator.state = saved['rng_numpy']
        torch.set_rng_state(saved['rng_torch'])
        torch.cuda.set_rng_state_all(saved['rng_device'])
        assert rng.bit_generator.state == saved['rng_numpy']
        assert torch.equal(torch.get_rng_state(), saved['rng_torch'])
        assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),saved['rng_device'],strict=True))
        prior_state = json.loads((SOURCE_CHECKPOINT.parents[1] / 'state.json').read_text())
        counts.update(prior_state['training']['latest']['augmentation_counts'])
        assert sum(counts.values()) == INITIAL_STEP * BATCH
        state['resume_audit'] = {'status':'all_saved_states_restored_before_first_update',
            'source_checkpoint':str(SOURCE_CHECKPOINT),'restored_step':INITIAL_STEP,
            'optimizer_tensors_verified':checked['tensors'],'optimizer_counters':234,
            'optimizer_max_load_error':0.0,'torch_rng_identical':True,'pcg64_rng_identical':True,
            'learning_rate':1e-6,'peft_version':peft.__version__,'source_augmentation_counts':dict(counts)}
        save()
        policy.train()
        state['phase'] = 'training'
        state['training']['completed_steps'] = INITIAL_STEP
        state['training']['trainable_parameters'] = sum(p.numel() for _, p in parameters)
        save()
        started = time.monotonic()

        def checkpoint(step):
            directory = RUN / f'checkpoints/{step:06d}/pretrained_model'
            directory.mkdir(parents=True)
            policy.save_pretrained(directory, safe_serialization=True)
            # Keep the same input, normalization and base-path contracts as both original heads.
            for name in ('config.json', 'adapter_config.json', 'policy_preprocessor.json', 'policy_postprocessor.json'):
                shutil.copy2(source / name, directory / name)
            for p in source.glob('policy_*processor*.safetensors'):
                shutil.copy2(p, directory / p.name)
            check = verify_loaded_adapter(policy, directory, 'default')
            tensors = load_file(str(directory / 'adapter_model.safetensors'))
            assert len(tensors) == 234 and all(torch.isfinite(x).all() for x in tensors.values())
            validate_adapter_pair(clean, directory)
            assert len(optimizer.state) == 234 and all(int(v['step'].item()) == step for v in optimizer.state.values())
            torch.save({'optimizer': optimizer.state_dict(), 'step': step,
                        'augmentation_counts': dict(counts), 'trainable_parameter_names': [n for n, _ in parameters],
                        'rng_numpy': rng.bit_generator.state, 'rng_torch': torch.get_rng_state(),
                        'rng_device': torch.cuda.get_rng_state_all()}, directory.parent / 'training_state.pt')
            state['checkpoints'].append({'step': step, 'path': str(directory), 'load_audit': check,
                                         'sha256': sha(directory / 'adapter_model.safetensors')})
            save()
            print('CHECKPOINT', step, str(directory), flush=True)
            return directory

        with (RUN / 'training_metrics.jsonl').open('x') as metrics:
            for step in range(INITIAL_STEP + 1, STEPS + 1):
                indices = rng.integers(0, len(dataset), size=BATCH)
                batch = pre(default_collate([dataset[int(i)] for i in indices]))
                modes = rng.random(BATCH)
                for i, mode in enumerate(modes):
                    label = 'clean' if mode < .125 else 'main_zero' if mode < .5 else 'wrist_zero'
                    counts[label] += 1
                    if label != 'clean':
                        key = 'observation.images.camera1' if label == 'main_zero' else 'observation.images.camera2'
                        batch[key][i].zero_()
                lr = 1e-6
                for group in optimizer.param_groups:
                    group['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                assert torch.isfinite(loss), f'Non-finite loss at {step}'
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 10., error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 10 == 0:
                    row = {'step': step, 'loss': float(loss.detach()), 'grad_norm': float(grad_norm),
                           'lr': lr, 'seconds': time.monotonic() - started,
                           'augmentation_counts': dict(counts), 'max_memory_allocated': torch.cuda.max_memory_allocated()}
                    metrics.write(json.dumps(row) + '\n')
                    metrics.flush()
                    state['training'].update(completed_steps=step, latest=row)
                    save()
                    print('TRAIN', json.dumps(row), flush=True)
                if step % 100 == 0:
                    final = checkpoint(step)
        assert sha(source / 'adapter_model.safetensors') == FAULT_SHA
        assert sha(clean / 'adapter_model.safetensors') == CLEAN_SHA
        state['training'].update(status='completed', completed_steps=STEPS, exact_samples=STEPS * BATCH, phase_samples=(STEPS - INITIAL_STEP) * BATCH)
        state.update(status='completed', phase='completed', candidate=str(final), automatically_promoted=False)
        save()
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
