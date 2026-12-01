"""Audited native continuation for the rank8/batch8 continuation from10000 to15000."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import types
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    import peft
    assert peft.__version__ == '0.18.0'
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from lerobot.optim.optimizers import save_optimizer_state
    from lerobot.utils.random_utils import save_rng_state
    import lerobot.scripts.lerobot_train as trainer

    root = Path(os.environ['DCU_DUAL_ROOT']).resolve()
    source = Path(os.environ['DCU_NATIVE_RESUME_SOURCE']).resolve()
    start, target = int(os.environ['DCU_NATIVE_START']), int(os.environ['DCU_NATIVE_TARGET'])
    assert 10000 <= start < target <= 15000 and target - start == 1000 and start % 1000 == 0
    assert source.is_relative_to(Path('/public/home/xdzs2026_b0154/smolvla_start'))
    expected_sha = os.environ['DCU_NATIVE_SOURCE_SHA']
    assert sha(source / 'pretrained_model/adapter_model.safetensors') == expected_sha
    assert json.loads((source / 'training_state/training_step.json').read_text()) == {'step': start}
    manifest = json.loads(Path(__file__).with_name('dual_runtime_manifest_20261025.json').read_text())
    package = Path(next(iter(importlib.util.find_spec('lerobot').submodule_search_locations)))
    for name, digest in manifest.items():
        assert sha(package / name) == digest, name
    directory = root / f'audits/native_{start}_{target}'
    directory.mkdir(parents=True, exist_ok=False)
    audit = {'status': 'loading', 'source': str(source), 'source_sha256': expected_sha,
             'initial_step': start, 'target_step': target, 'batch_size': 8,
             'skipped_duplicate_peft_wraps': 0, 'updates_completed': 0, 'timing_windows': [],
             'limitation': 'Native loader recreates iterator; within-epoch position is not saved.'}

    def save():
        tmp = directory / 'resume_audit.json.tmp'
        tmp.write_text(json.dumps(audit, indent=2))
        tmp.replace(directory / 'resume_audit.json')

    save()
    original_make = trainer.make_policy

    def audited_make(cfg, *args, **kwargs):
        assert cfg.use_peft and Path(cfg.pretrained_path).resolve() == source / 'pretrained_model'
        policy = original_make(cfg, *args, **kwargs)
        assert isinstance(policy, PeftModel) and set(policy.peft_config) == {'default'}
        expected = load_file(str(source / 'pretrained_model/adapter_model.safetensors'))
        actual = get_peft_model_state_dict(policy)
        assert set(actual) == set(expected) and len(actual) == 74
        assert all(torch.equal(v.detach().cpu(), expected[k]) for k, v in actual.items())
        for name, parameter in policy.named_parameters():
            parameter.requires_grad_('lora_' in name)
        policy.peft_config['default'].inference_mode = False
        parameters = [p for p in policy.parameters() if p.requires_grad]
        assert len(parameters) == 74 and sum(p.numel() for p in parameters) == 371328

        def skip_duplicate(self, peft_config=None, peft_cli_overrides=None):
            assert peft_config is None and peft_cli_overrides['r'] == 8
            audit['skipped_duplicate_peft_wraps'] += 1
            assert audit['skipped_duplicate_peft_wraps'] == 1
            return self

        policy.wrap_with_peft = types.MethodType(skip_duplicate, policy)
        audit.update(model_tensors_verified=74, model_load_max_error=0.0)
        save()
        return policy

    original_load = trainer.load_training_state

    def equal_tensors(first, second):
        a, b = load_file(str(first)), load_file(str(second))
        assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
        return len(a)

    def audited_load(checkpoint, optimizer, scheduler):
        assert Path(checkpoint).resolve() == source
        step, optimizer, scheduler = original_load(checkpoint, optimizer, scheduler)
        assert step == start and audit['skipped_duplicate_peft_wraps'] == 1
        restored = directory / 'restored_state'
        restored.mkdir()
        save_rng_state(restored)
        save_optimizer_state(optimizer, restored)
        original = source / 'training_state'
        opt_count = equal_tensors(original / 'optimizer_state.safetensors', restored / 'optimizer_state.safetensors')
        rng_count = equal_tensors(original / 'rng_state.safetensors', restored / 'rng_state.safetensors')
        assert json.loads((original / 'optimizer_param_groups.json').read_text()) == json.loads((restored / 'optimizer_param_groups.json').read_text())
        assert scheduler.state_dict() == json.loads((original / 'scheduler_state.json').read_text())
        assert scheduler.last_epoch == start and math.isclose(optimizer.param_groups[0]['lr'], 1e-5)
        assert math.isclose(scheduler.base_lrs[0] * scheduler.lr_lambdas[0](start + 1), 1e-5)
        audit.update(status='all_states_restored_before_first_update', restored_step=step,
                     optimizer_state_tensors_verified=opt_count, rng_state_tensors_verified=rng_count,
                     optimizer_groups_identical=True, scheduler_state_identical=True, learning_rate=1e-5)
        save()
        return step, optimizer, scheduler

    original_update = trainer.update_policy
    timer = {'start': None, 'previous': None}

    def audited_update(*args, **kwargs):
        if timer['start'] is None:
            timer['start'] = timer['previous'] = time.monotonic()
        batch = args[2]
        if audit['updates_completed'] < 5:
            assert batch['action'].shape[0] == 8 and batch['action'].shape[1] == 50
        result = original_update(*args, **kwargs)
        audit['updates_completed'] += 1
        if audit['updates_completed'] in (1, 5) or audit['updates_completed'] % 50 == 0:
            policy = args[1]
            assert all(torch.isfinite(p).all() for p in policy.parameters() if p.requires_grad)
            audit.update(batch8_preflight_passed=audit['updates_completed'] >= 5,
                         max_memory_allocated=torch.cuda.max_memory_allocated(),
                         max_memory_reserved=torch.cuda.max_memory_reserved(),
                         current_free_memory=torch.cuda.mem_get_info()[0])
            if audit['updates_completed'] % 50 == 0:
                now = time.monotonic()
                audit['timing_windows'].append({'end_update': audit['updates_completed'],
                                               'seconds_for_50': now - timer['previous']})
                timer['previous'] = now
            save()
        return result

    trainer.make_policy, trainer.load_training_state = audited_make, audited_load
    trainer.update_policy = audited_update
    trainer.main()
    assert audit['updates_completed'] == target - start
    assert sha(source / 'pretrained_model/adapter_model.safetensors') == expected_sha
    output = Path(os.environ['DCU_NATIVE_OUTPUT']).resolve()
    assert output.is_relative_to(root)
    validations = []
    expected_model = load_file(str(source / 'pretrained_model/adapter_model.safetensors'))
    for step in range(start + 500, target + 1, 500):
        checkpoint = output / f'checkpoints/{step:06d}'
        assert json.loads((checkpoint / 'training_state/training_step.json').read_text()) == {'step': step}
        tensors = load_file(str(checkpoint / 'pretrained_model/adapter_model.safetensors'))
        assert set(tensors) == set(expected_model) and len(tensors) == 74
        assert all(torch.isfinite(t).all() for t in tensors.values())
        changed = sum(not torch.equal(t, expected_model[k]) for k, t in tensors.items())
        assert changed > 0
        optimizer = load_file(str(checkpoint / 'training_state/optimizer_state.safetensors'))
        counters = [int(v.item()) for k, v in optimizer.items() if k.endswith('/step')]
        assert len(counters) == 74 and set(counters) == {step}
        config = json.loads((checkpoint / 'pretrained_model/train_config.json').read_text())
        assert config['batch_size'] == 8 and len(config['dataset']['episodes']) == 34
        validations.append({'step': step, 'model_tensors': 74, 'changed_tensors': changed,
                            'optimizer_counters': len(counters), 'optimizer_step': step,
                            'sha256': sha(checkpoint / 'pretrained_model/adapter_model.safetensors')})
    audit['checkpoints'] = validations
    audit['training_completed'] = True
    save()


if __name__ == '__main__':
    main()
