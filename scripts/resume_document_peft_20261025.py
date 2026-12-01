"""Guarded native LeRobot continuation of the course's 001000 checkpoint.

The installed trainer loads a PEFT policy and then wraps PEFT a second time.
Only this process skips that second wrap; all training updates and checkpoint
operations still use the installed trainer. Installed source is not edited.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import types


COURSE = Path('/public/home/xdzs2026_b0154/smolvla_start')
SOURCE = COURSE / 'runs/experiment_document_full34_1000_20261025_01_20261025_123417_21689/checkpoints/001000'
MODEL_SHA = '0bbc1548c2c53dd9122a5e32568af9b8e43112c2ae0cc480c9d1f040f97a939b'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    package = Path(next(iter(importlib.util.find_spec('lerobot').submodule_search_locations)))
    manifest = json.loads(Path(__file__).with_name('resume_document_source_manifest_20261025.json').read_text())
    for name, expected in manifest.items():
        assert sha(package / name) == expected, 'Installed source changed: ' + name
    assert sha(SOURCE / 'pretrained_model/adapter_model.safetensors') == MODEL_SHA
    directory = Path(os.environ['DCU_RESUME_AUDIT_ROOT'])
    assert directory.resolve().is_relative_to(COURSE / 'document_runs')
    directory.mkdir(exist_ok=False)
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from lerobot.optim.optimizers import save_optimizer_state
    from lerobot.utils.random_utils import save_rng_state
    import lerobot.scripts.lerobot_train as trainer

    audit = {'status': 'loading', 'source_checkpoint': str(SOURCE),
             'source_model_sha256': MODEL_SHA, 'installed_source_sha256': manifest,
             'skipped_duplicate_peft_wraps': 0,
             'limitation': 'Framework recreates the dataloader iterator; its within-epoch position is not saved.'}

    def save():
        temporary = directory / 'resume_audit.json.tmp'
        temporary.write_text(json.dumps(audit, indent=2))
        temporary.replace(directory / 'resume_audit.json')

    save()
    original_make = trainer.make_policy

    def audited_make_policy(cfg, *args, **kwargs):
        assert cfg.use_peft and Path(cfg.pretrained_path).resolve() == SOURCE / 'pretrained_model'
        policy = original_make(cfg, *args, **kwargs)
        assert isinstance(policy, PeftModel) and set(policy.peft_config) == {'default'}
        expected = load_file(str(SOURCE / 'pretrained_model/adapter_model.safetensors'))
        actual = get_peft_model_state_dict(policy)
        assert set(actual) == set(expected) and len(actual) == 74
        assert all(torch.equal(value.detach().cpu(), expected[name]) for name, value in actual.items())
        # Native inference loading freezes adapters. Enable exactly the existing LoRA.
        for name, parameter in policy.named_parameters():
            parameter.requires_grad_('lora_' in name)
        policy.peft_config['default'].inference_mode = False
        parameters = [p for p in policy.parameters() if p.requires_grad]
        assert len(parameters) == 74 and sum(p.numel() for p in parameters) == 371328

        def existing_adapter_only(self, peft_config=None, peft_cli_overrides=None):
            assert peft_config is None
            assert (peft_cli_overrides or {}).get('r') == 8
            audit['skipped_duplicate_peft_wraps'] += 1
            assert audit['skipped_duplicate_peft_wraps'] == 1
            save()
            return self

        policy.wrap_with_peft = types.MethodType(existing_adapter_only, policy)
        audit.update(model_tensors_verified=74, model_load_max_error=0.0,
                     trainable_tensors=74, trainable_parameters=371328)
        save()
        return policy

    original_load = trainer.load_training_state

    def identical_safetensors(first, second):
        a, b = load_file(str(first)), load_file(str(second))
        assert set(a) == set(b)
        assert all(torch.equal(a[key], b[key]) for key in a)
        return len(a)

    def audited_load_training_state(checkpoint, optimizer, scheduler):
        assert Path(checkpoint).resolve() == SOURCE
        step, optimizer, scheduler = original_load(checkpoint, optimizer, scheduler)
        assert step == 1000 and audit['skipped_duplicate_peft_wraps'] == 1
        restored = directory / 'restored_state'
        restored.mkdir()
        save_rng_state(restored)
        save_optimizer_state(optimizer, restored)
        original = SOURCE / 'training_state'
        optimizer_tensors = identical_safetensors(original / 'optimizer_state.safetensors', restored / 'optimizer_state.safetensors')
        rng_tensors = identical_safetensors(original / 'rng_state.safetensors', restored / 'rng_state.safetensors')
        assert json.loads((original / 'optimizer_param_groups.json').read_text()) == json.loads((restored / 'optimizer_param_groups.json').read_text())
        expected_scheduler = json.loads((original / 'scheduler_state.json').read_text())
        assert scheduler.state_dict() == expected_scheduler
        assert scheduler.last_epoch == 1000 and math.isclose(optimizer.param_groups[0]['lr'], 1e-5)
        next_lr = scheduler.base_lrs[0] * scheduler.lr_lambdas[0](1001)
        assert math.isclose(next_lr, 1e-5)
        audit.update(status='all_states_restored_before_first_update', restored_step=step,
                     optimizer_state_tensors_verified=optimizer_tensors,
                     rng_state_tensors_verified=rng_tensors,
                     optimizer_groups_identical=True, scheduler_state_identical=True,
                     resumed_learning_rate=optimizer.param_groups[0]['lr'], next_learning_rate=next_lr)
        save()
        print('RESUME_STATE_AUDIT:' + json.dumps(audit), flush=True)
        return step, optimizer, scheduler

    trainer.make_policy = audited_make_policy
    trainer.load_training_state = audited_load_training_state
    trainer.main()


if __name__ == '__main__':
    main()
