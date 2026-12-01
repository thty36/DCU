"""Train only a rank-four normal-head residual on the authorized demonstrations."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from peft import LoraConfig, PeftModel
from torch.utils.data import default_collate


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
INDEX = ROOT / 'training.json'
REFERENCE = CASE / 'protocol_grasp_rank4_followup_20261118'
sys.path.insert(0, str(REFERENCE))
import train_grasp_rank4_followup as runner


ENGINE = runner.ENGINE
TOOLS = runner.tools
PARENT = ENGINE.PACKAGE / 'heads/clean'
STEPS = (20, 40, 60, 80)
LR = 1e-7
BATCH = 8
RESIDUAL = 'normal_rank4'
TARGETS = ('action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out')


def train(state):
    torch.set_num_threads(2)
    ENGINE.install_training_vision_positions()
    TOOLS.install_training_loss_semantics()
    dataset, table, manifest, phases, _ = TOOLS.load_training_data()
    start = np.flatnonzero(np.asarray(table['frame_index']) < 5)
    grasp = np.flatnonzero(phases['wrist_grasp'])
    transport = np.flatnonzero(phases['transport'])
    if min(len(start), len(grasp), len(transport)) == 0:
        raise RuntimeError('Missing an expected phase of official demonstrations')
    config = ENGINE.load_image_compatible_config(PARENT)
    config.pretrained_path = str(PARENT)
    base = TOOLS.SmolVLAPolicy.from_pretrained(str(TOOLS.BASE), config=config, local_files_only=True, strict=True)
    policy = PeftModel.from_pretrained(base, str(PARENT), is_trainable=False).to('cuda')
    ENGINE.verify_loaded_adapter(policy, PARENT, 'default')
    targets = list(TARGETS)
    if isinstance(policy.peft_config['default'].target_modules, str):
        targets = r'.*\.(?:' + '|'.join(TARGETS) + ')'
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy.add_adapter(RESIDUAL, LoraConfig(r=4, lora_alpha=4, lora_dropout=0., bias='none', target_modules=targets))
    policy.base_model.set_adapter(['default', RESIDUAL])
    for name, value in policy.named_parameters():
        value.requires_grad_(f'.{RESIDUAL}.' in name)
    trained = {name: value for name, value in policy.named_parameters() if value.requires_grad}
    if len(trained) != 8 or any(not any(f'.{target}.' in name for target in TARGETS) for name in trained):
        raise RuntimeError(f'Unexpected trainable tensors: {list(trained)}')
    preprocess, _ = ENGINE.make_pre_post_processors(config, str(PARENT), preprocessor_overrides={
        'device_processor': {'device': 'cuda'}, 'tokenizer_processor': {'tokenizer_name': str(ENGINE.TOKENIZER)}})
    optimizer = torch.optim.AdamW(trained.values(), lr=LR, betas=(.9, .95), eps=1e-8, weight_decay=1e-6, foreach=False)
    rng = np.random.default_rng(42)
    state.update(approved_demo_frames=manifest['frames'], approved_demo_episodes=len(manifest['episodes']),
                 evaluated_cases_in_training=0, original_demo_observations=True,
                 trainable_parameters=sum(x.numel() for x in trained.values()),
                 source_adapter_sha256=ENGINE.sha(PARENT / 'adapter_model.safetensors'),
                 phase_sampling_per_update={'first_five_frames': 2, 'grasp': 3, 'transport': 3})
    ENGINE.write_json(INDEX, state)
    policy.train()
    with patch.object(TOOLS.SmolVLAPolicy, 'forward', TOOLS.action_loss), (ROOT/'training.jsonl').open('x') as log:
        for step in range(1, STEPS[-1]+1):
            optimizer.zero_grad(set_to_none=True)
            ids = np.concatenate((rng.choice(start, 2), rng.choice(grasp, 3), rng.choice(transport, 3)))
            loss_total = 0.
            for index in ids:
                sample = dataset[int(index)]
                batch = preprocess(default_collate([sample]))
                batch['_phase_anchor'] = False
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f'Non-finite loss at update {step}')
                (loss / BATCH).backward()
                loss_total += float(loss.detach()) / BATCH
            gradient = float(torch.nn.utils.clip_grad_norm_(trained.values(), 10., error_if_nonfinite=True))
            optimizer.step()
            log.write(json.dumps({'step': step, 'loss': loss_total, 'gradient_norm': gradient}) + '\n')
            log.flush()
            if step in STEPS:
                ENGINE.verify_loaded_adapter(policy, PARENT, 'default')
                with patch.multiple(runner, ROOT=ROOT, PARENT=PARENT, RESIDUAL=RESIDUAL):
                    prepared = runner.save_checkpoint(policy, step)
                state['checkpoints'][str(step)] = {'path': str(prepared),
                                                   'sha256': ENGINE.sha(prepared/'adapter_model.safetensors')}
                state['updates'] = step
                ENGINE.write_json(INDEX, state)


def main():
    fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    os.fstat(fd)
    state = {'status': 'training', 'steps': list(STEPS), 'checkpoints': {}, 'updates': 0, 'rank': 4, 'learning_rate': LR}
    ENGINE.write_json(INDEX, state)
    try:
        train(state)
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    main()
