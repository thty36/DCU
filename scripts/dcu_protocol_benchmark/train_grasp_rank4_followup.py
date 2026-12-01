"""Conditionally train a rank-four wrist grasp residual, then screen its four checkpoints."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from peft import LoraConfig, PeftModel
from torch.utils.data import default_collate


ROOT = Path(__file__).resolve().parent
ENSEMBLE = ROOT.parent / 'protocol_phase_ensemble_20261118'
TRAINING_TOOLS = ROOT.parent / 'protocol_phase_training_20261117'
sys.path.insert(0, str(ENSEMBLE))
import run_phase_ensemble_comparison as ensemble
sys.path.insert(0, str(TRAINING_TOOLS))
import train_phase_adapters as tools
from phase_windows import first_run


ENGINE = ensemble.ENGINE
BASE = ensemble.BASE
PARENT = ENGINE.PACKAGE / 'heads/c01_wrist'
STEPS = (25, 50, 75, 100)
LR = 1e-7
BATCH_SIZE = 8
RESIDUAL = 'grasp_rank4'
TARGETS = ('action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out')
INDEX = ROOT / 'comparison.json'


def grasp_windows(table, records):
    episodes = np.asarray(table['episode_index'])
    action = np.asarray(table['action'], dtype=np.float32)
    state = np.asarray(table['observation.state'], dtype=np.float32)
    xyz, frame_indices = state[:, :3], np.asarray(table['frame_index'])
    lengths, anchors, summary = {}, {}, []
    for record in records:
        indices = np.flatnonzero(episodes == record['episode'])
        indices = indices[np.argsort(frame_indices[indices])]
        close = record['first_close']
        if close is None:
            continue
        gap = np.abs(state[indices, 6] - state[indices, 7])
        plateau = np.r_[False, np.abs(np.diff(gap)) <= .001] & (action[indices, 6] > 0)
        upper = min(len(indices)-1, close + 8)
        if record['lift_proxy'] is not None:
            upper = min(upper, record['lift_proxy'])
        stop = first_run(plateau[:upper+1], 3, close)
        end = upper if stop is None else stop+2
        # The demos contain no cup pose. Use the recorded end-effector closing pose as a distance proxy.
        distances = np.linalg.norm(xyz[indices] - xyz[indices[end]], axis=1)
        start = close
        while start > 0 and distances[start-1] <= .12:
            start -= 1
        for position in range(start, end+1):
            index = int(indices[position])
            lengths[index] = end - position + 1
            anchors[index] = int(indices[0])
        summary.append({'episode': record['episode'], 'start': start, 'end': end, 'closure': close})
    if len(lengths) < 34 or len(summary) < 30:
        raise RuntimeError('Too few grasp training frames in the authorized demonstrations')
    return lengths, anchors, summary


def save_checkpoint(policy, step):
    root = ROOT / f'checkpoint_{step:03d}'
    root.mkdir()
    policy.save_pretrained(root / 'residual', selected_adapters=[RESIDUAL], safe_serialization=True)
    residual_config = json.loads((root / 'residual' / RESIDUAL / 'adapter_config.json').read_text())
    if residual_config['r'] != 4:
        raise RuntimeError('Exported residual was not rank four')
    policy.base_model.add_weighted_adapter(['default', RESIDUAL], [1., 1.], 'composite', combination_type='cat')
    policy.save_pretrained(root, selected_adapters=['composite'], safe_serialization=True)
    policy.delete_adapter('composite')
    policy.base_model.set_adapter(['default', RESIDUAL])
    for name, p in policy.named_parameters():
        p.requires_grad_(f'.{RESIDUAL}.' in name)
    export = root / 'composite'
    config_path = export / 'adapter_config.json'
    config = json.loads(config_path.read_text())
    config['base_model_name_or_path'] = json.loads((PARENT / 'adapter_config.json').read_text())['base_model_name_or_path']
    ENGINE.write_json(config_path, config)
    for file in PARENT.iterdir():
        if file.name in ('config.json', 'policy_preprocessor.json', 'policy_postprocessor.json') or (
                file.name.startswith('policy_') and file.suffix == '.safetensors'):
            shutil.copy2(file, export / file.name)
    return export


def train(state):
    torch.set_num_threads(2)
    ENGINE.install_training_vision_positions()
    tools.install_training_loss_semantics()
    dataset, table, _, _, records = tools.load_training_data()
    lengths, anchors, windows = grasp_windows(table, records)
    eligible = tuple(lengths)
    state.update(training_windows=windows, selected_frames=len(eligible), trainable_rank=4, learning_rate=LR,
                 source='34 official demonstrations', distance_proxy='end-effector closing pose',
                 changes_to_demo_state_or_action_labels=False)
    ENGINE.write_json(INDEX, state)
    config = ENGINE.load_image_compatible_config(PARENT)
    config.pretrained_path = str(PARENT)
    base = tools.SmolVLAPolicy.from_pretrained(str(tools.BASE), config=config, local_files_only=True, strict=True)
    policy = PeftModel.from_pretrained(base, str(PARENT), is_trainable=False).to('cuda')
    ENGINE.verify_loaded_adapter(policy, PARENT, 'default')
    target_modules = list(TARGETS)
    if isinstance(policy.peft_config['default'].target_modules, str):
        target_modules = r'.*\.(?:' + '|'.join(TARGETS) + ')'
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy.add_adapter(RESIDUAL, LoraConfig(r=4, lora_alpha=4, lora_dropout=0., bias='none', target_modules=target_modules))
    policy.base_model.set_adapter(['default', RESIDUAL])
    for name, p in policy.named_parameters():
        p.requires_grad_(f'.{RESIDUAL}.' in name)
    trainable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    if len(trainable) != 8 or any(not any(f'.{layer}.' in name for layer in TARGETS) for name in trainable):
        raise RuntimeError(f'Unexpected trainable tensors: {list(trainable)}')
    state['trainable_parameters'] = sum(p.numel() for p in trainable.values())
    pre, _ = ENGINE.make_pre_post_processors(config, str(PARENT), preprocessor_overrides={
        'device_processor': {'device': 'cuda'}, 'tokenizer_processor': {'tokenizer_name': str(ENGINE.TOKENIZER)}})
    opt = torch.optim.AdamW(trainable.values(), lr=LR, betas=(.9, .95), eps=1e-8, weight_decay=1e-6, foreach=False)
    rng = np.random.default_rng(42)
    augment = np.random.default_rng(43)
    exports = {}
    policy.train()
    with patch.object(tools.SmolVLAPolicy, 'forward', tools.action_loss), (ROOT / 'training.jsonl').open('x') as log:
        for step in range(1, max(STEPS)+1):
            opt.zero_grad(set_to_none=True)
            indices = rng.choice(eligible, size=BATCH_SIZE, replace=True)
            loss_sum = 0.
            for index in indices:
                sample = dataset[int(index)]
                mask = sample['action_is_pad'].clone()
                mask[lengths[index]:] = True
                sample = {**sample, 'action_is_pad': mask}
                batch = pre(default_collate([sample]))
                batch['_phase_anchor'] = False
                wrist = 'observation.images.camera2'
                if augment.random() < .5:
                    batch[wrist] = torch.zeros_like(batch[wrist])
                else:
                    batch[wrist] = pre(default_collate([dataset[anchors[index]]]))[wrist]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f'Non-finite loss at update {step}')
                (loss / BATCH_SIZE).backward()
                loss_sum += float(loss.detach()) / BATCH_SIZE
            norm = float(torch.nn.utils.clip_grad_norm_(trainable.values(), 10., error_if_nonfinite=True))
            opt.step()
            log.write(json.dumps({'step': step, 'loss': loss_sum, 'grad_norm': norm}) + '\n')
            log.flush()
            if step in STEPS:
                ENGINE.verify_loaded_adapter(policy, PARENT, 'default')
                export = save_checkpoint(policy, step)
                exports[step] = export
                state.update(updates=step, checkpoints={k: ENGINE.sha(v / 'adapter_model.safetensors')
                                                        for k, v in exports.items()})
                ENGINE.write_json(INDEX, state)
    return exports


def evaluate(step):
    directory = ROOT / f'score_{step:03d}'
    with patch.multiple(BASE, ROOT=directory, AblationPolicy=ensemble.BaselineEnsemble,
                        record_rollout=ensemble.baseline_trace):
        BASE.main()


def main():
    experiment = json.loads((ENSEMBLE / 'comparison.json').read_text())
    if experiment['status'] != 'complete':
        raise RuntimeError('Both 60-case ensemble screens must finish before training')
    score = experiment['results']['baseline']['score']
    state = {'status': 'skipped' if score > 60 else 'training', 'unmodified_head_ensemble_score': score,
             'gate': 'single_60_case_clean_ensemble_score_at_most_60', 'results': {}, 'updates': 0}
    ENGINE.write_json(INDEX, state)
    if score > 60:
        return
    lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
    try:
        exports = train(state)
        state['status'] = 'scoring'
        for step, export in exports.items():
            directory = ROOT / f'score_{step:03d}'
            directory.mkdir()
            destination = directory / 'trained_head'
            shutil.copytree(export, destination)
            manifest = {p.name: ENGINE.sha(p) for p in destination.iterdir() if p.is_file()}
            ENGINE.write_json(directory / 'head_override.json', {'role': 'wrist', 'files_sha256': manifest,
                                                                 'trained_sha256': manifest['adapter_model.safetensors']})
            ENGINE.write_json(directory / 'confirmation.json', {'phase_ns5_rank4': {'phase_ns': 5}})
            state['active'] = step
            ENGINE.write_json(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--score', str(step)], check=True,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            report = json.loads((directory / 'diagnosis.json').read_text())
            if (report['status'] != 'complete' or len(report['results']) != 60
                    or report['head_override']['trained_sha256'] != manifest['adapter_model.safetensors']):
                raise RuntimeError(f'Checkpoint screen did not complete: {step}')
            state['results'][step] = report['scores']['phase_ns5_rank4']
            ENGINE.write_json(INDEX, state)
        best = max(state['results'], key=lambda step: (state['results'][step]['score'], state['results'][step]['W'], -step))
        state.update(status='complete', active=None, best_checkpoint=best)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--score' and int(sys.argv[2]) in STEPS:
        evaluate(int(sys.argv[2]))
    else:
        main()
