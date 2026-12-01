"""Continue separate C01 heads on phase-weighted official demonstrations."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
WORKSPACE = HOME / 'dcu_workspace'
FORMAL = ROOT.parent / 'protocol_c01_ns1_three_20261116'
sys.path.insert(0, str(FORMAL))
import diagnose_protocol as engine
from phase_windows import infer_windows

import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from torch.utils.data import default_collate
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from training_loss_compat import install_training_loss_semantics


ARCHIVE_SHA = 'aaffe53651e2d442fae1739cec38d5297a6d48fe6ad7d15454c838156245a7fd'
STEPS = 250
BATCH = 8
FILE = ROOT / 'training.json'
BASE = engine.PACKAGE / 'models/smolvla_base'


def action_loss(self, batch, noise=None, time=None, reduction='mean'):
    if reduction != 'mean' or list(self.config.action_feature.shape) != [7] or self.config.adapt_to_pi_aloha:
        raise ValueError('Expected the approved real-action training contract')
    images, masks = self.prepare_images(batch)
    losses = self.model.forward(images, masks, batch['observation.language.tokens'],
        batch['observation.language.attention_mask'], self.prepare_state(batch), self.prepare_action(batch), noise, time)
    valid = (~batch['action_is_pad']).unsqueeze(-1)
    phase = bool(batch['_phase_anchor'])
    weights = losses.new_tensor(([1.25] * 6 + [2.0]) if phase else [1.0] * 7).float()
    total = (losses[..., :7].float() * valid * weights).sum()
    loss = total / (valid.sum().float() * weights.sum()).clamp_min(1)
    return loss, {}


def load_training_data():
    archive = WORKSPACE / 'task2_training_data.zip'
    assert engine.sha(archive) == ARCHIVE_SHA
    with zipfile.ZipFile(archive) as stream:
        manifest = json.loads(stream.read('task2_training_manifest.json'))
    root = WORKSPACE / 'data/libero'
    for name, detail in manifest['files'].items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve())
        assert path.stat().st_size == detail['bytes'] and engine.sha(path) == detail['sha256'], name
    episodes = manifest['episodes']
    assert len(episodes) == len(set(episodes)) == 34 and manifest['frames'] == 9990
    dataset = LeRobotDataset('lerobot/libero', root=root, revision=manifest['revision'], episodes=episodes,
                             delta_timestamps={'action': [i/10 for i in range(10)]}, video_backend='pyav')
    table = dataset.hf_dataset.with_format(None)
    assert len(dataset) == len(table) == 9990
    assert {int(n) for n in table['task_index']} == {2} and sorted(set(table['episode_index'])) == episodes
    transport, grasp, records = infer_windows(table['episode_index'], table['frame_index'], table['observation.state'], table['action'])
    assert transport.sum() == 1853 and grasp.sum() == 1619, (int(transport.sum()), int(grasp.sum()))
    return dataset, table, manifest, {'transport': transport, 'wrist_grasp': grasp}, records


def freeze_sources(episodes, mask, rng):
    """Non-overlapping replay blocks repeat an earlier frame from the same demo."""
    ids = np.arange(len(episodes))
    start = 0
    while start < len(ids):
        if not mask[start]:
            start += 1
            continue
        stop = min(len(ids), start + int(rng.integers(6, 16)))
        end = start + 1
        while end < stop and episodes[end] == episodes[start] and mask[end]:
            end += 1
        ids[start:end] = start
        start = end
    return ids


def train(name, source, dataset, table, mask, report):
    directory = ROOT / name
    directory.mkdir()
    cfg = engine.load_image_compatible_config(source)
    cfg.pretrained_path = str(source)
    base = SmolVLAPolicy.from_pretrained(str(BASE), config=cfg, local_files_only=True, strict=True)
    policy = PeftModel.from_pretrained(base, str(source), is_trainable=True).to('cuda')
    loaded = engine.verify_loaded_adapter(policy, source, 'default')
    trainable = [p for _, p in policy.named_parameters() if p.requires_grad]
    assert len(trainable) == loaded['tensors_verified'] and all('lora_' in k for k, p in policy.named_parameters() if p.requires_grad)
    pre, _ = engine.make_pre_post_processors(cfg, str(source), preprocessor_overrides={'device_processor': {'device': 'cuda'},
                                                        'tokenizer_processor': {'tokenizer_name': str(engine.TOKENIZER)}})
    opt = torch.optim.AdamW(trainable, lr=5e-7, betas=(.9, .95), eps=1e-8, weight_decay=1e-6, foreach=False)
    rng = np.random.default_rng(42)
    aug = np.random.default_rng(43)
    weights = np.where(mask, 3., 1.)
    sample_p = weights / weights.sum()
    anchors = freeze_sources(table['episode_index'], mask, aug)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy.train()
    counts = Counter()
    source_sha = engine.sha(source / 'adapter_model.safetensors')
    source_weights = load_file(str(source / 'adapter_model.safetensors'))
    report['heads'][name] = {'planned_updates': STEPS, 'completed_updates': 0, 'source_sha256': source_sha,
                             'loaded': loaded, 'phase_frames': int(mask.sum()), 'phase_probability': float(sample_p[mask].sum())}
    engine.write_json(FILE, report)
    with (directory / 'metrics.jsonl').open('x') as log:
        for step in range(1, STEPS+1):
            ids = rng.choice(len(dataset), size=BATCH, replace=True, p=sample_p)
            samples = [dataset[int(i)] for i in ids]
            slots = [int((~sample['action_is_pad']).sum()) for sample in samples]
            assert all(slots)
            denom = sum(slots)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.
            for index, sample, valid in zip(ids, samples, slots, strict=True):
                batch = pre(default_collate([sample]))
                batch['_phase_anchor'] = bool(mask[index])
                mode = 'healthy'
                if name == 'wrist_grasp' and mask[index]:
                    draw = float(aug.random())
                    if draw < .33:
                        batch['observation.images.camera2'].zero_()
                        mode = 'zero'
                    elif draw < .66:
                        previous = pre(default_collate([dataset[int(anchors[index])]]))
                        batch['observation.images.camera2'] = previous['observation.images.camera2']
                        mode = 'freeze'
                counts[mode] += 1
                counts['phase'] += bool(mask[index])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f'Non-finite loss for {name} step {step}')
                weighted = loss * (valid/denom)
                weighted.backward()
                loss_sum += float(weighted.detach())
            norm = torch.nn.utils.clip_grad_norm_(trainable, 10., error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 10 == 0:
                snapshot = {'step': step, 'loss': loss_sum, 'grad_norm': float(norm), 'samples': dict(counts)}
                log.write(json.dumps(snapshot) + '\n')
                log.flush()
                report['heads'][name].update(completed_updates=step, latest=snapshot)
                engine.write_json(FILE, report)
    dest = directory / 'pretrained_model'
    dest.mkdir()
    policy.save_pretrained(dest, safe_serialization=True)
    for path in source.iterdir():
        if path.name in ('config.json', 'adapter_config.json', 'policy_preprocessor.json', 'policy_postprocessor.json') or (path.name.startswith('policy_') and path.suffix == '.safetensors'):
            shutil.copy2(path, dest / path.name)
    checked = engine.verify_loaded_adapter(policy, dest, 'default')
    weights = load_file(str(dest / 'adapter_model.safetensors'))
    assert weights.keys() == source_weights.keys() and all(torch.isfinite(t).all() for t in weights.values())
    changed = sum(not torch.equal(value, source_weights[key]) for key, value in weights.items())
    assert changed > 0 and source_sha == engine.sha(source / 'adapter_model.safetensors')
    assert {int(value['step'].item()) for value in opt.state.values()} == {STEPS}
    torch.save({'step': STEPS, 'optimizer': opt.state_dict(), 'sampling_rng': rng.bit_generator.state,
                'augmentation_rng': aug.bit_generator.state, 'torch_cpu_rng': torch.get_rng_state(),
                'torch_device_rng': torch.cuda.get_rng_state_all()}, directory / 'training_state.pt')
    report['heads'][name].update(checkpoint=str(dest), output_sha256=engine.sha(dest/'adapter_model.safetensors'),
                                 changed_tensors=changed, final_load=checked)
    engine.write_json(FILE, report)


def main():
    if FILE.exists():
        raise RuntimeError('Training report already exists')
    engine.run_comparison.PACKAGE = engine.PACKAGE
    digest = engine.verify_package()
    report = {'status': 'running', 'active': 'data', 'heads': {}, 'started_at': datetime.now(timezone.utc).isoformat(),
              'frozen_reference_sha256': digest, 'dataset_archive_sha256': ARCHIVE_SHA,
              'task_index': 2, 'uses_evaluation_data': False,
              'source_sha256': {name: engine.sha(ROOT / name) for name in ('train_phase_adapters.py', 'phase_windows.py')},
              'recipe': {'updates_per_head': STEPS, 'batch_size': BATCH, 'learning_rate': 5e-7,
                         'phase_sampling_multiplier': 3.0, 'phase_motion_weight': 1.25, 'phase_gripper_weight': 2.0,
                         'wrist_augmentation': {'zero': .33, 'freeze': .33, 'healthy': .34}, 'freeze_window_frames': [6, 15]}}
    engine.write_json(FILE, report)
    try:
        torch.set_num_threads(2)
        engine.install_training_vision_positions()
        report['verified_loss_contract'] = install_training_loss_semantics()
        SmolVLAPolicy.forward = action_loss
        dataset, table, manifest, phases, records = load_training_data()
        report.update(episodes=manifest['episodes'], frames=len(dataset), revision=manifest['revision'], phase_windows=records)
        for name, source in (('transport', 'clean'), ('wrist_grasp', 'c01_wrist')):
            report['active'] = name
            engine.write_json(FILE, report)
            train(name, engine.PACKAGE / 'heads' / source, dataset, table, phases[name], report)
            torch.cuda.empty_cache()
        assert engine.verify_package() == digest
        report.update(status='complete', active=None)
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        engine.write_json(FILE, report)


if __name__ == '__main__':
    main()
