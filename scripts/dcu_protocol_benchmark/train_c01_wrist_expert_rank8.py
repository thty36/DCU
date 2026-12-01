"""Train a full-episode wrist expert residual from the immutable 72.17 release."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from unittest.mock import patch

import numpy as np
from peft import LoraConfig, PeftModel
from safetensors.torch import load_file, save_file
import torch
from torch.utils.data import default_collate

from c01_wrist_export_audit import compare_export_cpu
from c01_wrist_expert_lora import (ACTION_TARGETS, action_difference, action_probes, pack_wrist_delta,
                                  relative_residual_norm)
from phase_windows import partition_wrist_expert_windows


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
SEALED = CASE/'protocol_c01_final_submission_20261120/C01_Double70_K10_NS10to5_GraspB4_72_17_Final'
SEALED_SHA = 'bbfb8c6f451c1620b894026b1fd42c066a21adee00041ef8b5290e9c9c83929d'
PARENT = SEALED/'wrist/trained_head'
PARENT_SHA = '8bee829953dbe30333262bdf83e0f706fec60b09130bb358b3dabe026def44e6'
RESIDUAL = 'wrist_expert_rank8'
RANK = 8
BATCH = 8
WRIST_VIEW = 'observation.images.camera2'
PHASE_CYCLE = {'early_approach':6, 'grasp':10, 'transport':18, 'post_release':6}
sys.path.insert(0,str(CASE/'protocol_grasp_rank4_followup_20261118'))
import train_grasp_rank4_followup as prior

ENGINE = prior.ENGINE
TOOLS = prior.tools


def wrist_input(preprocess, sample):
    batch = preprocess(default_collate([sample]))
    batch[WRIST_VIEW] = torch.zeros_like(batch[WRIST_VIEW])
    return batch


def phase_samples(episodes, masks):
    return {phase:{int(episode): np.flatnonzero(mask & (episodes==episode)) for episode in np.unique(episodes[mask])}
            for phase, mask in masks.items()}


def restored_training_mode(policy):
    policy.base_model.set_adapter(['default',RESIDUAL])
    for name,param in policy.named_parameters():
        param.requires_grad_(f'.{RESIDUAL}.' in name)
    policy.train()


def export_checkpoint(policy, output, step, probes):
    folder = output/f'checkpoint_{step:03d}'
    folder.mkdir()
    policy.save_pretrained(folder/'residual', selected_adapters=[RESIDUAL], safe_serialization=True)
    residual_dir = folder/'residual'/RESIDUAL
    residual_config = json.loads((residual_dir/'adapter_config.json').read_text())
    if residual_config['r'] != RANK:
        raise RuntimeError('Expected a rank-eight residual')
    parent_config = json.loads((PARENT/'adapter_config.json').read_text())
    packed, packed_config = pack_wrist_delta(load_file(PARENT/'adapter_model.safetensors'),parent_config,
        load_file(residual_dir/'adapter_model.safetensors'),residual_config)
    export = folder/'assets/wrist/trained_head'
    export.mkdir(parents=True)
    save_file(packed, export/'adapter_model.safetensors', metadata={'format':'pt'})
    ENGINE.write_json(export/'adapter_config.json',packed_config)
    for path in PARENT.iterdir():
        if path.name == 'config.json' or path.name.startswith('policy_'):
            shutil.copyfile(path, export/path.name)
    check = compare_export_cpu(ENGINE,TOOLS,PARENT,residual_dir,export,probes[::2])
    error = check['stacked_vs_merged']
    layers = check['loaded']['tensors_verified']//2
    files = {path.name:ENGINE.sha(path) for path in export.iterdir()}
    manifest = {'role':'wrist','method':'per_layer_weighted_delta_concatenation',
                'trained_sha256':files['adapter_model.safetensors'],'files_sha256':files,
                'parent_sha256':PARENT_SHA,'residual_rank':RANK,'stacked_vs_merged':error}
    ENGINE.write_json(export.parent/'head_override.json',manifest)
    return {'path':str(export),'trained_sha256':manifest['trained_sha256'],'stacked_vs_merged':error,
            'audit_device':check['device'],'layers_checked':layers,'rank_counts':dict(Counter(
                [packed_config['r']]*(layers-len(packed_config['rank_pattern']))
                +list(packed_config['rank_pattern'].values())))}


def train(output, steps, lr, state):
    if ENGINE.sha(SEALED/'seal_manifest.json') != SEALED_SHA or ENGINE.sha(PARENT/'adapter_model.safetensors') != PARENT_SHA:
        raise RuntimeError('Unexpected frozen 72.17 release')
    torch.set_num_threads(2)
    ENGINE.install_training_vision_positions()
    TOOLS.install_training_loss_semantics()
    dataset, table, manifest, _, landmarks = TOOLS.load_training_data()
    episodes, frames = map(np.asarray, (table['episode_index'],table['frame_index']))
    masks, partitions = partition_wrist_expert_windows(episodes,frames,landmarks)
    pools = phase_samples(episodes,masks)
    if not all(pools.values()):
        raise RuntimeError('A requested training phase has no samples')
    state.update(episodes=manifest['episodes'],frames=manifest['frames'],
                 phase_counts={key:int(mask.sum()) for key,mask in masks.items()},landmarks=partitions,
                 parent_wrist_sha256=PARENT_SHA,phase_cycle=PHASE_CYCLE,original_state_action_language=True)
    index = output/'training.json'
    ENGINE.write_json(index,state)

    cfg = ENGINE.load_image_compatible_config(PARENT)
    cfg.pretrained_path = str(PARENT)
    base = TOOLS.SmolVLAPolicy.from_pretrained(str(TOOLS.BASE),config=cfg,local_files_only=True,strict=True)
    policy = PeftModel.from_pretrained(base,str(PARENT),is_trainable=False).to('cuda')
    ENGINE.verify_loaded_adapter(policy,PARENT,'default')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy.add_adapter(RESIDUAL,LoraConfig(r=RANK,lora_alpha=RANK,lora_dropout=0.,bias='none',target_modules=ACTION_TARGETS))
    restored_training_mode(policy)
    selected = {name:param for name,param in policy.named_parameters() if param.requires_grad}
    layers = {name:layer for name,layer in policy.base_model.model.named_modules()
              if hasattr(layer,'lora_A') and RESIDUAL in layer.lora_A}
    if (len(selected) != 2*len(layers) or not layers or any(not re.fullmatch(ACTION_TARGETS,name) for name in layers)
            or any(param.dtype != torch.float32 for param in selected.values())):
        raise RuntimeError('Unexpected trainable layers or residual dtype')
    state.update(trainable_parameters=sum(param.numel() for param in selected.values()),target_layers=sorted(layers))
    pre,_ = ENGINE.make_pre_post_processors(cfg,str(PARENT),preprocessor_overrides={
        'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(ENGINE.TOKENIZER)}})
    fixed = np.random.default_rng(261120)
    probes = [(5 if name=='transport' else 10,wrist_input(pre,dataset[int(index)]))
              for name,mask in masks.items() for index in fixed.choice(np.flatnonzero(mask),2,replace=True)]
    baseline = action_probes(policy,probes,'default')
    state['probe_repeatability'] = action_difference(baseline,action_probes(policy,probes,'default'))
    restored_training_mode(policy)
    optimizer = torch.optim.AdamW(selected.values(),lr=lr,betas=(.9,.95),eps=1e-8,weight_decay=1e-6,foreach=False)
    rng = np.random.default_rng(42)
    cycle = [name for name,count in PHASE_CYCLE.items() for _ in range(count)]
    interval = len(cycle)//BATCH
    observed = Counter()
    checkpoints = {20} if steps==20 else ({40,80,120} if steps==120 else {80,160,steps})
    with patch.object(TOOLS.SmolVLAPolicy,'forward',TOOLS.action_loss),(output/'training.jsonl').open('x') as log:
        for step in range(1,steps+1):
            offset = (step-1)%interval*BATCH
            if offset==0:
                order = rng.permutation(cycle)
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.
            for phase in order[offset:offset+BATCH]:
                pool = pools[phase]
                episode = int(rng.choice(list(pool)))
                index_in_table = int(rng.choice(pool[episode]))
                observed[phase] += 1
                batch = wrist_input(pre,dataset[index_in_table])
                batch['_phase_anchor'] = False
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,_ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f'Non-finite flow matching loss at step {step}')
                (loss/BATCH).backward()
                loss_total += float(loss.detach())/BATCH
            norm = float(torch.nn.utils.clip_grad_norm_(selected.values(),10.,error_if_nonfinite=True))
            optimizer.step()
            log.write(json.dumps({'step':step,'loss':loss_total,'gradient_norm':norm})+'\n')
            log.flush()
            if step in (10,20):
                norms = {name:relative_residual_norm(layer) for name,layer in layers.items()}
                changed = action_difference(baseline,action_probes(policy,probes,['default',RESIDUAL]))
                if not all(math.isfinite(value) for value in norms.values()):
                    raise RuntimeError('Non-finite layer residual norm')
                state['pilot_audit'][str(step)] = {'effective_weight_relative_norm':norms,'action_drift':changed}
                restored_training_mode(policy)
                state.update(updates=step,sampled_phases=dict(observed))
                ENGINE.write_json(index,state)
            if step in checkpoints:
                ENGINE.verify_loaded_adapter(policy,PARENT,'default')
                state['checkpoints'][str(step)] = export_checkpoint(policy,output,step,probes)
                state.update(updates=step,sampled_phases=dict(observed))
                ENGINE.write_json(index,state)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output',type=Path,required=True)
    args.add_argument('--steps',type=int,choices=(20,120,160,240),default=20)
    args.add_argument('--lr',type=float,choices=(5e-6,1e-5,2e-5),default=1e-5)
    config = args.parse_args()
    os.fstat(int(os.environ['DCU_EVALUATION_LOCK_FD']))
    output = config.output.resolve()
    if not output.is_relative_to(ROOT) or output==ROOT:
        raise RuntimeError('Training requires a new output directory in the independent experiment')
    output.mkdir()
    state = {'status':'running','updates':0,'checkpoints':{},'pilot_audit':{},'lr':config.lr,'steps':config.steps,'rank':RANK}
    index = output/'training.json'
    ENGINE.write_json(index,state)
    try:
        train(output,config.steps,config.lr,state)
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        ENGINE.write_json(index,state)


if __name__=='__main__':
    main()
