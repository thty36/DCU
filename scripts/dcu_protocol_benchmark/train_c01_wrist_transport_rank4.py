"""Fit a wrist transport-only rank-four residual on the approved task-2 demonstrations."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from peft import LoraConfig,PeftModel
import torch
from torch.utils.data import default_collate


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
INDEX = ROOT/'training.json'
SEALED = CASE/'protocol_c01_final_submission_20261120/C01_Double70_K10_NS10to5_GraspB4_72_17_Final'
PARENT = SEALED/'wrist/trained_head'
PARENT_SHA = '8bee829953dbe30333262bdf83e0f706fec60b09130bb358b3dabe026def44e6'
TARGETS = ('action_in_proj','action_out_proj','action_time_mlp_in','action_time_mlp_out')
RESIDUAL = 'wrist_transport_rank4'
STEPS = (20,40,60)
BATCH = 8
LR = 1e-7
sys.path.insert(0,str(CASE/'protocol_grasp_rank4_followup_20261118'))
import train_grasp_rank4_followup as prior


ENGINE = prior.ENGINE
TOOLS = prior.tools


def lengths_by_index(table,windows):
    episodes = np.asarray(table['episode_index'])
    frames = np.asarray(table['frame_index'])
    lengths = {}
    for window in windows:
        lift, release = (window[k] for k in ('lift_proxy','release_proxy'))
        if lift is None or release is None or release <= lift:
            continue
        indices = np.flatnonzero(episodes==window['episode'])
        indices = indices[np.argsort(frames[indices])]
        for position in range(lift,release+1):
            lengths[int(indices[position])] = release-position+1
    if not lengths:
        raise RuntimeError('Missing lift-through-release windows in official demonstration data')
    return lengths


def train(report):
    if ENGINE.sha(PARENT/'adapter_model.safetensors') != PARENT_SHA:
        raise RuntimeError('Original wrist blend differs from the 72.17 release')
    torch.set_num_threads(2)
    ENGINE.install_training_vision_positions()
    TOOLS.install_training_loss_semantics()
    dataset,table,manifest,_,windows = TOOLS.load_training_data()
    lengths = lengths_by_index(table,windows)
    reporting = {**report,'demo_episodes':len(manifest['episodes']),'demo_frames':manifest['frames'],
                 'eligible_frames':len(lengths),'original_state_action_language':True,
                 'wrist_input':'zero','parent_wrist_sha256':PARENT_SHA}
    report.update(reporting)
    ENGINE.write_json(INDEX,report)
    config = ENGINE.load_image_compatible_config(PARENT)
    config.pretrained_path = str(PARENT)
    base = TOOLS.SmolVLAPolicy.from_pretrained(str(TOOLS.BASE),config=config,local_files_only=True,strict=True)
    policy = PeftModel.from_pretrained(base,str(PARENT),is_trainable=False).to('cuda')
    ENGINE.verify_loaded_adapter(policy,PARENT,'default')
    targets = list(TARGETS)
    if isinstance(policy.peft_config['default'].target_modules,str):
        targets = r'.*\.(?:'+'|'.join(TARGETS)+')'
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy.add_adapter(RESIDUAL,LoraConfig(r=4,lora_alpha=4,lora_dropout=0.,bias='none',target_modules=targets))
    policy.base_model.set_adapter(['default',RESIDUAL])
    for name,param in policy.named_parameters():
        param.requires_grad_(f'.{RESIDUAL}.' in name)
    selected = {name:param for name,param in policy.named_parameters() if param.requires_grad}
    if len(selected) != 8 or any(not any(f'.{target}.' in key for target in TARGETS) for key in selected):
        raise RuntimeError('Only the four Action Decoder target layers may train')
    report['trainable_parameters'] = sum(param.numel() for param in selected.values())
    pre,_ = ENGINE.make_pre_post_processors(config,str(PARENT),preprocessor_overrides={
        'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(ENGINE.TOKENIZER)}})
    optimizer = torch.optim.AdamW(selected.values(),lr=LR,betas=(.9,.95),eps=1e-8,weight_decay=1e-6,foreach=False)
    rng = np.random.default_rng(42)
    eligible = tuple(lengths)
    policy.train()
    with patch.object(TOOLS.SmolVLAPolicy,'forward',TOOLS.action_loss),(ROOT/'training.jsonl').open('x') as log:
        for step in range(1,STEPS[-1]+1):
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.
            for index in rng.choice(eligible,size=BATCH):
                sample = dataset[int(index)]
                mask = sample['action_is_pad'].clone()
                mask[lengths[index]:] = True
                batch = pre(default_collate([{**sample,'action_is_pad':mask}]))
                batch['_phase_anchor'] = False
                batch['observation.images.camera2'].zero_()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,_ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f'Non-finite loss at update {step}')
                (loss/BATCH).backward()
                loss_total += float(loss.detach())/BATCH
            grad = float(torch.nn.utils.clip_grad_norm_(selected.values(),10.,error_if_nonfinite=True))
            optimizer.step()
            log.write(json.dumps({'step':step,'loss':loss_total,'gradient_norm':grad})+'\n')
            log.flush()
            if step in STEPS:
                ENGINE.verify_loaded_adapter(policy,PARENT,'default')
                with patch.multiple(prior,ROOT=ROOT,PARENT=PARENT,RESIDUAL=RESIDUAL):
                    exported = prior.save_checkpoint(policy,step)
                report['updates'] = step
                report['checkpoints'][str(step)] = {'path':str(exported),'sha256':ENGINE.sha(exported/'adapter_model.safetensors')}
                ENGINE.write_json(INDEX,report)


def main():
    os.fstat(int(os.environ['DCU_EVALUATION_LOCK_FD']))
    report = {'status':'training','rank':4,'steps':list(STEPS),'updates':0,'checkpoints':{},'learning_rate':LR}
    ENGINE.write_json(INDEX,report)
    try:
        train(report)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed',error=repr(error))
        raise
    finally:
        ENGINE.write_json(INDEX,report)


if __name__ == '__main__':
    main()
