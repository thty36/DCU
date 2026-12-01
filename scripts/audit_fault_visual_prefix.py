"""Audit expanded fault LoRA loading and a disposable visual-prefix update.

Uses existing task2 fixtures only. No simulator score, no saved training update.
Run after confirming this machine has no other VLM job.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'data/hf'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from dual_adapter_loading import verify_loaded_adapter
from lora_training_scope import apply_training_scope


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter',type=Path,default=ROOT/'outputs/fault_visual_prefix_initialization_20261023')
    parser.add_argument('--fixtures',type=Path,default=ROOT/'handoff/dcu_validation_payload_20261023/fixtures')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.adapter/'adapter_model.safetensors'
    report={'status':'starting','started_at':datetime.now(timezone.utc).isoformat(),
            'adapter':str(args.adapter.resolve()),'adapter_sha256':sha(path),'scratch_only':True,
            'scope':'Actual GPU load/forward/backward/one disposable AdamW update; not task success',
            'source_sha256':sha(Path(__file__))}
    def save():
        tmp=args.out/'report.json.tmp'
        tmp.write_text(json.dumps(report,indent=2),encoding='utf-8')
        tmp.replace(args.out/'report.json')
    save()
    try:
        torch.manual_seed(42)
        assert torch.cuda.is_available()
        report['gpu']=torch.cuda.get_device_name(0)
        cfg=PreTrainedConfig.from_pretrained(str(args.adapter))
        cfg.device='cuda'
        cfg.load_vlm_weights=False
        started=time.monotonic()
        base=SmolVLAPolicy.from_pretrained(str(ROOT/'models/smolvla_base'),config=cfg,strict=True)
        policy=PeftModel.from_pretrained(base,str(args.adapter),is_trainable=True).to('cuda').eval()
        report['load_audit']=verify_loaded_adapter(policy,args.adapter,'default')
        scope=apply_training_scope(policy,'visual-prefix')
        report['trainable_scope_audit']=scope
        assert scope['trainable_tensors']==58
        report['load_seconds']=time.monotonic()-started
        save()
        with np.load(args.fixtures/'frame_100.npz',allow_pickle=False) as data:
            batch={k:torch.from_numpy(data[k].copy()).to('cuda') for k in data.files}
        with np.load(args.fixtures/'frame_000.npz',allow_pickle=False) as data:
            first_wrist=torch.from_numpy(data['observation.images.camera2'].copy()).to('cuda')
        noise=torch.from_numpy(np.load(args.fixtures/'fixed_noise.npy',allow_pickle=False)).to('cuda')
        predictions={}
        for mode in ('normal','wrist_zero','wrist_initial_freeze'):
            current=dict(batch)
            if mode=='wrist_zero':current['observation.images.camera2']=torch.zeros_like(first_wrist)
            elif mode=='wrist_initial_freeze':current['observation.images.camera2']=first_wrist
            images,masks=base.prepare_images(current)
            state=base.prepare_state(current)
            with torch.inference_mode():
                prediction=base.model.sample_actions(images,masks,current['observation.language.tokens'],
                    current['observation.language.attention_mask'],state,noise=noise.clone())[:,:,:7]
            assert prediction.shape==(1,10,7) and torch.isfinite(prediction).all()
            predictions[mode]=prediction.cpu().numpy()
        np.savez_compressed(args.out/'predictions.npz',**predictions)
        report['forward_cases']=list(predictions)
        policy.train()
        frozen={name:p.detach().cpu().clone() for name,p in policy.named_parameters()
                if 'lora_' in name and not p.requires_grad}
        trainable=[(name,p) for name,p in policy.named_parameters() if p.requires_grad]
        policy.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=policy(dict(batch))
        assert torch.isfinite(loss)
        loss.backward()
        grads=[(name,p) for name,p in trainable if p.grad is not None]
        assert grads and all(torch.isfinite(p.grad).all() for _,p in grads)
        positive=[(name,p) for name,p in grads if 'lora_B' in name and p.grad.abs().max().item()>0]
        assert positive,'New visual-prefix B gradients are absent'
        checked_name,checked=positive[0]
        before=checked.detach().clone()
        optimizer=torch.optim.AdamW([p for _,p in trainable],lr=1e-6,foreach=False)
        optimizer.step()
        torch.cuda.synchronize()
        delta=float((checked.detach()-before).abs().max())
        assert delta>0
        named=dict(policy.named_parameters())
        assert all(torch.equal(named[name].detach().cpu(),value) for name,value in frozen.items())
        assert sha(path)==report['adapter_sha256']
        report.update(status='gpu_load_forward_visual_prefix_backward_update_passed',
            training_audit={'precision':'bfloat16','loss':float(loss.detach()),
                'finite_gradient_tensors':len(grads),'nonzero_B_gradients':len(positive),
                'checked_parameter':checked_name,'max_scratch_change':delta,
                'frozen_old_adapter_tensors_verified':len(frozen),'checkpoint_file_unchanged':True},
            max_memory_allocated=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:save()
    print(json.dumps({k:report[k] for k in ('status','adapter_sha256','training_audit')},indent=2))


if __name__=='__main__':main()
