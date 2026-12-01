"""Compare one original normalized input across runtimes; no task-success claim."""
import argparse
from dataclasses import fields
import hashlib
import inspect
import json
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from peft import PeftModel
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy,make_att_2d_masks

p=argparse.ArgumentParser()
p.add_argument('--workspace',type=Path,required=True)
p.add_argument('--base',type=Path,required=True)
p.add_argument('--vlm',default=None)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(exist_ok=False)
torch.set_num_threads(2)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
raw=json.loads((a.workspace/'payload/clean/config.json').read_text())
cfg=PreTrainedConfig.from_pretrained(str(a.base),local_files_only=True)
special={'input_features','output_features','normalization_mapping','type'}
known={f.name for f in fields(cfg)}
fc=type(next(iter(cfg.input_features.values())))
ft=type(next(iter(cfg.input_features.values())).type)
nt=type(next(iter(cfg.normalization_mapping.values())))
for k,v in raw.items():
    if k in known and k not in special:
        setattr(cfg,k,v)
for k in ('input_features','output_features'):
    setattr(cfg,k,{n:fc(type=ft(v['type']),shape=v['shape']) for n,v in raw[k].items()})
cfg.normalization_mapping={ft(k):nt(v) for k,v in raw['normalization_mapping'].items()}
cfg.device,cfg.load_vlm_weights='cuda',False
if a.vlm:
    cfg.vlm_model_name=a.vlm
base=SmolVLAPolicy.from_pretrained(str(a.base),config=cfg,strict=True,local_files_only=True)
policy=PeftModel.from_pretrained(base,str(a.workspace/'payload/clean')).cuda().eval()
smol=policy.get_base_model()
with np.load(a.workspace/'payload/fixtures/frame_000.npz') as d:
    batch={k:torch.from_numpy(d[k].copy()).cuda() for k in d.files}
noise=torch.from_numpy(np.load(a.workspace/'payload/fixtures/fixed_noise.npy')).cuda()
arrays={}
def record(name,t):
    if torch.is_tensor(t):
        arrays[name]=t.detach().float().cpu().numpy()

with torch.inference_mode():
    images,masks=smol.prepare_images(batch)
    for i,t in enumerate(images):record(f'image_{i}',t)
    state=smol.prepare_state(batch)
    record('prepared_state',state)
    prefix,pad,att=smol.model.embed_prefix(images,masks,batch['observation.language.tokens'],batch['observation.language.attention_mask'],state)
    for n,t in [('prefix_embedding',prefix),('prefix_padding',pad),('prefix_attention',att)]:record(n,t)
    att2=make_att_2d_masks(pad,att)
    pos=torch.cumsum(pad,dim=1)-1
    kw=dict(attention_mask=att2,position_ids=pos,past_key_values=None,inputs_embeds=[prefix,None],use_cache=cfg.use_cache)
    model=smol.model.vlm_with_expert
    if 'fill_kv_cache' in inspect.signature(model.forward).parameters:kw['fill_kv_cache']=True
    outputs,cache=model(**kw)
    record('prefix_hidden',outputs[0])
    for index in (0,15):
        if isinstance(cache,dict):
            k,v=cache[index]['key_states'],cache[index]['value_states']
        else:
            k,v=cache.layers[index].keys.transpose(1,2),cache.layers[index].values.transpose(1,2)
        record(f'cache_key_{index}',k)
        record(f'cache_value_{index}',v)
    velocity=smol.model.denoise_step(x_t=noise,prefix_pad_masks=pad,past_key_values=cache,timestep=torch.ones(1,device='cuda'))
    record('velocity_t1',velocity)
    record('prediction',smol.model.sample_actions(images,masks,batch['observation.language.tokens'],batch['observation.language.attention_mask'],state,noise=noise.clone()))
np.savez_compressed(a.output/'arrays.npz',**arrays)
metadata={'torch':torch.__version__,'hip':torch.version.hip,'vlm_runtime_config':model.config.to_dict(),
          'policy_config':{k:repr(getattr(cfg,k)) for k in known},
          'tensors':{k:{'shape':list(v.shape),'mean':float(v.mean()),'std':float(v.std()),'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in arrays.items()}}
(a.output/'report.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps({'status':'intermediate_probe_saved','output':str(a.output),'tensors':metadata['tensors']},indent=2),flush=True)
