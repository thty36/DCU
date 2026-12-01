"""Observe the first220 control steps of an unchanged native checkpoint."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

HOME=Path('/public/home/xdzs2026_b0154')
ROOT=HOME/'smolvla_start/document_runs/new_failure_diagnosis_20261025'
OUT=Path(os.environ['DCU_NATIVE_EVAL_OUT'])
sys.path.insert(0,str(HOME/'dcu_workspace/scripts'))

def main():
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionEmbeddings
    import lerobot.scripts.lerobot_eval as evaluator
    # Resolve this wrapper from the task snapshot, with native source verification unchanged.
    import dual_native_eval_20261025 as native
    lock=(HOME/'dcu_workspace/.dcu_model_task.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    trace=[];policy_actions=[];latest={};meta={'diagnostic_prefix_only':True,'max_steps':220,'weight_updates':0,'oracle_used_for_policy':False}
    original_reset=LiberoEnv.reset;original_step=LiberoEnv.step;original_make=evaluator.make_policy
    def save():
        if not OUT.exists():return
        data={'metadata':meta,'steps':trace,'policy_actions':policy_actions}
        temp=OUT/'control_trace.json.tmp';temp.write_text(json.dumps(data,indent=2));temp.replace(OUT/'control_trace.json')
    def reset(self,*args,**kwargs):
        value=original_reset(self,*args,**kwargs);latest[id(self)]=value[0];return value
    def state_of(self):
        obs=latest[id(self)];r=obs['robot_state'];sim=self._env.sim;model=sim.model
        if hasattr(model,'body_names'):names=list(model.body_names)
        elif hasattr(model,'body_id2name'):names=[model.body_id2name(i)for i in range(model.nbody)]
        else:names=[model.body(i).name for i in range(model.nbody)]
        mug_names=[str(n)for n in names if 'mug'in str(n).lower()]
        # This scene also contains a porcelain mug distractor. Audit the object
        # named by this task, and keep all mug positions so selection is reviewable.
        name=next((n for n in mug_names if 'white_yellow_mug'in n and n.endswith('_main')),None)
        assert name is not None,repr(mug_names)
        body_id=names.index(name);positions=sim.data.body_xpos if hasattr(sim.data,'body_xpos')else sim.data.xpos
        mug=np.array(positions[body_id]);eef=np.array(r['eef']['pos'])
        contacts=[]
        for c in sim.data.contact[:sim.data.ncon]:
            pair=[]
            for g in (c.geom1,c.geom2):
                if hasattr(model,'geom_id2name'):pair.append(str(model.geom_id2name(int(g))))
                else:pair.append(str(model.geom(int(g)).name))
            text=' '.join(pair).lower()
            if 'mug'in text and ('finger'in text or 'gripper'in text):contacts.append(pair)
        return {'eef_position':eef.tolist(),'gripper_qpos':np.asarray(r['gripper']['qpos']).tolist(),'mug_body':name,'mug_position':mug.tolist(),'all_mug_positions':{n:np.asarray(positions[names.index(n)]).tolist()for n in mug_names if n.endswith('_main')},'eef_mug_distance':float(np.linalg.norm(eef-mug)),'finger_mug_contacts':contacts}
    def step(self,action):
        before=state_of(self);value=original_step(self,action);latest[id(self)]=value[0]
        row={'step':len(trace),'before':before,'applied_action':np.asarray(action).tolist(),'success':bool(value[4].get('is_success',False))}
        if not value[2]:row['after']=state_of(self)
        trace.append(row)
        if len(trace)%20==0:save()
        return value
    def make(*args,**kwargs):
        policy=original_make(*args,**kwargs);base=policy.get_base_model();vision=next(m for m in base.modules()if isinstance(m,SmolVLMVisionEmbeddings))
        f=getattr(vision.forward,'__func__',vision.forward)
        meta.update(vision_weight_dtype=str(vision.patch_embedding.weight.dtype),vision_forward_is_instance_override='forward'in vision.__dict__,vision_old_forward_exists=hasattr(vision,'_old_forward'),vision_forward_file=getattr(getattr(f,'__code__',None),'co_filename',str(type(f))))
        def hook(module,inputs,kwargs):
            pixels=kwargs.get('pixel_values',inputs[0] if inputs else None)
            if 'vision_pixel_dtype'not in meta:meta['vision_pixel_dtype']=str(pixels.dtype)
        h=vision.register_forward_pre_hook(hook,with_kwargs=True)
        def pos_hook(module,inputs):
            if 'vision_position_ids_sha256'not in meta:
                p=inputs[0][0].detach().cpu();meta.update(vision_position_ids_sha256=hashlib.sha256(p.numpy().tobytes()).hexdigest(),vision_position_unique=int(p.unique().numel()),vision_position_count=int(p.numel()))
        vision.position_embedding.register_forward_pre_hook(pos_hook)
        # Same quantization arithmetic, evaluated for both dtypes without changing the model.
        maps={};n=vision.num_patches_per_side;idx=torch.arange(n,device='cuda',dtype=torch.float32);edges=torch.arange(1/n,1,1/n,device='cuda')
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.bucketize((idx/n*(1-1e-6)).to(dtype),edges,right=True);b=torch.bucketize((idx*(1/n)).clamp(max=1-1e-6).to(dtype),edges,right=True)
            ga=a[:,None]*n+a[None,:];gb=b[:,None]*n+b[None,:];maps[str(dtype)]={'different_positions':int((ga!=gb).sum()),'positions':n*n}
        meta['position_formula_by_dtype']=maps
        select=policy.select_action
        def action(batch,*args,**kwargs):
            value=select(batch,*args,**kwargs);policy_actions.append({'step':len(policy_actions),'normalized_action':value[0].detach().cpu().tolist(),'normalized_state':batch['observation.state'][0].detach().cpu().reshape(-1).tolist()});return value
        policy.select_action=action
        return policy
    LiberoEnv.reset=reset;LiberoEnv.step=step;evaluator.make_policy=make
    try:
        native.main();save()
        start=trace[0]['before']['mug_position'];zs=[s.get('after',s['before'])['mug_position'][2]for s in trace]
        summary={'control_steps':len(trace),'success':any(s['success']for s in trace),'minimum_eef_mug_distance':min(s['before']['eef_mug_distance']for s in trace),'mug_initial_position':start,'maximum_mug_height_above_start':max(zs)-start[2],'finger_mug_contact_steps':sum(bool(s['before']['finger_mug_contacts'])for s in trace),'close_command_steps':sum(s['applied_action'][6]>0 for s in trace),'metadata':meta}
        (OUT/'trace_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
    finally:save()
if __name__=='__main__':main()
