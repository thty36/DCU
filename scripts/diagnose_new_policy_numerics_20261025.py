"""Fixed-input model diagnosis; no optimizer, weight update, or installed-file edits."""
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import traceback

HOME=Path('/public/home/xdzs2026_b0154')
COURSE=HOME/'smolvla_start'
WORKSPACE=HOME/'dcu_workspace'
ROOT=COURSE/'document_runs/new_failure_diagnosis_20261025'
SOURCE=COURSE/'document_runs/dual_continue_20261025_04/new_training/step15000/checkpoints/015000/pretrained_model'
EXPECTED='e72d24b0ee17f9254cef818f8372e57c63bba733f33f67caa13ee04f4b9aec25'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def main():
    lock=(WORKSPACE/'.dcu_model_task.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sha(SOURCE/'adapter_model.safetensors')==EXPECTED
    result={'status':'running','phase':'loading','diagnostic_only':True,'optimizer_created':False,'weight_updates':0,'adapter_sha256':EXPECTED}
    output=ROOT/'numeric_audit.json'
    assert not output.exists(),'Preserve prior diagnostic'
    def save():
        temp=output.with_suffix('.json.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(output)
    save()
    try:
        import numpy as np
        import torch
        import peft
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file
        from torch.utils.data import default_collate
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_policy,make_pre_post_processors
        import lerobot.policies.pretrained as pretrained_module
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionEmbeddings
        sys.path.insert(0,str(WORKSPACE/'scripts'))
        from eval_libero_image_fresh_20261024 import load_image_compatible_config
        from training_loss_compat import training_forward
        from vision_position_compat import install_training_vision_positions
        assert peft.__version__=='0.18.0' and torch.version.hip
        assert torch.cuda.mem_get_info()[0]>20*1024**3
        torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
        config=PreTrainedConfig.from_pretrained(SOURCE);config.pretrained_path=SOURCE;config.device='cuda'
        train_config=json.loads((SOURCE/'train_config.json').read_text())
        dataset=LeRobotDataset('lerobot/libero',root=COURSE/'data/libero',revision=train_config['dataset']['revision'],episodes=train_config['dataset']['episodes'],delta_timestamps={'action':[i/10 for i in range(50)]},video_backend='pyav')
        assert len(dataset)==9990
        table=dataset.hf_dataset.with_format(None);episodes=[int(v)for v in table['episode_index']]
        assert {int(v)for v in table['task_index']}=={2}
        ends=[i for i in range(len(episodes)-1) if episodes[i]!=episodes[i+1]]+[len(episodes)-1]
        starts=[0]+[i+1 for i in ends[:-1]]
        lengths=[b-a+1 for a,b in zip(starts,ends,strict=True)]
        result['dataset_padding']={
            'frames':len(dataset),'episodes':len(lengths),
            'horizon50_uniform_frame_padding_fraction':sum(sum(50-min(50,n-i)for i in range(n))for n in lengths)/(len(dataset)*50),
            'horizon10_uniform_frame_padding_fraction':sum(sum(10-min(10,n-i)for i in range(n))for n in lengths)/(len(dataset)*10),
            'diagnostic_batch_intentionally_includes_episode_tail':True}
        indices=[0,50,100,150,200,ends[0]-20,ends[0]-5,ends[0]]
        raw=default_collate([dataset[i]for i in indices])
        pre,post=make_pre_post_processors(config,SOURCE,preprocessor_overrides={'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(HOME/'smolvla/models/SmolVLM2-500M-Video-Instruct')}})
        batch=pre(dict(raw));assert tuple(batch['action'].shape)==(8,50,7)
        old_config=load_image_compatible_config(WORKSPACE/'payload/clean')
        old_pre,_=make_pre_post_processors(old_config,WORKSPACE/'payload/clean',preprocessor_overrides={'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(HOME/'smolvla/models/SmolVLM2-500M-Video-Instruct')}})
        old_batch=old_pre(dict(raw));pairs=[('action','action'),('action_is_pad','action_is_pad'),('observation.state','observation.state'),('observation.images.image','observation.images.camera1'),('observation.images.image2','observation.images.camera2'),('observation.language.tokens','observation.language.tokens'),('observation.language.attention_mask','observation.language.attention_mask')]
        errors={a:float((batch[a].to(torch.float64)-old_batch[b].to(torch.float64)).abs().max())for a,b in pairs}
        result['input_audit']={'indices':indices,'batch_keys':sorted(batch),'preprocessing_max_errors_vs_old':errors,'action_shape':list(batch['action'].shape),'actual_mask_key':'action_is_pad','wrong_mask_key_present':'actions_id_pad'in batch,'padding_steps_per_sample':batch['action_is_pad'].sum(1).cpu().tolist(),'task_texts':list(set(raw['task']))}
        assert max(errors.values())<=2e-6
        original_load=pretrained_module.load_model_as_safetensor
        loads=[]
        def audited_load(model,model_file,*args,**kwargs):
            outcome=original_load(model,model_file,*args,**kwargs)
            missing,unexpected=outcome
            loads.append({'path':str(Path(model_file).resolve()),'sha256':sha(Path(model_file)),'strict':kwargs.get('strict'),'missing_keys':list(missing),'unexpected_keys':list(unexpected)})
            return outcome
        pretrained_module.load_model_as_safetensor=audited_load
        policy=make_policy(config,ds_meta=dataset.meta)
        pretrained_module.load_model_as_safetensor=original_load
        result['base_loads']=loads
        assert len(loads)==1 and not loads[0]['missing_keys'] and not loads[0]['unexpected_keys']
        expected=load_file(str(SOURCE/'adapter_model.safetensors'));actual=get_peft_model_state_dict(policy)
        assert set(expected)==set(actual) and len(actual)==74
        assert all(torch.equal(v.detach().cpu(),expected[k])for k,v in actual.items())
        result['adapter_load']={'tensors':74,'max_error':0.0}
        base=policy.get_base_model()
        result['runtime_forward']={'filename':type(base).forward.__code__.co_filename,'source_sha256':hashlib.sha256(inspect.getsource(type(base).forward).encode()).hexdigest()}
        for n,p in policy.named_parameters():p.requires_grad_('lora_'in n)
        parameters=[(n,p)for n,p in policy.named_parameters()if p.requires_grad]
        assert len(parameters)==74
        captured=[];original_core=base.model.forward
        def capture_core(*args,**kwargs):
            losses=original_core(*args,**kwargs);captured.append(losses);return losses
        base.model.forward=capture_core
        policy.train();noise=torch.randn((8,50,32),device='cuda');times=torch.full((8,),.5,device='cuda')
        current,details=policy(dict(batch),noise=noise.clone(),time=times.clone())
        losses=captured[-1];assert tuple(losses.shape)==(8,50,32)
        valid=(~batch['action_is_pad']).unsqueeze(-1)
        correct=(losses[:,:,:7]*valid).sum()/(valid.sum()*7)
        native_check=losses.mean();assert torch.allclose(current,native_check,atol=1e-7)
        native_grad=torch.autograd.grad(current,[p for n,p in parameters],retain_graph=True)
        correct_grad=torch.autograd.grad(correct,[p for n,p in parameters])
        ng=torch.cat([g.reshape(-1).detach().cpu().to(torch.float64)for g in native_grad]);cg=torch.cat([g.reshape(-1).detach().cpu().to(torch.float64)for g in correct_grad])
        grad_cos=float(torch.nn.functional.cosine_similarity(ng,cg,dim=0))
        head=next(i for i,(n,p)in enumerate(parameters)if 'action_out_proj.lora_B.'in n)
        record={'native_32dim_loss':float(current.detach()),'valid_7dim_loss':float(correct.detach()),'real_dimension_loss_unmasked':float(losses[:,:,:7].mean().detach()),'unused_dimension_loss':float(losses[:,:,7:].mean().detach()),'unused_dim_fraction':25/32,'unused_dim_loss_fraction':float((losses[:,:,7:].sum()/losses.sum()).detach()),'temporal_padding_fraction':float(batch['action_is_pad'].float().mean()),'padding_time_loss_fraction':float((losses[batch['action_is_pad']].sum()/losses.sum()).detach()),'gradient_cosine_native_vs_correct':grad_cos,'gradient_norm_native':float(ng.norm()),'gradient_norm_correct':float(cg.norm()),'unused_action_output_native_gradient_max':float(native_grad[head][7:].abs().max()),'unused_action_output_correct_gradient_max':float(correct_grad[head][7:].abs().max())}
        del native_grad,correct_grad,ng,cg
        base.model.forward=original_core
        with torch.no_grad():patched,_=training_forward(base,dict(batch),noise=noise.clone(),time=times.clone())
        record['existing_compat_loss']=float(patched);record['compat_vs_manual_abs_error']=abs(float(patched)-record['valid_7dim_loss'])
        result['loss_audit']=record;result['phase']='offline_visual_position_ab';save()
        assert record['unused_action_output_correct_gradient_max']==0
        assert record['unused_action_output_native_gradient_max']>0
        assert record['compat_vs_manual_abs_error']<1e-5
        policy.eval();base.reset();original_vision=SmolVLMVisionEmbeddings.forward
        vision=next(m for m in base.modules()if isinstance(m,SmolVLMVisionEmbeddings))
        captures={}
        def pos_hook(module,args):
            if 'positions'not in captures:captures['positions']=args[0][0].detach().cpu()
        def embedding_hook(module,args,output):
            if 'embedding'not in captures:captures['embedding']=output[0].detach().cpu()
        h1=vision.position_embedding.register_forward_pre_hook(pos_hook);h2=vision.register_forward_hook(embedding_hook)
        common_noise=noise.clone();predictions={};vision_values={};rows=[]
        std=torch.as_tensor(load_file(str(SOURCE/'policy_postprocessor_step_0_unnormalizer_processor.safetensors'))['action.std'],device='cuda')
        mean=torch.as_tensor(load_file(str(SOURCE/'policy_postprocessor_step_0_unnormalizer_processor.safetensors'))['action.mean'],device='cuda')
        for label in ('native','canonical_positions'):
            captures.clear()
            if label=='canonical_positions':result['vision_override']=install_training_vision_positions()
            base.reset()
            with torch.inference_mode():pred=base.predict_action_chunk(dict(batch),noise=common_noise.clone())
            assert tuple(pred.shape)==(8,50,7) and torch.isfinite(pred).all()
            vision_values[label]={k:v.clone()for k,v in captures.items()};predictions[label]=pred.detach().cpu().numpy()
            physical=pred*std+mean;target=raw['action'].to('cuda');mask=valid[:,:10]
            e=(pred[:,:10]-batch['action'][:,:10]).square()
            pe=(physical[:,:10]-target[:,:10]).square()
            rows.append({'label':label,'normalized_first10_valid_mse':float((e*mask).sum()/(mask.sum()*7)),'physical_first10_valid_mse_per_dim':((pe*mask).sum((0,1))/mask.sum()).cpu().tolist(),'physical_first_actions':physical[:,0].cpu().tolist(),'gripper_target_first':target[:,0,6].cpu().tolist()})
        SmolVLMVisionEmbeddings.forward=original_vision;h1.remove();h2.remove()
        a,b=vision_values['native'],vision_values['canonical_positions']
        result['vision_audit']={'position_grid_side':vision.num_patches_per_side,'patch_size':vision.patch_size,'positions':int(a['positions'].numel()),'different_positions':int((a['positions']!=b['positions']).sum()),'embedding_max_abs_difference':float((a['embedding']-b['embedding']).abs().max()),'embedding_rmse':float((a['embedding']-b['embedding']).square().mean().sqrt()),'prediction_normalized_max_abs_difference':float(np.max(np.abs(predictions['native']-predictions['canonical_positions']))),'offline_predictions':rows}
        np.savez_compressed(ROOT/'offline_predictions.npz',**predictions,target_normalized=batch['action'].detach().cpu().numpy(),target_physical=raw['action'].numpy(),action_is_pad=batch['action_is_pad'].cpu().numpy(),native_position_ids=a['positions'].numpy(),canonical_position_ids=b['positions'].numpy())
        final=get_peft_model_state_dict(policy);assert all(torch.equal(v.detach().cpu(),expected[k])for k,v in final.items())
        assert sha(SOURCE/'adapter_model.safetensors')==EXPECTED
        result.update(status='completed',phase='completed',all_model_weights_unchanged=True,max_memory_allocated=torch.cuda.max_memory_allocated());save()
        print(json.dumps({'status':'completed','loss_audit':record,'vision_audit':result['vision_audit'],'base_loads':loads}),flush=True)
    except BaseException as exc:
        result.update(status='failed',error=repr(exc),traceback=traceback.format_exc());save();raise

if __name__=='__main__':main()
