"""CPU verification inside the course environment; does not instantiate a model."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from native_valid_action_loss import install_valid_action_loss,valid_action_forward,_ast_sha

def main():
    home=Path('/public/home/xdzs2026_b0154')
    sys.path.insert(0,str(home/'dcu_workspace/scripts'))
    from training_loss_compat import training_forward
    methods=['select_action','predict_action_chunk','reset','prepare_images','prepare_state','prepare_action']
    before={n:getattr(SmolVLAPolicy,n)for n in methods}
    source=Path(sys.modules[SmolVLAPolicy.__module__].__file__)
    original_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    original_ast=_ast_sha(SmolVLAPolicy.forward)
    installed=install_valid_action_loss(SmolVLAPolicy)
    assert all(getattr(SmolVLAPolicy,n)is before[n]for n in methods)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original_sha
    torch.set_num_threads(2);torch.manual_seed(42)
    core_losses=torch.randn(8,50,32).square().requires_grad_()
    class Stub:
        config=SimpleNamespace(adapt_to_pi_aloha=False,max_action_dim=32,action_feature=SimpleNamespace(shape=[7]))
        model=SimpleNamespace(forward=lambda *args:core_losses)
        def prepare_images(self,batch):return [],[]
        def prepare_state(self,batch):return None
        def prepare_action(self,batch):return None
    p=Stub();mask=torch.arange(50)[None,:]>=torch.tensor([50,50,50,50,50,21,6,1])[:,None]
    batch={'observation.language.tokens':None,'observation.language.attention_mask':None,'action_is_pad':mask}
    cases={}
    for reduction in ['mean','none']:
        current,_=valid_action_forward(p,dict(batch),reduction=reduction)
        reference,_=training_forward(p,dict(batch),reduction=reduction)
        cg=torch.autograd.grad(current.sum(),core_losses,retain_graph=True)[0]
        rg=torch.autograd.grad(reference.sum(),core_losses,retain_graph=True)[0]
        assert torch.equal(current,reference)and torch.equal(cg,rg)
        cases[reduction]={'max_loss_error':float((current-reference).abs().max()),'max_gradient_error':float((cg-rg).abs().max())}
    result={'status':'completed','device':'cpu','model_instantiated':False,'optimizer_created':False,'weight_updates':0,
        'original_forward_ast_sha256':original_ast,'installed':installed,'idempotent':install_valid_action_loss(SmolVLAPolicy)['already_applied'],
        'inference_methods_unchanged':methods,'installed_source_sha256':original_sha,'installed_source_unchanged':True,
        'equality_to_existing_verified_compat':cases}
    output=home/'smolvla_start/document_runs/new_failure_diagnosis_20261025/loss_repair_verification.json'
    with output.open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
