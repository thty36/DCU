"""Check invalid targets cannot affect the training signal of deployed actions."""
from types import SimpleNamespace
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from native_valid_action_loss import valid_action_forward

class Policy:
    def __init__(self,losses):
        self.config=SimpleNamespace(adapt_to_pi_aloha=False,action_feature=SimpleNamespace(shape=[7]))
        self.model=SimpleNamespace(forward=lambda *args:losses)
    def prepare_images(self,batch):return [],[]
    def prepare_state(self,batch):return None
    def prepare_action(self,batch):return batch['action']

def batch(mask):
    value={'action':torch.zeros(2,3,7),'observation.language.tokens':None,'observation.language.attention_mask':None}
    if mask is not None:value['action_is_pad']=mask
    return value

def fixture():
    losses=torch.full((2,3,32),999.)
    losses[0,:2,:7]=1.;losses[1,:1,:7]=3.
    mask=torch.tensor([[False,False,True],[False,True,True]])
    return losses,mask

def test_valid_entries_determine_scalar_and_per_sample_objectives():
    losses,mask=fixture();p=Policy(losses)
    scalar,_=valid_action_forward(p,batch(mask))
    per_sample,_=valid_action_forward(p,batch(mask),reduction='none')
    assert scalar.item()==pytest.approx(5/3)
    assert per_sample.tolist()==pytest.approx([1.,3.])

def test_changing_unused_dimensions_or_padded_time_cannot_change_loss():
    losses,mask=fixture();first,_=valid_action_forward(Policy(losses),batch(mask))
    altered=losses.clone();altered[:,:,7:]=1e6;altered[mask]=-1e6
    second,_=valid_action_forward(Policy(altered),batch(mask))
    assert torch.equal(first,second)

def test_invalid_targets_have_no_gradient():
    losses,mask=fixture();losses.requires_grad_()
    value,_=valid_action_forward(Policy(losses),batch(mask));value.backward()
    assert torch.count_nonzero(losses.grad[:,:,7:])==0
    assert torch.count_nonzero(losses.grad[mask])==0
    assert torch.count_nonzero(losses.grad[~mask,:7])==21

def test_absent_time_mask_still_ignores_unused_action_dimensions():
    losses=torch.full((2,3,32),1000.);losses[:,:,:7]=2.
    value,_=valid_action_forward(Policy(losses),batch(None))
    assert value.item()==2.

def test_all_padding_is_finite_and_zero():
    value,_=valid_action_forward(Policy(torch.ones(2,3,32)),batch(torch.ones(2,3,dtype=torch.bool)))
    assert value.item()==0. and torch.isfinite(value)

def test_wrong_mask_shape_fails_explicitly():
    with pytest.raises(ValueError,match='action_is_pad'):
        valid_action_forward(Policy(torch.ones(2,3,32)),batch(torch.zeros(2,2,dtype=torch.bool)))
