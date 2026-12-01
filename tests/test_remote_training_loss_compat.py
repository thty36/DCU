"""Check actual extracted loss semantics and gradients without loading a VLM."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'handoff/remote'))
import training_loss_compat as compat


def source_forward(path):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SmolVLAPolicy')
    node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward'))
    namespace={name:getattr(compat,name) for name in (
        'Tensor','ACTION','OBS_STATE','OBS_LANGUAGE_TOKENS','OBS_LANGUAGE_ATTENTION_MASK')}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['forward']


class TrainingLossCompatibilityTests(unittest.TestCase):
    def make_policy(self):
        values=torch.tensor([[1.,3.,100.],[5.,200.,300.]],dtype=torch.float64)
        losses=torch.full((2,3,32),997.,dtype=torch.float64)
        losses[:,:,:7]=values[:,:,None]
        losses.requires_grad_()
        policy=SimpleNamespace(config=SimpleNamespace(adapt_to_pi_aloha=False,
            max_action_dim=32,action_feature=SimpleNamespace(shape=(7,))),
            prepare_images=lambda batch:([],[]),prepare_state=lambda batch:None,
            prepare_action=lambda batch:batch[compat.ACTION],
            model=SimpleNamespace(forward=lambda *args:losses))
        batch={compat.ACTION:torch.zeros(2,3,7),compat.OBS_LANGUAGE_TOKENS:None,
               compat.OBS_LANGUAGE_ATTENTION_MASK:None,
               'action_is_pad':torch.tensor([[False,False,True],[False,True,True]])}
        return policy,batch,losses

    def test_valid_real_action_entries_and_gradient(self):
        policy,batch,losses=self.make_policy()
        loss,metrics=compat.training_forward(policy,batch)
        self.assertEqual(loss.item(),3.)
        self.assertEqual(metrics['loss'],3.)
        loss.backward()
        expected=torch.zeros_like(losses)
        expected[:,:,:7]=(~batch['action_is_pad'])[:,:,None]/21.
        torch.testing.assert_close(losses.grad,expected,rtol=1e-7,atol=1e-12)

    def test_per_sample_uses_each_samples_valid_count(self):
        policy,batch,_=self.make_policy()
        loss,metrics=compat.training_forward(policy,batch,reduction='none')
        torch.testing.assert_close(loss,torch.tensor([2.,5.],dtype=torch.float64))
        self.assertEqual(metrics['loss'],3.5)

    def test_no_mask_and_all_pad_match_training_runtime(self):
        policy,batch,losses=self.make_policy()
        batch.pop('action_is_pad')
        loss,_=compat.training_forward(policy,batch)
        self.assertEqual(loss.item(),609./6.)
        batch['action_is_pad']=torch.ones(2,3,dtype=torch.bool)
        loss,_=compat.training_forward(policy,batch)
        self.assertEqual(loss.item(),0.)
        loss.backward()
        self.assertEqual(losses.grad.abs().max().item(),0.)

    def test_verbatim_forward_matches_installed_061_for_each_reduction(self):
        installed=source_forward(ROOT/'.venv/Lib/site-packages/lerobot/policies/smolvla/modeling_smolvla.py')
        self.assertEqual(compat._forward_ast_sha256(installed),compat.TRAINING_FORWARD_AST_SHA256)
        for reduction in ('mean','none'):
            for mask in ('mixed','none','all'):
                with self.subTest(reduction=reduction,mask=mask):
                    policy,batch,_=self.make_policy()
                    if mask=='none':batch.pop('action_is_pad')
                    if mask=='all':batch['action_is_pad']=torch.ones(2,3,dtype=torch.bool)
                    actual,metrics=compat.training_forward(policy,batch,reduction=reduction)
                    expected,expected_metrics=installed(policy,batch,reduction=reduction)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    self.assertEqual(metrics,expected_metrics)

    def test_original_image_loss_is_different_and_install_is_guarded(self):
        old=source_forward(ROOT/'tmp/remote_smolvla_044/modeling_smolvla.py')
        policy,batch,_=self.make_policy()
        old_loss,_=old(policy,batch)
        new_loss,_=compat.training_forward(policy,batch)
        self.assertGreater(old_loss.item(),new_loss.item())
        policy_class=type('ImagePolicy',(),{'forward':old})
        meta=compat.install_training_loss_semantics(policy_class)
        self.assertFalse(meta['already_applied'])
        self.assertIs(policy_class.forward,compat.training_forward)
        self.assertTrue(compat.install_training_loss_semantics(policy_class)['already_applied'])
        installed=source_forward(ROOT/'.venv/Lib/site-packages/lerobot/policies/smolvla/modeling_smolvla.py')
        unexpected=type('UnexpectedPolicy',(),{'forward':installed})
        with self.assertRaisesRegex(RuntimeError,'Unexpected image training loss'):
            compat.install_training_loss_semantics(unexpected)


if __name__=='__main__':unittest.main()
