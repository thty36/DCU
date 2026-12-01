# Copyright 2025 HuggingFace Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-local repair for the audited LeRobot0.4.4 SmolVLA training objective.

Adapted from the already verified training_loss_compat implementation. This
module changes the training loss only; it does not change inference, vision,
weights, optimizer settings, or installed packages. Install before training.
"""
import ast
import hashlib
import inspect
import json
import textwrap
import torch

EXPECTED_NATIVE_AST='f14f68a11e817120665338dbd59b42af513eba51f334795fe28a900bb8ea8027'

def valid_action_forward(self,batch,noise=None,time=None,reduction='mean'):
    if reduction not in ('mean','none'):
        raise ValueError('Expected reduction mean or none')
    if self.config.adapt_to_pi_aloha:
        batch['observation.state']=self._pi_aloha_decode_state(batch['observation.state'])
        batch['action']=self._pi_aloha_encode_actions_inv(batch['action'])
    images,image_masks=self.prepare_images(batch)
    state=self.prepare_state(batch)
    actions=self.prepare_action(batch)
    losses=self.model.forward(images,image_masks,batch['observation.language.tokens'],
        batch['observation.language.attention_mask'],state,actions,noise,time)
    action_dim=self.config.action_feature.shape[0]
    if losses.ndim!=3 or not 0<action_dim<=losses.shape[-1]:
        raise ValueError('Loss tensor does not match the real action feature')
    losses=losses[:,:,:action_dim]
    details={'losses_after_forward':float(losses.detach().mean())}
    padding=batch.get('action_is_pad')
    if padding is not None:
        if padding.dtype!=torch.bool or padding.shape!=losses.shape[:2]:
            raise ValueError('action_is_pad must be a bool mask of shape batch,time')
        valid=~padding
        losses=losses*valid.unsqueeze(-1)
        details['losses_after_in_ep_bound']=float(losses.detach().mean())
    details['losses_after_rm_padding']=float(losses.detach().mean())
    if reduction=='none':
        value=losses.mean(dim=(1,2)) if padding is None else losses.sum(dim=(1,2))/(valid.sum(1)*action_dim).clamp_min(1)
        details['loss']=float(value.detach().mean())
    else:
        value=losses.mean() if padding is None else losses.sum()/(valid.sum()*action_dim).clamp_min(1)
        details['loss']=float(value.detach())
    return value,details

def _ast_sha(function):
    node=ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node.name='forward'
    def canonical(value):
        if isinstance(value,ast.AST):return [type(value).__name__,[(k,canonical(v))for k,v in ast.iter_fields(value)if k!='type_params']]
        if isinstance(value,list):return [canonical(v)for v in value]
        return value
    return hashlib.sha256(json.dumps(canonical(node),separators=(',',':')).encode()).hexdigest()

def install_valid_action_loss(policy_class=None):
    if policy_class is None:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        policy_class=SmolVLAPolicy
    already=policy_class.forward is valid_action_forward
    if not already:
        digest=_ast_sha(policy_class.forward)
        if digest!=EXPECTED_NATIVE_AST:
            raise RuntimeError(f'Unrecognized training forward {digest}; refusing to replace it')
        policy_class.forward=valid_action_forward
    return {'type':'real_action_and_episode_mask_loss','already_applied':already,
        'original_forward_ast_sha256':EXPECTED_NATIVE_AST,'weights_modified':False,
        'inference_modified':False,'vision_modified':False,'installed_packages_modified':False}
