# Copyright 2025 HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""Process-only LeRobot0.4.4 training loss alignment with local0.6.1.

The forward below is copied from the installed training runtime, not a new loss.
No weights, optimizer, inference methods, or installed packages are modified.
Install only before a NEW training process; this is not a completed DCU audit.
"""
import ast
import hashlib
import inspect
import json
import textwrap
from torch import Tensor
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

IMAGE_FORWARD_AST_SHA256='f14f68a11e817120665338dbd59b42af513eba51f334795fe28a900bb8ea8027'
TRAINING_FORWARD_AST_SHA256='a7eb306faa2e9891ee7eb7e80e3e1779a910a4a8767cc11a0d72143b773730da'

def training_forward(
    self, batch: dict[str, Tensor], noise=None, time=None, reduction: str = "mean"
) -> dict[str, Tensor]:
    """Do a full training forward pass to compute the loss.

    Args:
        batch: Training batch containing observations and actions.
        noise: Optional noise tensor for flow matching.
        time: Optional time tensor for flow matching.
        reduction: How to reduce the loss. Options:
            - "mean": Return scalar mean loss (default, backward compatible)
            - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
    """
    if self.config.adapt_to_pi_aloha:
        batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
        batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

    images, img_masks = self.prepare_images(batch)
    state = self.prepare_state(batch)
    lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
    lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
    actions = self.prepare_action(batch)
    actions_is_pad = batch.get("action_is_pad")
    loss_dict = {}
    losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
    original_action_dim = self.config.action_feature.shape[0]
    losses = losses[:, :, :original_action_dim]
    loss_dict["losses_after_forward"] = losses.clone().mean().item()

    if actions_is_pad is not None:
        in_episode_bound = ~actions_is_pad
        losses = losses * in_episode_bound.unsqueeze(-1)
        loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

    # Remove padding
    losses = losses[:, :, : self.config.max_action_dim]
    loss_dict["losses_after_rm_padding"] = losses.clone().mean().item()

    if reduction == "none":
        # Return per-sample losses (B,) by averaging over valid (time, action) entries
        if actions_is_pad is None:
            per_sample_loss = losses.mean(dim=(1, 2))
        else:
            num_valid = ((~actions_is_pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
            per_sample_loss = losses.sum(dim=(1, 2)) / num_valid
        loss_dict["loss"] = per_sample_loss.mean().item()
        return per_sample_loss, loss_dict
    else:
        # Default: return scalar mean loss over valid (time, action) entries
        if actions_is_pad is None:
            loss = losses.mean()
        else:
            num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
            loss = losses.sum() / num_valid
        loss_dict["loss"] = loss.item()
        return loss, loss_dict


def _forward_ast_sha256(function):
    node=ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node.name="forward"
    def canonical(node):
        if isinstance(node,ast.AST):
            return [type(node).__name__,[(k,canonical(v)) for k,v in ast.iter_fields(node) if k!="type_params"]]
        if isinstance(node,list):return [canonical(v) for v in node]
        return node
    return hashlib.sha256(json.dumps(canonical(node),separators=(",",":")).encode()).hexdigest()


def install_training_loss_semantics(policy_class=None):
    if policy_class is None:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        policy_class=SmolVLAPolicy
    if _forward_ast_sha256(training_forward)!=TRAINING_FORWARD_AST_SHA256:
        raise RuntimeError("Training loss compatibility source changed; installation refused")
    already=policy_class.forward is training_forward
    if not already:
        original=_forward_ast_sha256(policy_class.forward)
        if original!=IMAGE_FORWARD_AST_SHA256:
            raise RuntimeError(f"Unexpected image training loss {original}; installation refused")
        policy_class.forward=training_forward
    return {"type":"training_runtime_loss_semantics","image_lerobot":"0.4.4",
            "training_lerobot":"0.6.1","original_forward_ast_sha256":IMAGE_FORWARD_AST_SHA256,
            "training_forward_ast_sha256":TRAINING_FORWARD_AST_SHA256,
            "already_applied":already,"weights_modified":False,"inference_modified":False,
            "real_device_training_audit":"pending"}
