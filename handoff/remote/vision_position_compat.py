"""Use the locally trained Transformers5.5.4 visual position mapping on image4.57.6.

Forward method adapted verbatim (AST formatting only) from the installed
Transformers SmolVLMVisionEmbeddings.forward, Apache-2.0. No weights or installed
packages are changed; the compatibility override applies to this process only.
"""
import ast
import hashlib
import inspect
import json
import textwrap
import torch

def training_vision_forward(self, pixel_values: torch.FloatTensor, patch_attention_mask: torch.BoolTensor) -> torch.Tensor:
    batch_size, _, max_im_h, max_im_w = pixel_values.shape
    patch_embeds = self.patch_embedding(pixel_values)
    embeddings = patch_embeds.flatten(2).transpose(1, 2)
    max_nb_patches_h, max_nb_patches_w = (max_im_h // self.patch_size, max_im_w // self.patch_size)
    boundaries = torch.arange(1 / self.num_patches_per_side, 1.0, 1 / self.num_patches_per_side, device=pixel_values.device)
    position_ids = torch.full(size=(batch_size, max_nb_patches_h * max_nb_patches_w), fill_value=0, device=pixel_values.device)
    nb_patches_h = patch_attention_mask[:, :, 0].sum(dim=1)
    nb_patches_w = patch_attention_mask[:, 0, :].sum(dim=1)
    step_h = 1.0 / nb_patches_h
    step_w = 1.0 / nb_patches_w
    max_patches_h = patch_attention_mask.size(1)
    max_patches_w = patch_attention_mask.size(2)
    h_indices = torch.arange(max_patches_h, device=position_ids.device, dtype=torch.float32)
    w_indices = torch.arange(max_patches_w, device=position_ids.device, dtype=torch.float32)
    fractional_coords_h = h_indices[None, :] * step_h[:, None]
    fractional_coords_w = w_indices[None, :] * step_w[:, None]
    fractional_coords_h = torch.clamp(fractional_coords_h, max=1.0 - 1e-06)
    fractional_coords_w = torch.clamp(fractional_coords_w, max=1.0 - 1e-06)
    fractional_coords_h = fractional_coords_h.to(pixel_values.dtype)
    fractional_coords_w = fractional_coords_w.to(pixel_values.dtype)
    bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
    bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
    pos_ids = bucket_coords_h[:, :, None] * self.num_patches_per_side + bucket_coords_w[:, None, :]
    pos_ids = pos_ids.reshape(batch_size, -1)
    position_ids[patch_attention_mask.view(batch_size, -1)] = pos_ids[patch_attention_mask.view(batch_size, -1)]
    embeddings = embeddings + self.position_embedding(position_ids)
    return embeddings

def install_training_vision_positions():
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionEmbeddings
    original = ast.parse(textwrap.dedent(inspect.getsource(SmolVLMVisionEmbeddings.forward))).body[0]
    def canonical(node):
        if isinstance(node, ast.AST):
            return [type(node).__name__, [(k, canonical(v)) for k,v in ast.iter_fields(node) if k != "type_params"]]
        if isinstance(node, list):
            return [canonical(v) for v in node]
        return node
    digest = hashlib.sha256(json.dumps(canonical(original), separators=(",", ":")).encode()).hexdigest()
    if digest != "ad58e1587885be4209ebedf30fde7f36c9ee7e2ad9ec9085adf861e57ba94159":
        raise RuntimeError(f"Unexpected image vision mapping {digest}; compatibility override refused")
    SmolVLMVisionEmbeddings.forward = training_vision_forward
    return {"type":"training_runtime_vision_positions", "training_transformers":"5.5.4", "image_transformers":"4.57.6", "original_forward_ast_sha256":digest, "weights_modified":False}
