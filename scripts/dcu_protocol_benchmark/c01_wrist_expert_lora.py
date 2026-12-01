"""Build and audit the per-layer sum of a frozen wrist LoRA and its residual."""
import re

import torch


LORA_A = '.lora_A.weight'
LORA_B = '.lora_B.weight'
PEFT_PREFIX = 'base_model.model.'
ACTION_TARGETS = (
    r'model\.vlm_with_expert\.lm_expert\..*\.(?:q|k|v|o)_proj'
    r'|model\.(?:action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out)'
)


def target_name(key):
    if not key.startswith(PEFT_PREFIX):
        raise ValueError(f'Unexpected PEFT factor name {key}')
    return key[len(PEFT_PREFIX):].removesuffix(LORA_A)


def factor_pairs(weights, config):
    if (config['peft_type'] != 'LORA' or config.get('bias', 'none') != 'none'
            or any(config.get(name) for name in ('rank_pattern', 'alpha_pattern', 'fan_in_fan_out',
                                                'use_dora', 'use_rslora', 'lora_bias', 'modules_to_save'))):
        raise ValueError('Expected standard LoRA with uniform rank and alpha within the source')
    keys = sorted(key for key in weights if key.endswith(LORA_A))
    pairs = {key: key.removesuffix(LORA_A) + LORA_B for key in keys}
    if not keys or set(weights) != set(keys) | set(pairs.values()):
        raise ValueError('Source LoRA must contain only matched linear A and B factors')
    for a, b in pairs.items():
        if (weights[a].ndim != 2 or weights[b].ndim != 2
                or weights[a].shape[0] != weights[b].shape[1] or weights[a].shape[0] != config['r']
                or not weights[a].is_floating_point() or not weights[b].is_floating_point()):
            raise ValueError(f'Unexpected source factor dimensions for {a}')
    return pairs


def pack_wrist_delta(parent, parent_config, residual, residual_config):
    parent_pairs = factor_pairs(parent, parent_config)
    residual_pairs = factor_pairs(residual, residual_config)
    if not set(residual_pairs) <= set(parent_pairs):
        raise ValueError('Residual target layers must be a subset of the validated parent wrist head')
    parent_scale = parent_config['lora_alpha'] / parent_config['r']
    residual_scale = residual_config['lora_alpha'] / residual_config['r']
    ranks = {}
    result = {}
    for a, b in parent_pairs.items():
        p_a, p_b = parent[a], parent[b] * parent_scale
        if a in residual_pairs:
            module = target_name(a)
            if not re.fullmatch(ACTION_TARGETS, module):
                raise ValueError(f'Residual may only update the Action Expert: {module}')
            expected_a, expected_b = residual[a], residual[b]
            if p_a.shape[1] != expected_a.shape[1] or p_b.shape[0] != expected_b.shape[0]:
                raise ValueError(f'Incompatible linear adapter dimensions for {module}')
            p_a = torch.cat((p_a, expected_a.to(p_a.dtype)), dim=0)
            p_b = torch.cat((p_b, expected_b.to(p_b.dtype) * residual_scale), dim=1)
            ranks[module] = p_a.shape[0]
        result[a], result[b] = p_a.contiguous(), p_b.contiguous()
    config = {**parent_config, 'lora_alpha': parent_config['r'], 'rank_pattern': ranks, 'alpha_pattern': ranks.copy()}
    return result, config


def relative_residual_norm(layer, parent='default', residual='wrist_expert_rank8'):
    """Measure the learned delta relative to the effective parent linear weight."""
    a = layer.lora_A[residual].weight.detach().to(dtype=torch.float64, device='cpu')
    b = layer.lora_B[residual].weight.detach().to(dtype=torch.float64, device='cpu')
    base = layer.get_base_layer().weight.detach().to(dtype=torch.float64, device='cpu')
    parent_a = layer.lora_A[parent].weight.detach().to(dtype=torch.float64, device='cpu')
    parent_b = layer.lora_B[parent].weight.detach().to(dtype=torch.float64, device='cpu')
    effective = base + (parent_b @ parent_a) * layer.scaling[parent]
    return float(torch.linalg.vector_norm((b @ a)*layer.scaling[residual]) / torch.linalg.vector_norm(effective))


@torch.no_grad()
def action_probes(policy, probes, adapters):
    policy.eval()
    policy.base_model.set_adapter(adapters)
    outputs = []
    config = policy.config
    previous_steps = config.num_steps
    devices = list(range(torch.cuda.device_count()))
    try:
        for index, (steps, batch) in enumerate(probes):
            config.num_steps = steps
            for seed in (20261+index, 24261+index):
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    policy.reset()
                    output = policy.predict_action_chunk(batch.copy()).detach().float().cpu()
                if not torch.isfinite(output).all().item():
                    raise RuntimeError('Non-finite fixed-input action chunk')
                outputs.append(output)
    finally:
        config.num_steps = previous_steps
    return outputs


def action_difference(before, after):
    delta = torch.cat([(a-b).abs().flatten() for a,b in zip(before,after,strict=True)])
    return {'max_abs':float(delta.max()),'rms':float(delta.square().mean().sqrt()),
            'p95_abs':float(torch.quantile(delta,.95))}
