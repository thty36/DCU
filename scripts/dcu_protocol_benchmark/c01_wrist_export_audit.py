"""Deterministic FP32 forward comparison for a packed wrist expert."""
from contextlib import contextmanager

from peft import PeftModel
import torch

from c01_wrist_expert_lora import action_difference


@contextmanager
def cpu_audit_runtime():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)


@torch.inference_mode()
def fixed_cpu_actions(policy,probes,adapters):
    policy.base_model.set_adapter(adapters)
    policy.eval()
    outputs = []
    for index,(steps,batch) in enumerate(probes):
        batch = {name:(value.detach().cpu() if isinstance(value,torch.Tensor) else value) for name,value in batch.items()}
        policy.config.num_steps = steps
        shape = (batch['observation.state'].shape[0],policy.config.chunk_size,policy.config.max_action_dim)
        noise = torch.randn(shape,generator=torch.Generator().manual_seed(20261+index),dtype=torch.float32)
        policy.reset()
        action = policy.predict_action_chunk(batch,noise=noise).detach().float()
        if not torch.isfinite(action).all().item():
            raise RuntimeError('Non-finite action in the deterministic export comparison')
        outputs.append(action)
    return outputs


def compare_export_cpu(engine,tools,parent,residual,export,probes,include_parent=False):
    with cpu_audit_runtime():
        cfg = engine.load_image_compatible_config(parent)
        cfg.pretrained_path = str(parent)
        cfg.device = 'cpu'
        base = tools.SmolVLAPolicy.from_pretrained(str(tools.BASE),config=cfg,local_files_only=True,strict=True)
        policy = PeftModel.from_pretrained(base,str(parent),is_trainable=False).cpu().float()
        policy.load_adapter(str(residual),adapter_name='audit_residual',is_trainable=False)
        policy.load_adapter(str(export),adapter_name='audit_export',is_trainable=False)
        loaded = engine.verify_loaded_adapter(policy,export,'audit_export')
        stacked = fixed_cpu_actions(policy,probes,['default','audit_residual'])
        merged = fixed_cpu_actions(policy,probes,'audit_export')
        result = {'device':'cpu','dtype':'float32','fixed_noise':True,'probes':len(probes),
                  'loaded':loaded,'stacked_vs_merged':action_difference(stacked,merged)}
        if include_parent:
            parent_actions = fixed_cpu_actions(policy,probes,'default')
            result['parent_repeatability'] = action_difference(parent_actions,fixed_cpu_actions(policy,probes,'default'))
            result['action_drift_vs_parent'] = action_difference(parent_actions,stacked)
        if result['stacked_vs_merged']['max_abs'] >= 1e-4:
            raise RuntimeError(f'Deterministic stacked/exported action chunks diverged: {result}')
    return result
