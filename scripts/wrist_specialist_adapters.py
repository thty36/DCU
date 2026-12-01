"""Isolated wrist-failure LoRA routing from observed image/state inputs only."""
import hashlib
from pathlib import Path
import torch
from camera_adapter_policy import CameraAdapterPolicy
from dual_adapter_loading import (
    load_fault_adapter as _load_original_fault,
    validate_adapter_pair, verify_loaded_adapter,
)


def load_wrist_specialist(policy, clean_path, fault_path, wrist_path):
    record = _load_original_fault(policy, clean_path, fault_path)
    contract = validate_adapter_pair(clean_path, wrist_path)
    # Loading another adapter must not change the existing inference RNG.
    devices = sorted({p.device.index for p in policy.parameters() if p.device.type == 'cuda'})
    with torch.random.fork_rng(devices=devices):
        policy.load_adapter(str(Path(wrist_path).resolve()), adapter_name='wrist', is_trainable=False)
    record['wrist_path'] = str(wrist_path)
    record['wrist_sha256'] = contract['fault_sha256']
    record['wrist_after_load'] = verify_loaded_adapter(policy, wrist_path, 'wrist')
    record['clean_after_wrist_load'] = verify_loaded_adapter(policy, clean_path, 'default')
    record['fault_after_wrist_load'] = verify_loaded_adapter(policy, fault_path, 'fault')
    policy.set_adapter('default')
    policy.requires_grad_(False)
    policy.eval()
    return record


class WristSpecialistPolicy(CameraAdapterPolicy):
    def __init__(self, *args, wrist_adapter='wrist', wrist_sha256=None, **kwargs):
        if kwargs.get('startup', 'clean') != 'clean':
            raise ValueError('The wrist specialist preserves clean startup')
        super().__init__(*args, **kwargs)
        if wrist_adapter in (self.clean_adapter, self.fault_adapter):
            raise ValueError('Wrist adapter must be separate from both preserved adapters')
        if set(self.health.cameras) != {'observation.images.camera1', 'observation.images.camera2'}:
            raise ValueError('Expected the verified main/wrist camera contract')
        self.wrist_adapter = wrist_adapter
        self.wrist_sha256 = wrist_sha256

    @property
    def configuration(self):
        base = super().configuration
        return {**base, 'type': 'independent_wrist_specialist', 'version': 1,
                'wrist_adapter': self.wrist_adapter, 'wrist_adapter_sha256': self.wrist_sha256,
                'routing': {'healthy': self.clean_adapter, 'main_bad': self.fault_adapter,
                            'wrist_only_bad': self.wrist_adapter, 'both_bad': self.fault_adapter},
                'base_implementation_sha256': base['implementation_sha256'],
                'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def select_action(self, batch):
        if self.active_adapter is None:
            raise RuntimeError('Reset the policy before starting an episode')
        bad = self.health.update(batch)
        if bad and self.active_adapter == self.clean_adapter:
            event = {'control_step': self.health.observations - 1, 'observed_bad_cameras': dict(bad)}
            selected = (self.wrist_adapter if set(bad) == {'observation.images.camera2'}
                        else self.fault_adapter)
            self.classification = 'fault'
            self.decision_event = event
            # Parent retains original schedules, frozen weights, and queue flush.
            self._switch(selected, event)
        if self.active_adapter in (self.fault_adapter, self.wrist_adapter) and self.fault_input_mode == 'zero' and bad:
            transformed = dict(batch)
            for key in bad:
                transformed[key] = torch.zeros_like(batch[key])
                self.transformed_steps[key] = self.transformed_steps.get(key, 0) + 1
            return self.policy.select_action(transformed)
        return self.policy.select_action(batch)
