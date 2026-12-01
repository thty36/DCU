"""Choose fault integration steps from observed camera health only.

This is an unpromoted candidate. It never receives the evaluator's camera key,
fault label, scenario, initial state, task goal, or success flag.
"""
import hashlib
from pathlib import Path

from camera_adapter_policy import CameraAdapterPolicy


class CameraSpecificAdapterPolicy(CameraAdapterPolicy):
    def __init__(self,*args,fault_steps_by_camera=None,**kwargs):
        if kwargs.get('startup','clean')!='clean':
            raise ValueError('Per-camera integration currently requires clean startup')
        super().__init__(*args,**kwargs)
        mapping=({'observation.images.camera1':1,'observation.images.camera2':10}
                 if fault_steps_by_camera is None else dict(fault_steps_by_camera))
        if set(mapping)!=set(self.health.cameras):
            raise ValueError('A schedule is required for each observed camera')
        if any(type(value) is not int or not 1<=value<=100 for value in mapping.values()):
            raise ValueError('Per-camera integration steps must be integers1..100')
        self.fault_steps_by_camera=mapping

    @property
    def configuration(self):
        base=super().configuration
        return {**base,'type':'camera_specific_health_adapter_selection','version':3,
                'fault_inference_steps_by_observed_camera':dict(self.fault_steps_by_camera),
                'multiple_bad_cameras':'maximum configured integration steps',
                'base_implementation_sha256':base['implementation_sha256'],
                'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def _switch(self,adapter,event):
        if adapter==self.clean_adapter:return super()._switch(adapter,event)
        bad=event['observed_bad_cameras']
        if not bad:raise RuntimeError('A fault schedule requires observed bad-camera evidence')
        selected=max(self.fault_steps_by_camera[key] for key in bad)
        fallback=self.fault_steps
        # Parent sets the schedule before flushing cached actions. The saved
        # configuration keeps the fallback and the complete observed-view map.
        self.fault_steps=selected
        try:
            super()._switch(adapter,{**event,'selected_fault_inference_steps':selected,
                'schedule_source':'observed bad-camera keys'})
        finally:self.fault_steps=fallback
