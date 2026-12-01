"""Check downloaded device audits and compare native initial observations on CPU."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/dcu_remote_validation_20261024'
SNAPSHOT=OUT/'progress_1440'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    queue=json.loads((SNAPSHOT/'remote_semantics_queue_20261024.json').read_text())
    audit=json.loads((SNAPSHOT/'adapter_audit_training_semantics_20261024__report.json').read_text())
    assert queue['status']=='completed'
    assert all(s['status']=='complete' and s['returncode']==0 for s in queue['stages'])
    assert audit['status']=='load_forward_backward_optimizer_passed'
    assert audit['device']=='BW' and audit['hip']=='6.3.26093'
    assert audit['checkpoint_files_modified'] is False
    assert audit['source_sha256']==sha(ROOT/'handoff/remote/audit_adapters_training_semantics_20261024.py')
    weights={'clean':ROOT/'exports/clean80_20261022',
             'fault':ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'}
    for row in audit['adapters']:
        assert row['status']=='passed' and row['adapter_load_max_error']==0
        assert row['base_checkpoint_strict'] is True
        assert row['adapter_sha256']==sha(weights[row['name']]/'adapter_model.safetensors')
        assert all(p['finite'] and p['shape']==[1,10,7] for p in row['predictions'])
        training=row['training_smoke']
        assert training['finite_gradient_tensors']==row['adapter_tensor_count']
        assert training['optimizer_step_performed'] and training['scratch_update_only']
        assert training['checkpoint_file_unchanged'] and training['max_parameter_change']>0
    assert audit['training_loss_compatibility']['inference_modified'] is False
    assert audit['training_loss_compatibility']['weights_modified'] is False
    assert queue['reset_diagnostics']['fresh_all_arrays_bit_exact'] is True
    assert queue['reset_diagnostics']['fresh_counts']==[3,3,3]
    local=ROOT/'outputs/reset_fresh_environment_20261024/initial_0.npz'
    remote=SNAPSHOT/'reset_fresh_probe_20261024__initial_0.npz'
    comparisons={}
    with np.load(local) as left,np.load(remote) as right:
        assert set(left.files)==set(right.files)
        for key in left.files:
            a,b=left[key],right[key]
            assert a.shape==b.shape,key
            delta=np.abs(a.astype(np.float64)-b.astype(np.float64))
            comparisons[key]={'shape':list(a.shape),'bit_exact':bool(np.array_equal(a,b)),
                'max_abs_difference':float(delta.max()) if delta.size else 0,
                'mean_abs_difference':float(delta.mean()) if delta.size else 0,
                'different_elements':int(np.count_nonzero(delta))}
    result={'status':'real_DCU_training_audit_verified_and_initial_arrays_compared',
        'device_audit_sha256':sha(SNAPSHOT/'adapter_audit_training_semantics_20261024__report.json'),
        'adapters':[{'name':r['name'],'tensors':r['adapter_tensor_count'],
            'finite_gradients':r['training_smoke']['finite_gradient_tensors'],
            'loss':r['training_smoke']['loss']} for r in audit['adapters']],
        'checkpoint_files_modified':False,'formal_training_performed':False,
        'scope':'Disposable BF16 backward/optimizer capability audit; not a fine-tuning result or task success rate.',
        'native_initial_arrays':{'local_npz':str(local),'remote_npz':str(remote),
            'local_sha256':sha(local),'remote_sha256':sha(remote),'comparisons':comparisons},
        'comparison_limit':'Same task9 initial0 and native fresh seed42. Pixel differences do not isolate one software or hardware cause.'}
    path=OUT/'validated_training_and_initial_arrays.json'
    with path.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':result['status'],'adapters':result['adapters'],
        'nonexact_arrays':{k:v for k,v in comparisons.items() if not v['bit_exact']}},indent=2))


if __name__=='__main__':main()
