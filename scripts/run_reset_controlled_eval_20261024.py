"""One model at a time: evaluate the existing zero/NS1 router on fresh native environments."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/reset_controlled_eval_20261024'
OUT.mkdir(exist_ok=False)
report_path=OUT/'zero_ns1_full60.json'
command=[sys.executable,'-u',str(ROOT/'scripts/eval_libero_faults.py'),
    '--policy.path',str(ROOT/'exports/clean80_20261022'),
    '--fault-adapter-path',str(ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'),
    '--num-inference-steps','10','--n-action-steps','10',
    '--fault-num-inference-steps','1','--fault-n-action-steps','10',
    '--fault-input-mode','zero','--empty-grasp-recovery','--fresh-env-per-episode',
    '--scenario','all','--episodes','20','--max-steps','500','--seed','42',
    '--out',str(report_path),'--record-dir',str(OUT/'videos')]
sources=['eval_libero_faults.py','camera_adapter_policy.py','camera_health_policy.py',
         'dual_adapter_loading.py','grasp_recovery.py','gripper_hysteresis.py',
         'adapter_selection_result.py','fault_results.py']
hashes={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in sources}
state={'status':'starting','started_at':datetime.now(timezone.utc).isoformat(),
       'command':command,'source_sha256':hashes,'environment_lifecycle':'fresh_native_per_episode',
       'purpose':'Controlled baseline with existing weights and native per-episode recreation; historical shared-reset scores are not comparable.'}
def save():
    tmp=OUT/'experiment.json.tmp'
    tmp.write_text(json.dumps(state,indent=2),encoding='utf-8')
    tmp.replace(OUT/'experiment.json')
save()
try:
    env={**os.environ,'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    with (OUT/'evaluation.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(status='running',model_pid=process.pid)
        save()
        code=process.wait()
    state['exit_code']=code
    if code:raise RuntimeError(f'Evaluation failed with exit code {code}; inspect evaluation.log')
    for name,expected in hashes.items():
        if hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Source changed during evaluation: {name}')
    from fault_results import read_full_result
    result=read_full_result(report_path)
    data=json.loads(report_path.read_text(encoding='utf-8'))
    assert all(row['native_environment_audit']['property_sampler_count']==3
               for rows in data['episode_details'].values() for row in rows)
    fixture_hashes={row['native_environment_audit']['model_body_pos_sha256']
                    for rows in data['episode_details'].values() for row in rows}
    if len(fixture_hashes)!=1:raise RuntimeError('Fixture model positions differ across episodes')
    state.update(status='complete',result=result,fixture_model_hashes=list(fixture_hashes),
                 normal_target_met=result['counts']['clean']==20)
except BaseException as exc:
    state.update(status='failed',error=repr(exc))
    raise
finally:
    state['updated_at']=datetime.now(timezone.utc).isoformat()
    save()
