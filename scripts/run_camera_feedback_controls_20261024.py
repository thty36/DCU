"""Test whether observing the remaining healthy camera twice as often helps."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'outputs/normal_and_wrist_controls_20261024/experiment.json'
OUT=ROOT/'outputs/camera_feedback_controls_20261024'


def main():
    OUT.mkdir(exist_ok=False)
    names=('eval_libero_faults.py','camera_adapter_policy.py','camera_health_policy.py',
           'dual_adapter_loading.py','grasp_recovery.py')
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    sources={name:sha(ROOT/'scripts'/name) for name in names}
    state={'status':'waiting_for_prior_controls','dependency':str(PREVIOUS),
        'started_at':datetime.now(timezone.utc).isoformat(),'source_sha256':sources,'stages':[],
        'scope':'Two independent camera20 controls; no combined total score or automatic promotion'}
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=OUT/'experiment.json.tmp'
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(OUT/'experiment.json')
    save()
    try:
        while True:
            previous=json.loads(PREVIOUS.read_text())
            if previous['status']=='completed':break
            if previous['status']=='failed':raise RuntimeError('Previous model queue failed; inspect before starting')
            time.sleep(10)
        baseline=json.loads((ROOT/'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json').read_text())
        fixture={r['native_environment_audit']['model_body_pos_sha256']
                 for rows in baseline['episode_details'].values() for r in rows}
        assert len(fixture)==1
        env={**os.environ,'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
        for scenario in ('image','image2'):
            name=f'{scenario}_old_head_ns1_fault_nas5'
            assert all(sha(ROOT/'scripts'/key)==value for key,value in sources.items())
            command=[sys.executable,'-u',str(ROOT/'scripts/eval_libero_faults.py'),
                '--policy.path',str(ROOT/'exports/clean80_20261022'),
                '--fault-adapter-path',str(ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'),
                '--num-inference-steps','10','--n-action-steps','10',
                '--fault-num-inference-steps','1','--fault-n-action-steps','5','--fault-input-mode','zero',
                '--empty-grasp-recovery','--fresh-env-per-episode',
                '--scenario',scenario,'--episodes','20','--max-steps','500','--seed','42',
                '--out',str(OUT/f'{name}.json'),'--record-dir',str(OUT/f'{name}_videos')]
            stage={'name':name,'status':'running','command':command}
            state['stages'].append(stage)
            state['status']=name
            with (OUT/f'{name}.log').open('w',encoding='utf-8') as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                stage['launcher_pid']=proc.pid
                save()
                code=proc.wait()
            stage.update(status='complete' if code==0 else 'failed',exit_code=code)
            save()
            if code:raise RuntimeError(f'Failed {name}')
            assert all(sha(ROOT/'scripts'/key)==value for key,value in sources.items())
            d=json.loads((OUT/f'{name}.json').read_text())
            assert d['complete'] is True and d['score'] is None and d['metadata']['full_protocol'] is False
            assert set(d['per_episode'])=={scenario}
            rows=d['episode_details'][scenario]
            assert [r['init_state_id'] for r in rows]==list(range(20))
            assert [r['fault_mode'] for r in rows]==['zero']*10+['freeze']*10
            assert [r['success'] for r in rows]==d['per_episode'][scenario]
            assert all(r['native_environment_audit']['property_sampler_count']==3 and
                       r['native_environment_audit']['model_body_pos_sha256'] in fixture for r in rows)
            selection=d['metadata']['adapter_selection']
            assert selection['fault_action_steps']==5 and selection['fault_inference_steps']==1
            assert d['metadata']['adapter_sha256']==baseline['metadata']['adapter_sha256']
            assert selection['fault_adapter_sha256']==baseline['metadata']['adapter_selection']['fault_adapter_sha256']
            outcomes=d['per_episode'][scenario]
            old=baseline['per_episode'][scenario]
            state.setdefault('results',{})[scenario]={'successes':sum(outcomes),'episodes':20,
                'black':sum(outcomes[:10]),'freeze':sum(outcomes[10:]),
                'baseline_successes':sum(old),
                'gained_initial_states':[i for i,(a,b) in enumerate(zip(old,outcomes)) if b and not a],
                'lost_initial_states':[i for i,(a,b) in enumerate(zip(old,outcomes)) if a and not b]}
            save()
        state['status']='completed'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:save()


if __name__=='__main__':main()
