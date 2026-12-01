"""Serial diagnostic controls after the in-flight wrist full60 has exited."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
DEPENDENCY=ROOT/'outputs/wrist_prefix_optimization_20261024/experiment.json'
OUT=ROOT/'outputs/normal_and_wrist_controls_20261024'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    names=('eval_libero_faults.py','screen_clean_perfection.py','camera_adapter_policy.py',
           'camera_health_policy.py','dual_adapter_loading.py','grasp_recovery.py',
           'action_sampling_policy.py','gripper_hysteresis.py','grasp_phase_feedback.py')
    sources={name:sha(ROOT/'scripts'/name) for name in names}
    state={'status':'waiting_for_prior_full60','dependency':str(DEPENDENCY),
        'started_at':datetime.now(timezone.utc).isoformat(),'source_sha256':sources,'stages':[],
        'promotion':'none; rejected prefixes are not rates or complete scores; a new full60 is required'}
    env={**os.environ,'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=OUT/'experiment.json.tmp'
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(OUT/'experiment.json')
    def run(name,command):
        assert all(sha(ROOT/'scripts'/key)==value for key,value in sources.items())
        stage={'name':name,'status':'running','command':command,
               'started_at':datetime.now(timezone.utc).isoformat()}
        state['stages'].append(stage)
        state['status']=name
        with (OUT/f'{name}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            stage['launcher_pid']=proc.pid
            save()
            code=proc.wait()
        stage.update(status='complete' if code==0 else 'failed',exit_code=code)
        save()
        if code:raise RuntimeError(f'Failed stage {name}')
        assert all(sha(ROOT/'scripts'/key)==value for key,value in sources.items())
    def command(name,entry,scenario,ns,nas,extra=()):
        return [sys.executable,'-u',str(ROOT/'scripts'/entry),
            '--policy.path',str(ROOT/'exports/clean80_20261022'),
            '--scenario',scenario,'--episodes','20','--max-steps','500','--seed','42',
            '--fresh-env-per-episode','--empty-grasp-recovery',
            '--num-inference-steps',str(ns),'--n-action-steps',str(nas),
            '--out',str(OUT/f'{name}.json'),'--record-dir',str(OUT/f'{name}_videos'),*extra]
    save()
    try:
        while True:
            prior=json.loads(DEPENDENCY.read_text())
            if prior['status']=='completed':break
            if prior['status']=='failed':raise RuntimeError('Prior full60 failed; inspect before starting another model')
            time.sleep(10)
        # Test the newly trained head at the same integration setting as the
        # best controlled old wrist result (10/20), not only at NS10.
        trained=ROOT/'outputs/wrist_prefix_optimization_20261024/train/checkpoints/000600/pretrained_model'
        name='trained_wrist_ns1'
        run(name,command(name,'eval_libero_faults.py','image2',10,10,
            ['--fault-adapter-path',str(trained),'--fault-num-inference-steps','1',
             '--fault-n-action-steps','10','--fault-input-mode','zero']))
        data=json.loads((OUT/f'{name}.json').read_text())
        assert data['complete'] is True and data['score'] is None
        assert set(data['per_episode'])=={'image2'}
        rows=data['episode_details']['image2']
        assert [r['init_state_id'] for r in rows]==list(range(20))
        assert [r['fault_mode'] for r in rows]==['zero']*10+['freeze']*10
        assert [r['success'] for r in rows]==data['per_episode']['image2']
        assert all(r['native_environment_audit']['property_sampler_count']==3 for r in rows)
        state['trained_wrist_ns1']={'successes':sum(data['per_episode']['image2']),
            'black':sum(data['per_episode']['image2'][:10]),'freeze':sum(data['per_episode']['image2'][10:]),
            'episodes':20,'controlled_old_ns1_successes':10,'adapter_sha256':sha(trained/'adapter_model.safetensors')}
        save()
        variants=[('normal_ns10_nas5',10,5,()),('normal_ns20_nas10',20,10,()),
                  ('normal_ns10_nas10_mean4',10,10,('--action-sampling','mean','--action-samples','4'))]
        for name,ns,nas,extra in variants:
            run(name,command(name,'screen_clean_perfection.py','clean',ns,nas,extra))
            screen=json.loads((OUT/f'{name}.screen.json').read_text())
            state.setdefault('normal_screens',{})[name]=screen
            save()
            if screen['normal20_target_met']:
                state['normal_target_candidate']=name
                break
        state['status']='completed'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:save()


if __name__=='__main__':main()
