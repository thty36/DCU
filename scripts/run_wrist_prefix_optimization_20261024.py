"""Bounded sequential wrist optimization after the controlled full60 exits.

Never starts a second model on this machine. Screens are diagnostic, and only
an independently completed full60 can receive a total score.
"""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/reset_controlled_eval_20261024'
OUT=ROOT/'outputs/wrist_prefix_optimization_20261024'
PY=sys.executable


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    baseline=json.loads((BASE/'experiment.json').read_text())
    command=baseline['command']
    bound={str(path.relative_to(ROOT)):sha(path) for path in [
        ROOT/'scripts'/name for name in (
            'eval_libero_faults.py','eval_camera_specific_faults.py','camera_adapter_policy.py',
            'camera_specific_adapter_policy.py','camera_health_policy.py','dual_adapter_loading.py',
            'grasp_recovery.py','fault_results.py','adapter_selection_result.py',
            'audit_fault_visual_prefix.py','train_fault_lora.py','fault_training.py','lora_training_scope.py')]}
    state={'status':'waiting_for_controlled_baseline','started_at':datetime.now(timezone.utc).isoformat(),
        'dependency':str(BASE/'experiment.json'),'source_sha256':bound,'stages':[],
        'normal_target':20,'promotion':'none; every candidate needs independently complete full60 and normal20/20'}
    env={**os.environ,'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=OUT/'experiment.json.tmp'
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(OUT/'experiment.json')
    def verify_sources():
        for name,expected in bound.items():
            if sha(ROOT/name)!=expected:raise RuntimeError(f'Source changed during queue: {name}')
    def run(name,args):
        verify_sources()
        stage={'name':name,'command':args,'status':'running','started_at':datetime.now(timezone.utc).isoformat()}
        state['stages'].append(stage)
        state['status']=name
        with (OUT/f'{name}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            stage['launcher_pid']=proc.pid
            save()
            code=proc.wait()
        stage.update(status='complete' if code==0 else 'failed',exit_code=code)
        save()
        if code:raise RuntimeError(f'{name} failed; see its log')
        verify_sources()
    def eval_command(name,scenario,fault_path):
        args=list(command)
        args[1:3]=['-u',str(ROOT/'scripts/eval_camera_specific_faults.py')]
        for flag,value in (('--scenario',scenario),('--out',str(OUT/f'{name}.json')),
                           ('--record-dir',str(OUT/f'{name}_videos')),('--fault-adapter-path',str(fault_path))):
            args[args.index(flag)+1]=value
        return args
    def validate_screen(name,fault_path):
        data=json.loads((OUT/f'{name}.json').read_text())
        meta=data['metadata']
        assert data['complete'] is True and set(data['per_episode'])=={'image2'}
        assert data['score'] is None and meta['full_protocol'] is False
        for key,value in {'max_steps':500,'policy_seed':42,'suite':'libero_10','task_id':9,
                         'episodes_per_scenario':20,'environment_lifecycle':'fresh_native_per_episode',
                         'num_inference_steps':10,'n_action_steps':10}.items():assert meta[key]==value,key
        rows=data['episode_details']['image2']
        assert [r['init_state_id'] for r in rows]==list(range(20))
        assert [r['fault_mode'] for r in rows]==['zero']*10+['freeze']*10
        assert len(data['per_episode']['image2'])==20
        assert all(type(v) is bool for v in data['per_episode']['image2'])
        assert [r['success'] for r in rows]==data['per_episode']['image2']
        assert meta['adapter_selection']['type']=='camera_specific_health_adapter_selection'
        assert meta['adapter_selection']['fault_adapter_sha256']==sha(fault_path/'adapter_model.safetensors')
        assert meta['adapter_selection']['fault_inference_steps_by_observed_camera']=={
            'observation.images.camera1':1,'observation.images.camera2':10}
        assert all(r['native_environment_audit']['property_sampler_count']==3 for r in rows)
        assert all(r['native_environment_audit']['model_body_pos_sha256'] in state['baseline_fixture_hashes'] for r in rows)
        return {'successes':sum(data['per_episode']['image2']),'episodes':20,
                'black':sum(data['per_episode']['image2'][:10]),'freeze':sum(data['per_episode']['image2'][10:]),
                'report':str(OUT/f'{name}.json'),'scope':'wrist-only diagnostic; no total score'}
    save()
    try:
        while True:
            prior=json.loads((BASE/'experiment.json').read_text())
            if prior['status']=='complete':break
            if prior['status']=='failed':raise RuntimeError('Controlled baseline failed; queue cancelled')
            time.sleep(10)
        from fault_results import read_full_result
        state['controlled_baseline']=read_full_result(BASE/'zero_ns1_full60.json')
        state['baseline_fixture_hashes']=prior['fixture_model_hashes']
        old_fault=ROOT/'outputs/matched_fault_training_20261023/train/checkpoints/001500/pretrained_model'
        run('old_fault_wrist_ns10',eval_command('old_fault_wrist_ns10','image2',old_fault))
        state['old_fault_wrist_ns10']=validate_screen('old_fault_wrist_ns10',old_fault)
        save()
        run('visual_prefix_gpu_audit',[PY,'-u',str(ROOT/'scripts/audit_fault_visual_prefix.py'),
            '--out',str(OUT/'visual_prefix_gpu_audit')])
        audit=json.loads((OUT/'visual_prefix_gpu_audit/report.json').read_text())
        assert audit['status']=='gpu_load_forward_visual_prefix_backward_update_passed'
        state['visual_prefix_gpu_audit']=audit
        save()
        run('wrist_visual_prefix_train',[PY,'-u',str(ROOT/'scripts/train_fault_lora.py'),
            '--policy-path',str(ROOT/'outputs/fault_visual_prefix_initialization_20261023'),
            '--output-dir',str(OUT/'train'),'--steps','600','--save-freq','200',
            '--batch-size','16','--num-workers','1','--fault-probability','0.5',
            '--fault-camera','wrist','--trainable-scope','visual-prefix','--lora-r','64',
            '--learning-rate','0.00005','--decay-learning-rate','0.00001',
            '--n-action-steps','10','--num-inference-steps','1','--precision','bfloat16'])
        trained=OUT/'train/checkpoints/000600/pretrained_model'
        assert trained.is_dir()
        run('trained_wrist_ns10',eval_command('trained_wrist_ns10','image2',trained))
        state['trained_wrist_ns10']=validate_screen('trained_wrist_ns10',trained)
        gain=state['trained_wrist_ns10']['successes']>state['old_fault_wrist_ns10']['successes']
        state['wrist_training_screen_gain']=gain
        if gain:
            run('trained_camera_specific_full60',eval_command('trained_camera_specific_full60','all',trained))
            result=read_full_result(OUT/'trained_camera_specific_full60.json')
            state['full60_result']=result
            state['normal_target_met']=result['counts']['clean']==20
        state['status']='completed'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:save()


if __name__=='__main__':main()
