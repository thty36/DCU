"""CPU inspection, paired rollout checks and final archival for this continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

HOME=Path('/public/home/xdzs2026_b0154')
ROOT=HOME/'smolvla_start/document_runs/dual_continue_20261025_04'
PREVIOUS=ROOT.with_name('dual_continue_20261025_03')

def read(path): return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def write(name,data): (ROOT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def arrays(path):
    from safetensors import safe_open
    with safe_open(path,framework='numpy') as f:return {k:f.get_tensor(k) for k in f.keys()}

def checkpoint_validation(state):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    source=PREVIOUS/'new_training/step10000/checkpoints/010000'
    original=arrays(source/'pretrained_model/adapter_model.safetensors')
    native=[]
    for target in (11000,12000,13000,14000,15000):
        audit=read(ROOT/f'audits/native_{target-1000}_{target}/resume_audit.json')
        assert audit['training_completed'] and audit['updates_completed']==1000
        assert audit['optimizer_state_tensors_verified']==222 and audit['rng_state_tensors_verified']==8
        for step in (target-500,target):
            d=ROOT/f'new_training/step{target}/checkpoints/{step:06d}'
            model=arrays(d/'pretrained_model/adapter_model.safetensors')
            assert set(model)==set(original) and len(model)==74
            assert all(np.isfinite(v).all() for v in model.values())
            changed=sum(not np.array_equal(v,original[k]) for k,v in model.items());assert changed>0
            opt=arrays(d/'training_state/optimizer_state.safetensors')
            counters=[int(v.item()) for k,v in opt.items() if k.endswith('/step')]
            assert len(counters)==74 and set(counters)=={step}
            assert all(np.isfinite(v).all() for v in opt.values())
            sched=read(d/'training_state/scheduler_state.json')
            assert sched['last_epoch']==step and sched['_last_lr']==[1e-5]
            assert read(d/'training_state/training_step.json')=={'step':step}
            cfg=read(d/'pretrained_model/train_config.json')
            assert cfg['batch_size']==8 and len(cfg['dataset']['episodes'])==34
            for name in ('policy_preprocessor_step_5_normalizer_processor.safetensors','policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
                assert sha(d/'pretrained_model'/name)==sha(source/'pretrained_model'/name)
            native.append({'step':step,'model_tensors':74,'changed_tensors_from10000':changed,'optimizer_counters':74,'sha256':sha(d/'pretrained_model/adapter_model.safetensors')})
    original_old=arrays(PREVIOUS/'old_training/checkpoints/000900/pretrained_model/adapter_model.safetensors')
    old=[]
    for step in (1000,1100,1200,1300,1400,1500):
        d=ROOT/f'old_training/checkpoints/{step:06d}'
        model=arrays(d/'pretrained_model/adapter_model.safetensors')
        assert len(model)==234 and set(model)==set(original_old)
        assert all(np.isfinite(v).all() for v in model.values())
        saved=torch.load(d/'training_state.pt',map_location='cpu',weights_only=True)
        counters=[int(v['step'].item()) for v in saved['optimizer']['state'].values()]
        assert saved['step']==step and len(counters)==234 and set(counters)=={step}
        assert len(set(saved['trainable_parameter_names']))==234
        assert sum(saved['augmentation_counts'].values())==step*8
        assert all(torch.isfinite(t).all() for v in saved['optimizer']['state'].values() for t in v.values() if torch.is_tensor(t))
        assert all(g['lr']==1e-6 for g in saved['optimizer']['param_groups'])
        changed=sum(not np.array_equal(v,original_old[k]) for k,v in model.items());assert changed>0
        old.append({'step':step,'model_tensors':234,'changed_tensors_from900':changed,'optimizer_counters':234,'sha256':sha(d/'pretrained_model/adapter_model.safetensors')})
    result={'status':'passed','cpu_only':True,'native':native,'old':old,'protected_sources_verified':True}
    write('independent_final_checkpoint_audit.json',result)
    return result

def summarize(state):
    comparisons=state['new_comparison'];paired_new=[]
    for a,b in zip(comparisons['source10000'],comparisons['candidate15000'],strict=True):
        assert a['initial_state_id']==b['initial_state_id']
        assert a['environment']==b['environment'],'Native comparison reset states differ'
        paired_new.append({'initial_state_id':a['initial_state_id'],'source_success':a['success'],'candidate_success':b['success'],'initial_physics_and_cameras_identical':True})
    old_a=read(Path(state['old_source900_pilot']['report']));old_b=read(Path(state['old_candidate1500_pilot']['report']))
    for d in (old_a,old_b):
        assert d['complete'] and d['metadata']['init_state_ids']==[1,11]
        audit=d['metadata']['adapter_selection']['load_audit']
        assert audit['clean_before_load']['tensors_verified']==74 and audit['fault_after_load']['tensors_verified']==234
        assert audit['fault_after_load']['max_error']==0
    old_pairs=[]
    for scenario in ('clean','image','image2'):
        assert len(old_a['per_episode'][scenario])==len(old_b['per_episode'][scenario])==2
        for a,b in zip(old_a['episode_details'][scenario],old_b['episode_details'][scenario],strict=True):
            assert a['init_state_id']==b['init_state_id'] and a['fault_mode']==b['fault_mode']
            assert a['native_environment_audit']==b['native_environment_audit'],'Legacy comparison reset states differ'
            old_pairs.append({'scenario':scenario,'initial_state_id':a['init_state_id'],'source_success':a['success'],'candidate_success':b['success'],'initial_physics_and_cameras_identical':True})
    old_counts={name:{s:sum(v) for s,v in d['per_episode'].items()} for name,d in [(f"source{state['old_initial_step']}",old_a),(f"candidate{state['old_target_step']}",old_b)]}
    native_counts={k:sum(x['success'] for x in rows) for k,rows in comparisons.items()}
    result={'training_completed':True,'native':{'source_step':10000,'target_step':15000,'successes':native_counts,'episodes_each':2,'initial_states':[6,7],'paired_cases':paired_new,
        'screens':[{'initial_state_id':x['initial_state_id'],'source':x['source'],'success':x['success']} for x in state['native_screens']],
        'checkpoint':state['new_candidates'][-1]['checkpoint'],'phase_sample_slots':40000,'cumulative_sample_slots_from_original_run':74000},
        'old':{'source_step':900,'target_step':1500,'successes':old_counts,'episodes_each_scenario':2,'initial_states':[1,11],'paired_cases':old_pairs,'checkpoint':state['old_candidate'],'phase_sample_slots':4800},
        'concurrent_training_observed':state['concurrent_training_observed'],'protected_sources_verified':True,'automatic_promotion':False,
        'limits':['Small fixed-state comparisons are not the full60-episode competition evaluation.','Normal scenarios use the same clean head; normal outcome changes cannot be attributed to fault-head training.','Matching initial state hashes does not establish bitwise reproducibility of the complete rollout.','Native continuation recreates its data iterator at each1000-step boundary.']}
    write('experiment_summary.json',result)
    return result

def media_validation():
    records=[]
    videos=sorted(ROOT.glob('evaluations/**/*.mp4'));assert len(videos)==19,len(videos)
    for p in videos:
        r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames,r_frame_rate:format=duration','-of','json',str(p)],capture_output=True,text=True,timeout=30)
        assert r.returncode==0,r.stderr
        info=json.loads(r.stdout);assert float(info['format']['duration'])>0 and info['streams'][0]['width']>0
        r=subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(p),'-f','null','-'],capture_output=True,text=True,timeout=60)
        assert r.returncode==0,(str(p),r.stderr)
        records.append({'path':str(p),'relative':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p),'probe':info,'full_decode':'passed'})
    result={'status':'passed','videos':records,'count':len(records)};write('artifact_validation.json',result);return result

def bundle():
    assert read(ROOT/'independent_final_checkpoint_audit.json')['status']=='passed'
    assert read(ROOT/'display_validation.json')['status']=='passed'
    paths=[]
    for prefix,d in [('old_clean',HOME/'dcu_workspace/payload/clean'),('old_001500',ROOT/'old_training/checkpoints/001500'),('new_015000',ROOT/'new_training/step15000/checkpoints/015000')]:
        paths.extend((p,prefix+'/'+str(p.relative_to(d))) for p in sorted(d.rglob('*')) if p.is_file())
    evidence=[p for p in ROOT.glob('*.json') if p.name!='bundle_manifest.json']+[ROOT/'README_results.md',ROOT/'results_view.ipynb']
    evidence+=list(ROOT.glob('audits/native_*/resume_audit.json'))+[ROOT/'old_training/state.json',ROOT/'old_training/training_metrics.jsonl']
    evidence+=list(ROOT.glob('evaluations/*/*.json'))+list(ROOT.glob('evaluations/**/*.mp4'))
    paths.extend((p,'evidence/'+str(p.relative_to(ROOT))) for p in evidence if p.is_file())
    paths.extend((p,'runtime/experiment/'+p.name) for p in sorted((ROOT/'scripts').iterdir()) if p.is_file() and p.suffix in ('.py','.json'))
    for name in ('dual_adapter_loading.py','vision_position_compat.py','training_loss_compat.py','camera_adapter_policy.py','camera_health_policy.py','grasp_recovery.py','action_sampling_policy.py','gripper_hysteresis.py','eval_libero_image_fresh_20261024.py','dual_legacy_eval_20261025.py'):
        paths.append((HOME/'dcu_workspace/scripts'/name,'runtime/legacy/'+name))
    failed=ROOT.with_name('dual_continue_20261025_02')
    for p in (failed/'state.json',failed/'old_training/state.json',failed/'audits/native_5000_6000/resume_audit.json'):
        if p.exists():paths.append((p,'resolved_incidents/attempt02/'+str(p.relative_to(failed))))
    paths.extend((p,'resolved_incidents/prelaunch/'+p.name) for p in (ROOT/'prelaunch_snapshot').glob('*') if p.is_file())
    assert len({name for p,name in paths})==len(paths)
    manifest={name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p,name in paths}
    archive=ROOT/'final_checkpoints_and_evidence.zip'
    if not archive.exists():
        part=archive.with_suffix('.zip.part');assert not part.exists()
        with zipfile.ZipFile(part,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p,name in paths:z.write(p,name)
            z.writestr('files_manifest.json',json.dumps(manifest,indent=2))
        part.replace(archive)
    with zipfile.ZipFile(archive) as z:
        assert read(ROOT/'display_validation.json')['embedded_videos']==10
        assert json.loads(z.read('files_manifest.json'))==manifest
        for name,info in manifest.items():
            data=z.read(name);assert len(data)==info['bytes'] and hashlib.sha256(data).hexdigest()==info['sha256']
    result={'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(manifest),'all_members_verified':True}
    write('bundle_manifest.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('verify','bundle'));args=parser.parse_args()
    state=read(ROOT/'state.json');assert state['status']=='completed' and state['training_complete']
    assert all(sha(Path(p))==v for p,v in state['protected_files_sha256'].items())
    if args.phase=='verify':
        checks=checkpoint_validation(state);summary=summarize(state);media=media_validation()
        text='# 本轮续训结果\n\n新模型10000→15000步；老故障头900→1500步。两条分支完整恢复各自优化器和随机状态，并曾同时更新。\n\n'
        text+='新模型固定初态6、7：'+str(summary['native']['successes'])+'，每组2局。\n\n老分支正常、主相机故障、腕相机故障：'+str(summary['old']['successes'])+'，每种场景2局。\n\n'
        text+='原稳定模型保留；本轮结果来自小样本比较，不等同完整60局评测，不据此自动切换正式模型。\n\n'
        text+='打开results_view.ipynb查看当前状态和实际推理录像。全部19段视频经过ffprobe和ffmpeg完整解码检查；16个检查点的参数、优化器计数和有限值由CPU独立复核。\n\n'
        text+='旧版加载器依赖其所在目录解析models/smolvla_base：请从原dcu_workspace/scripts使用旧版加载器，恢复备份时将runtime/legacy文件放回该目录。新模型继续使用smolvla_start/env.sh。基础模型、运行镜像和34条轨迹数据沿用已有备份。\n\n'
        text+='原生训练每1000步重新创建数据迭代器；未保存迭代器在当前epoch内的位置。两次模型比较初态哈希一致，但完整轨迹不保证逐位重复。\n'
        (ROOT/'README_results.md').write_text(text)
        result={'checkpoint_counts':{'native':len(checks['native']),'old':len(checks['old'])},'summary':summary,'videos_verified':media['count']}
    else:result=bundle()
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
