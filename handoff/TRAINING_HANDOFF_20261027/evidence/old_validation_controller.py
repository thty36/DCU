"""Server-only source2300/candidate2500 comparison; holds existing model lock."""
from datetime import datetime,timezone
import fcntl,hashlib,json,os,shutil,subprocess,time,traceback,zipfile
from pathlib import Path
H=Path('/public/home/xdzs2026_b0154');W=H/'dcu_workspace';R=H/'smolvla_start/document_runs/hourly_dual_20261026/dual_resume_20261027_1300'
SOURCE=R.parent/'round_0009/old_candidate2300/pretrained_model'
CANDIDATE=R/'old_candidate2500/pretrained_model';CLEAN=W/'payload/clean'
SOURCE_SHA='1d25e5495d7710a39e06cfc06c8940b981a04e8d409e9d6439e03a1a1ed3f7ba'
CANDIDATE_SHA='2769786a1aa245d011b09a933122da8b2f55e636a023aa494766d37786a84e6b'
CLEAN_SHA='e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227'
BUNDLE_SHA='123b3decc00e05e0c8daabba21e4100278f4cbd10a4c6cfdb09de8b0d5d0756f'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def main():
 assert not (R/'legacy_state.json').exists()
 state={'status':'waiting','phase':'waiting_global_model_lock','pid':os.getpid(),'started_at':now(),'stages':[],'training_location':'local Windows CUDA','training_job':'dual_resume_20261027_1300_old_2300_2500','training_source_step':2300,'candidate_step':2500,'local_optimizer_updates':200,'server_weight_updates':0,'validation_location':'server DCU','source':str(SOURCE),'candidate':str(CANDIDATE),'clean':str(CLEAN),'shared_lock':str(W/'.dcu_model_task.lock')}
 def save():
  state['updated_at']=now();p=R/'legacy_state.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(R/'legacy_state.json')
 save()
 lock=(W/'.dcu_model_task.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 try:
  state.update(status='running',phase='verify_uploaded_candidate');save()
  assert shutil.disk_usage(H).free>=20*1024**3
  assert sha(SOURCE/'adapter_model.safetensors')==SOURCE_SHA
  assert sha(CLEAN/'adapter_model.safetensors')==CLEAN_SHA
  archive=R/'uploads/candidate2500.zip';transfer=json.loads(archive.with_name(archive.name+'.upload.json').read_text())
  assert sha(archive)==BUNDLE_SHA==transfer['sha256'] and archive.stat().st_size==168950560==transfer['bytes']
  destination=R/'old_candidate2500';destination.mkdir(exist_ok=False)
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None
   for item in z.infolist():
    p=(destination/item.filename).resolve();assert p.is_relative_to(destination.resolve()) and not p.exists()
    if item.is_dir():p.mkdir(parents=True,exist_ok=True)
    else:
     p.parent.mkdir(parents=True,exist_ok=True)
     with p.open('xb') as f:f.write(z.read(item))
  manifest=json.loads((destination/'manifest.json').read_text())
  for name,info in manifest.items():
   p=destination/name;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],name
  assert sha(CANDIDATE/'adapter_model.safetensors')==CANDIDATE_SHA
  config=json.loads((CANDIDATE/'adapter_config.json').read_text());assert config['r']==64 and config['lora_alpha']==64 and config['base_model_name_or_path']=='models/smolvla_base'
  for name in ('config.json','adapter_config.json','policy_preprocessor.json','policy_postprocessor.json','policy_preprocessor_step_5_normalizer_processor.safetensors','policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
   assert sha(CANDIDATE/name)==sha(SOURCE/name),name
  files=['dual_legacy_eval_20261025.py','dual_adapter_loading.py','camera_adapter_policy.py','camera_health_policy.py','grasp_recovery.py','gripper_hysteresis.py','action_sampling_policy.py']
  state['telemetry_script_sha256']=sha(R/'scripts/legacy_placement_telemetry_v2.py');state['telemetry_read_only']=True
  state.update(upload_verified=True,archive_sha256=BUNDLE_SHA,uploaded_file_manifest=manifest,candidate_sha256=CANDIDATE_SHA,source_sha256=SOURCE_SHA,clean_sha256=CLEAN_SHA,source_files_sha256={str(W/'scripts'/name):sha(W/'scripts'/name) for name in files});save()
  def execute(phase,command):
   row={'phase':phase,'command':command,'started_at':now(),'log':str(R/(phase+'.log'))}
   env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1','DCU_MODEL_LOCK_FD':str(lock.fileno()),'DCU_DATASET_ROOT':str(W/'data/libero')}
   with Path(row['log']).open('x') as f:
    child=subprocess.Popen(['bash','-c','set -e; source "$1"; shift; exec "$@"','bash',str(H/'activate_dcu.sh'),*command],cwd=W,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
   row['pid']=child.pid;state['stages'].append(row);state['phase']=phase;save()
   while child.poll() is None:time.sleep(3)
   row.update(returncode=child.returncode,finished_at=now());save()
   assert child.returncode==0,phase+': '+Path(row['log']).read_text(errors='replace')[-2500:]
  probe="import sys,json,torch,peft;sys.path.insert(0,'/public/home/xdzs2026_b0154/dcu_workspace/scripts');import dual_adapter_loading as d;assert peft.__version__=='0.21.2';assert str(d.ROOT)=='/public/home/xdzs2026_b0154/dcu_workspace';print(json.dumps({'peft':peft.__version__,'peft_file':peft.__file__,'torch':torch.__version__,'hip':torch.version.hip,'loader_file':d.__file__,'pair':d.validate_adapter_pair("+repr(str(CLEAN))+","+repr(str(CANDIDATE))+")}))"
  execute('old_runtime_preflight',['python','-c',probe])
  state['results']={}
  for label,fault,expected in (('source2300',SOURCE,SOURCE_SHA),('candidate2500',CANDIDATE,CANDIDATE_SHA)):
   directory=R/('evaluations/old_'+label);directory.mkdir(parents=True,exist_ok=False);report=directory/'result.json'
   execute('old_eval_'+label,['python','-u',str(R/'scripts/legacy_placement_telemetry_v2.py'),'--policy.path',str(CLEAN),'--fault-adapter-path',str(fault),'--num-inference-steps','10','--n-action-steps','10','--fault-num-inference-steps','1','--fault-n-action-steps','10','--fault-input-mode','zero','--empty-grasp-recovery','--scenario','all','--scenario-order','clean','image','image2','--episodes','2','--initial-state-ids','1','11','--max-steps','500','--seed','42','--out',str(report),'--record-dir',str(directory/'videos')])
   data=json.loads(report.read_text());assert data['complete'] and data['metadata']['init_state_ids']==[1,11]
   audit=data['metadata']['adapter_selection']['load_audit'];assert audit['fault_sha256']==expected and audit['clean_sha256']==CLEAN_SHA
   assert audit['fault_after_load']['tensors_verified']==234 and audit['fault_after_load']['max_error']==0
   assert audit['clean_before_load']['tensors_verified']==74 and audit['clean_after_load']['max_error']==0
   state['results'][label]={'per_episode':data['per_episode'],'episode_details':data['episode_details'],'report':str(report),'metadata':data['metadata']};save()
  assert sha(CLEAN/'adapter_model.safetensors')==CLEAN_SHA and sha(SOURCE/'adapter_model.safetensors')==SOURCE_SHA and sha(CANDIDATE/'adapter_model.safetensors')==CANDIDATE_SHA
  assert all(sha(Path(p))==digest for p,digest in state['source_files_sha256'].items())
  assert sha(R/'scripts/legacy_placement_telemetry_v2.py')==state['telemetry_script_sha256']
  state.update(status='completed',phase='legacy_validation_completed',finished_at=now(),stable_clean_and_sources_unchanged=True)
 except BaseException as e:
  state.update(status='failed',error=repr(e),traceback=traceback.format_exc(),failed_phase=state['phase']);raise
 finally:save()
if __name__=='__main__':main()
