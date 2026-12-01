"""One locked 500-update continuation, followed by paired native evaluations."""
from datetime import datetime,timezone
import fcntl,hashlib,json,os,shlex,shutil,subprocess,time,traceback
from pathlib import Path

H=Path('/public/home/xdzs2026_b0154')
ROOT=Path(__file__).resolve().parent.parent
COURSE=H/'smolvla_start'
SOURCE=COURSE/'document_runs/hourly_dual_20261026/round_0001/new_repaired/checkpoints/015500'
EXPECTED='b4f1665c5f43d7955489fb5e0d33580636efe6cd13a82ff6e4c542614e21ba92'
OUT=ROOT/'new_repaired'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
state={'status':'starting','pid':os.getpid(),'source':str(SOURCE),'initial_step':15500,'target_step':16000,
       'source_sha256':EXPECTED,'started_at':now(),'stages':[],'training_location':'server DCU',
       'loss':'process-local valid7/action_is_pad repair','automatic_promotion':False}
def save():
    state['updated_at']=now();p=ROOT/'native_state.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'native_state.json')
def stage(name,args,env):
    log=ROOT/(name+'.log')
    shell='source '+shlex.quote(str(COURSE/'env.sh'))+'\nexec '+shlex.join(args)
    with log.open('xb') as f:
        p=subprocess.Popen(['bash','-lc',shell],cwd=COURSE,env=env,stdout=f,stderr=subprocess.STDOUT)
        item={'name':name,'pid':p.pid,'log':str(log),'started_at':now()};state['stages'].append(item);save()
        code=p.wait();item.update(returncode=code,finished_at=now());save()
        if code:raise RuntimeError(f'{name} failed with exit {code}; see {log}')

def main():
    save()
    try:
        assert shutil.disk_usage(ROOT).free>=20*1024**3
        assert sha(SOURCE/'pretrained_model/adapter_model.safetensors')==EXPECTED
        assert json.loads((SOURCE/'training_state/training_step.json').read_text())=={'step':15500}
        lock=H/'dcu_workspace/.dcu_model_task.lock'
        with lock.open('a+') as f:
            state.update(status='waiting_for_model_lock',lock_path=str(lock));save()
            fcntl.flock(f,fcntl.LOCK_EX)
            state.update(status='training',lock_acquired_at=now());save()
            env=os.environ.copy();env.update(START_ROOT=str(COURSE),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                PYTHONUNBUFFERED='1',DCU_DUAL_ROOT=str(ROOT),DCU_NATIVE_RESUME_SOURCE=str(SOURCE),
                DCU_NATIVE_START='15500',DCU_NATIVE_TARGET='16000',DCU_NATIVE_SOURCE_SHA=EXPECTED,
                DCU_NATIVE_OUTPUT=str(OUT),DCU_LOSS_ARM='repaired')
            stage('new_train_15500_16000',['python','-u',str(ROOT/'scripts/continue_native_hourly.py'),
                '--config_path='+str(SOURCE/'pretrained_model/train_config.json'),'--resume=true',
                '--batch_size=8','--steps=16000','--output_dir='+str(OUT),
                '--job_name='+ROOT.name,'--save_freq=250','--log_freq=25'],env)
            audit=json.loads((ROOT/'audits/repaired_15500_16000/resume_audit.json').read_text())
            assert audit['training_completed'] and audit['updates_completed']==500
            candidate=OUT/'checkpoints/016000/pretrained_model';candidate_sha=sha(candidate/'adapter_model.safetensors')
            state.update(status='validating',updates_completed=500,candidate=str(candidate),candidate_sha256=candidate_sha);save()
            state['results']={}
            for label,model,digest in [('source15500',SOURCE/'pretrained_model',EXPECTED),('candidate16000',candidate,candidate_sha)]:
                state['results'][label]=[]
                for initial in (6,7):
                    out=ROOT/f'evaluations/{label}_init{initial}'
                    e=env.copy();e.update(DCU_NATIVE_EVAL_SOURCE=str(model),DCU_NATIVE_EVAL_SHA=digest,
                        DCU_NATIVE_EVAL_OUT=str(out),DCU_NATIVE_INIT_ID=str(initial),DCU_NATIVE_ACTION_STEPS='10')
                    args=['python','-u',str(H/'dcu_workspace/scripts/dual_native_eval_20261025.py'),
                          '--policy.path='+str(model),'--policy.device=cuda','--policy.use_amp=false',
                          '--policy.compile_model=false','--policy.n_action_steps=10','--env.type=libero',
                          '--env.task=libero_10','--env.task_ids=[9]','--env.episode_length=500','--env.init_states=true',
                          '--eval.batch_size=1','--eval.n_episodes=1','--eval.use_async_envs=false','--seed=42','--output_dir='+str(out)]
                    stage(f'eval_{label}_init{initial}',args,e)
                    info=json.loads((out/'eval_info.json').read_text())
                    state['results'][label].append({'initial_state':initial,'eval_info':info});save()
            assert sha(SOURCE/'pretrained_model/adapter_model.safetensors')==EXPECTED
            state.update(status='completed',finished_at=now());save()
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),traceback=traceback.format_exc());save();raise

if __name__=='__main__':main()
