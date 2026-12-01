"""Second bounded continuation; independent native/legacy runtimes and full saved states."""
from datetime import datetime, timezone
import fcntl,hashlib,json,os,shutil,subprocess,time,traceback,zipfile
from pathlib import Path
HOME=Path('/public/home/xdzs2026_b0154');COURSE=HOME/'smolvla_start';WORKSPACE=HOME/'dcu_workspace'
ROOT=COURSE/'document_runs/dual_continue_20261025_04';PREVIOUS=COURSE/'document_runs/dual_continue_20261025_03';SCRIPTS=Path(__file__).resolve().parent
NEW_SOURCE=PREVIOUS/'new_training/step10000/checkpoints/010000';OLD_SOURCE=PREVIOUS/'old_training/checkpoints/000900'
OLD_CLEAN=WORKSPACE/'payload/clean';OLD_FAULT=WORKSPACE/'payload/fault'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def tail(p,size=1800):
    if not p.exists():return ''
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-size));return f.read().decode(errors='replace')
def main():
    assert not (ROOT/'state.json').exists(),'Preserve an existing run'
    lock=(WORKSPACE/'.dcu_model_task.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:names=[Path(x.decode(errors='replace')).name for x in (p/'cmdline').read_bytes().split(b'\0')]
        except OSError:continue
        assert not any(len(n)<160 and not any(c.isspace() for c in n) and any(t in n for t in ('lerobot-train','lerobot-eval','train_dcu','train_fault','eval_libero','resume_document_peft','dual_native','continue_native_','continue_old_')) for n in names),p.name
    assert shutil.disk_usage(HOME).free>3*1024**3,'Need checkpoint storage'
    protected={}
    for d in (NEW_SOURCE,OLD_SOURCE,OLD_CLEAN,OLD_FAULT):
        for p in d.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for name in ('last_experiment_checkpoint.txt','last_inference_result.txt'):
        p=COURSE/name
        if p.exists():protected[str(p)]=sha(p)
    expected=read(ROOT/'source_preflight.json')
    for v in expected['sources'].values():
        for name,info in v['files'].items():assert protected[str(Path(v['checkpoint'])/name)]==info['sha256']
    assert sha(OLD_CLEAN/'adapter_model.safetensors')=='e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227'
    assert sha(OLD_FAULT/'adapter_model.safetensors')=='ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e'
    state={'status':'running','phase':'data_preflight','pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat(),'protected_files_sha256':protected,'stages':[],
        'selected_action_steps':10,'new_initial_step':10000,'new_target_step':15000,'old_initial_step':900,'old_target_step':1500,'concurrent_training_observed':False,'new_candidates':[],
        'automatic_promotion':False,'competition_submission':False,'evaluation_plan':{'native_screen':[11000,13000,15000],'screen_initial_state':0,'native_comparison_initial_states':[6,7],'old_paired_initial_states':[1,11]},
        'new_phase_sample_slots':40000,'new_cumulative_sample_slots_from_original_run':74000,'old_phase_sample_slots':4800,'native_iterator_limitation':'Each native segment recreates its iterator; within-epoch position is not saved.'}
    active=[]
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat();p=ROOT/'state.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'state.json')
    def update_row(child,row):
        if child.poll() is not None and 'returncode' not in row:row.update(returncode=child.returncode,finished_at=datetime.now(timezone.utc).isoformat())
        row['log_tail']=tail(Path(row['log']),500)
    def refresh():
        for p,r in active:
            update_row(p,r)
            assert p.returncode in (None,0),r['phase']+': '+tail(Path(r['log']))
        old=ROOT/'old_training/state.json'
        if old.exists() and any(p.poll() is None and r['phase'].startswith('new_train_') for p,r in active):
            o=read(old)
            if o.get('training',{}).get('completed_steps',900)>900 and o['status']=='running':state['concurrent_training_observed']=True
        save()
    def wait(pair):
        child,row=pair;state['phase']=row['phase']
        while child.poll() is None:time.sleep(5);refresh()
        refresh()
    def start(phase, command, extra=None):
            log = ROOT / (phase + '.log')
            row = {'phase': phase, 'command': command, 'log': str(log),
                   'started_at': datetime.now(timezone.utc).isoformat()}
            env = {**os.environ, 'START_ROOT': str(COURSE), 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1',
                   'DCU_DUAL_ROOT': str(ROOT), 'DCU_MODEL_LOCK_FD': str(lock.fileno()),
                   'DCU_DATASET_ROOT': str(WORKSPACE / 'data/libero'), **(extra or {})}
            with log.open('x') as stream:
                child = subprocess.Popen(['bash', '-c', 'set -e; source "$1"; shift; exec "$@"',
                                          'bash', str(HOME / 'activate_dcu.sh' if phase.startswith(('old_', 'complete_prior300')) else COURSE / 'env.sh'), *command], cwd=COURSE,
                                         env=env, stdout=stream, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),))
            row['pid'] = child.pid
            state['stages'].append(row)
            active.append((child, row))
            save()
            return child, row

    def native_train(source, initial, target):
            output = ROOT / f'new_training/step{target}'
            assert not output.exists()
            source_sha = sha(source / 'pretrained_model/adapter_model.safetensors')
            return start(f'new_train_{initial}_{target}', [
                'python', '-u', str(SCRIPTS / 'continue_native_phase4_20261025.py'),
                '--config_path=' + str(source / 'pretrained_model/train_config.json'),
                '--resume=true', '--batch_size=8', '--steps=' + str(target),
                '--output_dir=' + str(output), '--job_name=dual_new_' + str(target),
                '--save_freq=500', '--log_freq=25'], {
                    'DCU_NATIVE_RESUME_SOURCE': str(source), 'DCU_NATIVE_START': str(initial),
                    'DCU_NATIVE_TARGET': str(target), 'DCU_NATIVE_SOURCE_SHA': source_sha,
                    'DCU_NATIVE_OUTPUT': str(output)})

    def native_eval(model, label, initial_id):
            output = ROOT / f'evaluations/{label}_init{initial_id}'
            interval = state['selected_action_steps']
            pair = start(f'{label}_init{initial_id}', ['python', '-u', str(SCRIPTS / 'dual_native_eval_20261025.py'),
                '--policy.path=' + str(model), '--policy.device=cuda', '--policy.use_amp=false',
                '--policy.compile_model=false', '--policy.n_action_steps=' + str(interval),
                '--env.type=libero', '--env.task=libero_10', '--env.task_ids=[9]',
                '--env.episode_length=500', '--env.init_states=true', '--eval.batch_size=1',
                '--eval.n_episodes=1', '--eval.use_async_envs=false', '--seed=42', '--output_dir=' + str(output)], {
                    'DCU_NATIVE_EVAL_SOURCE': str(model), 'DCU_NATIVE_EVAL_SHA': sha(model / 'adapter_model.safetensors'),
                    'DCU_NATIVE_EVAL_OUT': str(output), 'DCU_NATIVE_INIT_ID': str(initial_id),
                    'DCU_NATIVE_ACTION_STEPS': str(interval)})
            wait(pair)
            info = read(output / 'eval_info.json')
            audit = read(output / 'load_and_environment_audit.json')
            return {'source': str(model), 'initial_state_id': initial_id,
                    'success': bool(info['per_task'][0]['metrics']['successes'][0]),
                    'report': str(output / 'eval_info.json'), 'environment': audit['initial_resets'][0],
                    'videos': info['overall']['video_paths']}

    def old_eval(fault, label, ids):
            directory = ROOT / ('evaluations/' + label)
            directory.mkdir(parents=True)
            report = directory / 'result.json'
            command = ['python', '-u', str(WORKSPACE / 'scripts/dual_legacy_eval_20261025.py'),
                       '--policy.path', str(OLD_CLEAN), '--fault-adapter-path', str(fault),
                       '--num-inference-steps', '10', '--n-action-steps', '10',
                       '--fault-num-inference-steps', '1', '--fault-n-action-steps', '10',
                       '--fault-input-mode', 'zero', '--empty-grasp-recovery', '--scenario', 'all',
                       '--scenario-order', 'clean', 'image', 'image2', '--episodes', str(len(ids)),
                       '--initial-state-ids', *[str(i) for i in ids], '--max-steps', '500', '--seed', '42',
                       '--out', str(report), '--record-dir', str(directory / 'videos')]
            wait(start(label, command))
            data = read(report)
            assert data['complete'] and data['metadata']['init_state_ids'] == ids
            return {'report': str(report), 'counts': {s: sum(v) for s, v in data['per_episode'].items()},
                    'episodes_per_scenario': len(ids), 'initial_states': ids}
    save()
    try:
        with zipfile.ZipFile(WORKSPACE/'task2_training_data.zip') as z: manifest=json.loads(z.read('task2_training_manifest.json'))
        assert len(manifest['episodes'])==34 and manifest['frames']==9990
        assert read(NEW_SOURCE/'pretrained_model/train_config.json')['dataset']['episodes']==manifest['episodes']
        for base in (WORKSPACE/'data/libero',COURSE/'data/libero'):
            for name,info in manifest['files'].items():
                p=base/name;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256']
        state['verified_dataset_files']=2*len(manifest['files']);save()
        source=NEW_SOURCE
        first=native_train(source,10000,11000);state['phase']='new_preflight_before_parallel';save()
        audit=ROOT/'audits/native_10000_11000/resume_audit.json'
        while True:
            refresh()
            if audit.exists():
                a=read(audit)
                if a['updates_completed']>=50:
                    assert a['batch8_preflight_passed'] and a['current_free_memory']>20*1024**3
                    break
            assert first[0].poll() is None,'Native preflight stopped unexpectedly'
            time.sleep(5)
        old=start('old_train_900_1500',['python','-u',str(SCRIPTS/'continue_old_phase4_20261025.py')])
        state['phase']='concurrent_independent_training';save()
        for initial,target in ((10000,11000),(11000,12000),(12000,13000),(13000,14000),(14000,15000)):
            pair=first if initial==10000 else native_train(source,initial,target)
            wait(pair)
            source=ROOT/f'new_training/step{target}/checkpoints/{target:06d}'
            state['new_candidates'].append({'step':target,'checkpoint':str(source),'sha256':sha(source/'pretrained_model/adapter_model.safetensors')});save()
        wait(old)
        old_state=read(ROOT/'old_training/state.json');assert old_state['status']=='completed'
        state['old_training']=old_state['training'];state['old_candidate']=old_state['candidate'];state['training_complete']=True;save()
        state['native_screens']=[]
        for step in (11000,13000,15000):
            model=ROOT/f'new_training/step{step}/checkpoints/{step:06d}/pretrained_model'
            state['native_screens'].append(native_eval(model,f'new{step}_screen',0));save()
        state['new_comparison']={'source10000':[],'candidate15000':[]}
        for label,model in (('source10000',NEW_SOURCE/'pretrained_model'),('candidate15000',source/'pretrained_model')):
            for initial_id in (6,7):
                state['new_comparison'][label].append(native_eval(model,'new_'+label,initial_id));save()
        state['old_source900_pilot']=old_eval(OLD_SOURCE/'pretrained_model','old_source900_pilot',[1,11]);save()
        state['old_candidate1500_pilot']=old_eval(Path(state['old_candidate']),'old_candidate1500_pilot',[1,11]);save()
        state['phase']='verifying_protected_sources'
        assert all(sha(Path(p))==digest for p,digest in protected.items())
        state.update(status='completed',phase='completed',completed_at=datetime.now(timezone.utc).isoformat(),protected_sources_verified=True)
        save()
    except BaseException as e:
        for p,r in active:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        state.update(status='failed',error=repr(e),traceback=traceback.format_exc());save();raise
if __name__=='__main__':main()
