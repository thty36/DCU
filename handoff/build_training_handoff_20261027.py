"""Create a dated, evidence-backed handoff without editing live training state."""
from datetime import datetime
from pathlib import Path
import hashlib,json,shutil,zipfile

ROOT=Path('D:/project/DCU');DISCUSS=Path('D:/agent对话/DCU')
OUT=ROOT/'handoff/TRAINING_HANDOFF_20261027'
OUT.mkdir(exist_ok=False);EVIDENCE=OUT/'evidence';EVIDENCE.mkdir()
RUN=ROOT/'outputs/hourly_dual_20261026/dual_resume_20261027_1300'
REC=RUN/'followup_20261027_151843_7c4bc7_recovery3'
created=datetime.now().astimezone().isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

state=read(REC/'old_training/state.json');audit=read(REC/'local_candidate_audit.json')
checkpoint=Path(state['candidate']).parent
assert state['status']=='completed' and state['completed_step']==2500
files=read(checkpoint/'manifest.json')
for name,info in files.items():
    p=checkpoint/name;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],name
assert sha(Path(state['candidate'])/'adapter_model.safetensors')==audit['adapter_sha256']=='2769786a1aa245d011b09a933122da8b2f55e636a023aa494766d37786a84e6b'
bundle=Path(state['bundle']['path'])
assert bundle.stat().st_size==state['bundle']['bytes'] and sha(bundle)==state['bundle']['sha256']
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None

sources={
    'old_2500_state.json':REC/'old_training/state.json',
    'old_2500_manifest.json':checkpoint/'manifest.json',
    'old_2500_recipe.json':checkpoint/'recipe.json',
    'old_2500_audit.json':REC/'local_candidate_audit.json',
    'old_recovery_audit.json':REC/'recovery_audit.json',
    'old_fixed_batch_audit.json':REC/'fixed_batch_audit_v2.json',
    'old_server_handoff.json':REC/'server_handoff.json',
    'old_transfer_manifest.json':REC/'old_training/transfer_manifest.json',
    'new_last_observation_1302.json':RUN/'progress4_data.json',
    'new_controller.py':RUN/'server_scripts/run_native_resume.py',
    'old_validation_controller.py':REC/'server_scripts/run_legacy_validation.py',
    'new_loss_repair.py':ROOT/'scripts/native_valid_action_loss.py',
    'new_runtime_manifest.json':RUN/'server_scripts/dual_runtime_manifest_20261025.json',
    'control_snapshot.json':DISCUSS/'控制.json',
    'old_job_snapshot.json':DISCUSS/'老模型续训任务.json',
    'new_job_snapshot.json':DISCUSS/'新模型续训任务.json',
    'training_state_snapshot.json':DISCUSS/'训练状态.json',
    'scheduler_state_snapshot.json':DISCUSS/'调度状态.json',
    'task_instructions_snapshot.md':ROOT/'automation/dcu_hourly/TASK.md',
    'original_course_snapshot.md':Path('D:/实验室/DCU/校内赛环境配置-实力流程2/新账号实操流程.md'),
}
index={}
for name,p in sources.items():
    data=p.read_bytes();(EVIDENCE/name).write_bytes(data)
    index[name]={'original_path':str(p),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
snapshot={'created_at':created,'timezone':'Asia/Shanghai','scope':'documentation and read-only verification; no training started or stopped',
    'old':{'status':'training_completed_validation_pending','step':2500,'checkpoint':str(checkpoint),
           'adapter_sha256':audit['adapter_sha256'],'logical_initial_step':2300,'durable_updates':200,
           'recovery_source_step':2400,'recovery_updates':100,'interrupted_logged_step':2480,
           'interruption_cause':'unknown','validation_successes':None,'bundle':state['bundle']},
    'new':{'status':'current_remote_status_unverified','last_observed_at':'2026-10-27T13:02:04+08:00',
           'last_observed_step':15600,'last_verified_full_checkpoint_step':15500,'target_step':16000,
           'remote_root':'/public/home/xdzs2026_b0154/smolvla_start/document_runs/hourly_dual_20261026/dual_resume_20261027_1300',
           'access_check':'2026-10-27 15:29 Edge CDP proxy connection timed out; no live server read possible'},
    'scheduler':{'task':'DCU-Hourly-Train-Validate','observed_state':'Running',
                 'observed_agent_run':'20261027_151843_7c4bc7','interval_hours':1,
                 'changed_by_this_handoff':False,'note':'Existing agent may update live reports; reread before actions.'},
    'discussion_sha256_before':sha(DISCUSS/'讨论.md'),
    'source_evidence':index}
(OUT/'交接快照.json').write_text(json.dumps(snapshot,indent=2,ensure_ascii=False),encoding='utf-8')
(EVIDENCE/'source_manifest.json').write_text(json.dumps(index,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'prepared':str(OUT),'created_at':created,'old_step_verified':2500,'new_live_unverified':True,'evidence_files':len(index)},ensure_ascii=True))
