"""Prepare an isolated evaluation of an existing intermediate checkpoint."""
from pathlib import Path
from datetime import datetime
import ast, hashlib, json, shutil, zipfile

ROOT = Path('D:/project/DCU')
OLD_ID = 'old_continue_3100_3300_20261029_1935'
JOB = 'old_midpoint_3100_3200_20261029_2255'
OLD = ROOT/'outputs'/OLD_ID
R = ROOT/'outputs'/JOB
SOURCE = OLD/'old_training/checkpoints/003200'
SHA = '2074cb89f3c0cdd20473001944dc0118b631725e60ae66c34f28a120cb18909a'
OLD_SHA = '7a1daeed5fe4cfae1827da0d88f23ac3a1d1e479f63dbcbf416daff6fb7cd1e6'
REMOTE = '/public/home/xdzs2026_b0154/smolvla_start/document_runs/'+JOB

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')
def adapt(text):
    return (text.replace('.read_text()', ".read_text(encoding='utf-8')")
            .replace(OLD_ID, JOB).replace('candidate3300', 'candidate3200')
            .replace('old3300', 'old3200').replace(OLD_SHA, SHA)
            .replace('3100-vs3300', '3100-vs3200')
            .replace('3100与3300', '3100与3200')
            .replace('old-continue-20261029-1935', 'old-midpoint-20261029-2255'))

assert not R.exists(), 'Inspect this existing evaluation before retrying'
assert json.loads((OLD/'final_summary.json').read_text(encoding='utf-8'))['status']=='completed'
assert shutil.disk_usage(ROOT).free >= 20*1024**3
manifest = json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
for name, item in manifest.items():
    p = SOURCE/name
    assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'], name
assert sha(SOURCE/'pretrained_model/adapter_model.safetensors')==SHA
recipe=json.loads((SOURCE/'recipe.json').read_text(encoding='utf-8'))
assert recipe['start']==3100 and recipe['step']==3200 and recipe['lr']==5e-7
R.mkdir(); (R/'server_scripts').mkdir(); (R/'transfer').mkdir()
archive=R/'transfer/candidate3200.zip'
with zipfile.ZipFile(archive, 'x', zipfile.ZIP_STORED) as z:
    for name in sorted([*manifest, 'manifest.json']): z.write(SOURCE/name, name)
with zipfile.ZipFile(archive) as z: assert z.testzip() is None
bundle={'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive)}
write(R/'transfer/transfer_manifest.json', {'files':{'candidate3200.zip':bundle}})
write(R/'candidate_file_manifest.json',manifest)
files=('control.py','reattach_control.py','setup_remote.py','prepare_launch.py',
       'poll_remote.py','uploader.py','monitor_to_completion.py','start_monitor.py',
       'download_result_archive.py','verify_videos.py','close_control.py')
for name in files:
    content=adapt((OLD/name).read_text(encoding='utf-8'))
    if name=='monitor_to_completion.py': content=content.replace("data.get('candidate3100')", "data.get('candidate3200')")
    ast.parse(content); (R/name).write_text(content, encoding='utf-8')
for p in (OLD/'server_scripts').glob('*.py'):
    content=adapt(p.read_text(encoding='utf-8'))
    ast.parse(content); (R/'server_scripts'/p.name).write_text(content,encoding='utf-8')
v=json.loads((OLD/'validation_handoff.json').read_text(encoding='utf-8'))
v.update(job_id=JOB, local_run=str(R), server_root=REMOTE,
         candidate=str(SOURCE/'pretrained_model'), candidate_sha256=SHA,
         bundle=bundle, server_candidate=REMOTE+'/old_candidate3200/pretrained_model',
         status='existing_checkpoint_pending_upload', target_step=3200,
         incremental_updates=0, training_performed_this_job=False,
         original_training_round=OLD_ID, original_training_updates_to_checkpoint=100,
         source_reference_step=3100,
         next_action='Evaluate existing3200 versus3100; no new optimizer updates; preserve3300 latest-trained pointer.')
v['server_scripts']={p.name:sha(p) for p in (R/'server_scripts').glob('*.py')}
write(R/'validation_handoff.json',v)
write(R/'job.json', {'job_id':JOB,'created_at':datetime.now().astimezone().isoformat(),
      'status':'prepared','source_checkpoint':v['source_checkpoint'],
      'candidate_checkpoint':str(SOURCE),'candidate_sha256':SHA,
      'weight_updates_this_job':0,'automatic_promotion':False,'server_root':REMOTE,
      'previous_observation':{'source3100':75.0,'candidate3300':58.0,
        'limitation':'Identical source3100 also previously scored59.5; single-run variability prevents causal attribution of the full score delta.'}})
print(json.dumps({'prepared':str(R),'bundle':bundle,'candidate_sha256':SHA}))
