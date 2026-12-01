"""Export project runtime and completed checkpoints, excluding account secrets."""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
import traceback

HOME_ROOT=Path('/public/home/xdzs2026_b0154')
WORK=HOME_ROOT/'dcu_workspace'
OUT=HOME_ROOT/'local_image_backup_20261024'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    status_path=OUT/'export_state.json'
    assert not status_path.exists(), 'Preserve existing snapshot'
    status={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid()}
    def save():
        status['updated_at']=datetime.now(timezone.utc).isoformat()
        p=status_path.with_suffix('.json.tmp');p.write_text(json.dumps(status,indent=2));p.replace(status_path)
    save()
    try:
        job=json.loads((WORK/'fault_continuation_20261024_state.json').read_text())
        assert job['training']['status']=='completed' and job['training']['completed_steps']==300
        assert [r['step'] for r in job['checkpoints']]==[100,200,300]
        for row in job['checkpoints']:
            assert sha(Path(row['path'])/'adapter_model.safetensors')==row['sha256']
        base=HOME_ROOT/'smolvla/models/smolvla_base/model.safetensors'
        assert sha(base)=='7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
        manifest={'snapshot_at':datetime.now(timezone.utc).isoformat(),
                  'account_home':str(HOME_ROOT),'source_job_snapshot':job,
                  'snapshot_is_historical':True,'files':{},
                  'base_reuse':{'destination':str(base),'base_image_path':'/root/smolvla/models/smolvla_base/model.safetensors',
                               'bytes':base.stat().st_size,'sha256':sha(base)},
                  'training_data_reuse':{'archive':'task2_training_data.zip','sha256':'aaffe53651e2d442fae1739cec38d5297a6d48fe6ad7d15454c838156245a7fd',
                                         'destination':str(WORK/'data/libero')},
                  'excluded':['account dot directories/credentials','runtime caches','in-progress candidate evaluation files',
                              'duplicate transfer archives','base weights and training data represented by verified local sources']}
        selected={}
        def add_tree(source,skip_top=()):
            for directory,dirs,files in os.walk(source,followlinks=False):
                d=Path(directory)
                dirs[:]=[n for n in dirs if n not in ('__pycache__','.pytest_cache','.cache') and
                         not (d==source and n in skip_top)]
                for name in dirs+files:
                    p=d/name
                    if p==base or name.endswith(('.pyc','.part','.zip','.upload.json','.lock')):continue
                    if p.is_dir() and not p.is_symlink():continue
                    assert p.resolve().is_relative_to(HOME_ROOT.resolve()),str(p)
                    selected[p.relative_to(HOME_ROOT).as_posix()]=p
        add_tree(HOME_ROOT/'smolvla')
        add_tree(WORK,skip_top=('data','runs','results'))
        run=Path(job['run'])
        add_tree(run/'checkpoints')
        selected[(run/'training_metrics.jsonl').relative_to(HOME_ROOT).as_posix()]=run/'training_metrics.jsonl'
        baseline=HOME_ROOT/'dcu_baseline_test_20261024'
        add_tree(baseline/'results')
        add_tree(baseline/'adapter_audit_training_semantics_20261024')
        for name in ('activate_dcu.sh','persistence_ready_20261024.json','post_migration_check_20261024.json',
                     'persistence_source_manifest_20261024.json','persistence_transformers_manifest_20261024.json',
                     'PERSISTENT_HOME_AND_EVALUATION_20261024.md','TEST_ACCOUNT_B0154_20261024.md',
                     'B0154_DIAGNOSIS_20261024.md','COURSE_CONFIG_REVIEW_20261024.md'):
            p=HOME_ROOT/name
            if p.is_file():selected[name]=p
        archive=OUT/'runtime_snapshot.tar.gz'
        temporary=archive.with_suffix('.gz.part')
        assert not archive.exists() and not temporary.exists()
        with tarfile.open(temporary,'w:gz',compresslevel=1,dereference=False) as tar:
            for number,(name,p) in enumerate(sorted(selected.items()),1):
                before=p.lstat()
                record={'type':'symlink','target':os.readlink(p)} if p.is_symlink() else {'type':'file','bytes':before.st_size,'sha256':sha(p)}
                tar.add(p,arcname=name,recursive=False)
                after=p.lstat()
                assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),f'Source changed: {name}'
                manifest['files'][name]=record
                if number%500==0:status['files_packed']=number;save()
            blob=json.dumps(manifest,indent=2).encode()
            info=tarfile.TarInfo('image_snapshot_manifest.json');info.size=len(blob);info.mode=0o644
            tar.addfile(info,io.BytesIO(blob))
        temporary.rename(archive)
        (OUT/'image_snapshot_manifest.json').write_text(json.dumps(manifest,indent=2))
        status.update(status='completed',archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
                      files_packed=len(selected),manifest_sha256=sha(OUT/'image_snapshot_manifest.json'),
                      training_checkpoint_step=300)
    except BaseException as error:
        status.update(status='failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:save()


if __name__=='__main__':main()
