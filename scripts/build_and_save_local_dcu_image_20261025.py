"""Build, verify and export a new local image without changing the base tag."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'backups/local_image_20261024'
TAG='dcu-smolvla-local:backup-20261025-step300'
BASE='appstore.scnet.cn:5000/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel'
EXPECTED_BASE='sha256:983774ba95ed0a302eb384f4fdf9dcabb9cc6273fb51ac93b7395f066ac0f875'


def inspect(tag):
    p=subprocess.run(['docker','image','inspect',tag],capture_output=True,text=True)
    return json.loads(p.stdout)[0] if p.returncode==0 else None


def main():
    state_path=OUT/'image_backup_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {
        'status':'running','started_at':datetime.now().astimezone().isoformat(),'tag':TAG,'base':BASE}
    assert state['tag']==TAG
    if state['status']=='failed':
        state.setdefault('recovered_attempts',[]).append({k:state.get(k) for k in ('phase','error','updated_at')})
        state.pop('error',None);state.pop('traceback',None)
        state['status']='running'
    def save(phase):
        state.update(phase=phase,updated_at=datetime.now().astimezone().isoformat())
        tmp=state_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(state_path)
        print(json.dumps({'phase':phase,'status':state['status']}),flush=True)
    try:
        base=inspect(BASE);assert base and base['Id']==EXPECTED_BASE
        state['base_image_id']=base['Id']
        if not state.get('image_id'):
            assert inspect(TAG) is None,'Preserve existing unrelated tag'
            save('building')
            with (OUT/'docker_build.log').open('a') as log:
                subprocess.run(['docker','build','--pull=false','--network=none','--progress=plain',
                                '-t',TAG,'-f',str(OUT/'Dockerfile'),str(OUT)],stdout=log,stderr=subprocess.STDOUT,check=True)
            image=inspect(TAG);assert image
            state.update(image_id=image['Id'],image_size_bytes=image['Size'])
            save('built')
        assert inspect(TAG)['Id']==state['image_id']
        if not state.get('verification'):
            save('verifying')
            result=subprocess.run(['docker','run','--rm','--network','none',TAG,
                                   'python','/usr/local/bin/dcu-verify-snapshot.py'],capture_output=True,text=True)
            (OUT/'image_verification.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
            assert result.returncode==0,'Image verification failed; see image_verification.log'
            verification=json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
            assert verification['status']=='passed'
            state['verification']=verification
            save('verified')
        destination=OUT/'dcu-smolvla-local_backup-20261025-step300.docker.tar'
        temporary=destination.with_suffix('.tar.part')
        if not destination.exists():
            assert not temporary.exists(),'Preserve previous partial export; inspect before retrying'
            assert shutil.disk_usage(OUT).free>state['image_size_bytes']*1.1+2*1024**3,'Insufficient export space'
            save('exporting_docker_archive')
            with (OUT/'docker_save.log').open('a') as log:
                subprocess.run(['docker','image','save','--output',str(temporary),TAG],stdout=log,stderr=subprocess.STDOUT,check=True)
            temporary.rename(destination)
        save('checking_archive')
        with tarfile.open(destination,'r:') as tar:
            records=json.loads(tar.extractfile('manifest.json').read())
            record=next(r for r in records if TAG in r.get('RepoTags',[]))
            config_digest=hashlib.sha256(tar.extractfile(record['Config']).read()).hexdigest()
            assert config_digest in record['Config']
            image_digest=state['image_id'].split(':',1)[1]
            if image_digest!=config_digest:
                # Containerd's image ID can identify an OCI manifest/index.
                # Verify its digest and descriptor chain to the saved config.
                def reaches_config(digest,depth=0):
                    assert depth<5
                    blob=tar.extractfile('blobs/sha256/'+digest).read()
                    assert hashlib.sha256(blob).hexdigest()==digest
                    obj=json.loads(blob)
                    if 'config' in obj:
                        return obj['config']['digest']=='sha256:'+config_digest
                    return any(reaches_config(child['digest'].split(':',1)[1],depth+1)
                               for child in obj.get('manifests',[]))
                assert reaches_config(image_digest),'Saved OCI image does not match the local tag'
            state['archive_config_sha256']=config_digest
            for layer in record['Layers']:assert tar.getmember(layer).isfile()
            state['archive_layers']=len(record['Layers'])
        save('hashing_archive')
        digest=hashlib.sha256()
        with destination.open('rb') as f:
            for chunk in iter(lambda:f.read(16*1024*1024),b''):digest.update(chunk)
        assert inspect(BASE)['Id']==EXPECTED_BASE
        state.update(status='completed',archive=str(destination),archive_bytes=destination.stat().st_size,
                     archive_sha256=digest.hexdigest(),original_image_preserved=True,
                     snapshot_sha256='a1e801328d5f6f71327e67dfd0e9c5c07ebd5d9ee05240819693e08c2dbee254')
        save('completed')
        (OUT/'backup_summary.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
        (OUT/'SHA256SUMS.txt').write_text(f"{state['archive_sha256']}  {destination.name}\n{state['snapshot_sha256']}  runtime_snapshot.tar.gz\n",encoding='utf-8')
    except BaseException as error:
        state.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        save(state.get('phase','failed'))
        raise


if __name__=='__main__':main()
