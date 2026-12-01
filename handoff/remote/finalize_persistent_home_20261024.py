"""Finish the home migration after discovering an image-level Transformers install."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

HOME_ROOT = Path('/public/home/xdzs2026_b0154')
PROJECT = HOME_ROOT/'smolvla'
WORKSPACE = HOME_ROOT/'dcu_workspace'
READY = HOME_ROOT/'persistence_ready_20261024.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    original=json.loads((HOME_ROOT/'persistence_migration_20261024.json').read_text())
    assert original['status']=='failed' and original['phase']=='prepare_home_workspace'
    assert original['files_verified']==5781 and not READY.exists()
    state={'status':'running','phase':'copy_transformers','started_at':datetime.now(timezone.utc).isoformat(),
           'original_migration_report_preserved':str(HOME_ROOT/'persistence_migration_20261024.json'),
           'project':str(PROJECT),'workspace':str(WORKSPACE),'source_modified':False,
           'original_evaluation_modified':False,'added_dependencies':{}}
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temp=READY.with_suffix('.json.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(READY)
    save()
    try:
        package=Path(importlib.util.find_spec('transformers').origin).parent
        distribution=importlib.metadata.distribution('transformers')
        assert distribution.version=='4.57.6' and str(package)=='/usr/local/lib/python3.11/site-packages/transformers'
        target=PROJECT/'venv/lib/python3.11/site-packages'
        metadata=package.parent/f'transformers-{distribution.version}.dist-info'
        assert package.is_dir() and metadata.is_dir()
        copied={}
        for source in (package,metadata):
            destination=target/source.name
            assert not destination.exists()
            shutil.copytree(source,destination,symlinks=False,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            for directory,dirs,files in os.walk(source):
                dirs[:]=[d for d in dirs if d!='__pycache__']
                for name in files:
                    if name.endswith('.pyc'):continue
                    path=Path(directory)/name;relative=path.relative_to(source)
                    digest=sha(path);assert sha(destination/relative)==digest
                    copied[str(Path(source.name)/relative)]={'sha256':digest,'bytes':path.stat().st_size}
        state['added_dependencies']={'transformers':{'version':distribution.version,'files':len(copied),
                                                     'bytes':sum(v['bytes'] for v in copied.values())}}
        (HOME_ROOT/'persistence_transformers_manifest_20261024.json').write_text(json.dumps(copied,indent=2))
        state['phase']='verify_home_runtime'
        save()
        activation=HOME_ROOT/'activate_dcu.sh'
        text=activation.read_text()
        text=text.replace('cd "$DCU_WORKSPACE"',
                          'export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"\ncd "$DCU_WORKSPACE"')
        activation.write_text(text)
        probe='''import hashlib,importlib.metadata as m,json,sys,torch
from pathlib import Path
import lerobot,peft,mujoco,transformers
from lerobot.policies.smolvla import modeling_smolvla
print('HOME_RUNTIME:'+json.dumps({'prefix':sys.prefix,'lerobot':lerobot.__file__,'peft':peft.__file__,
 'mujoco':mujoco.__file__,'transformers':transformers.__file__,'torch':torch.__file__,
 'torch_package':m.version('torch'),'torch_file_sha256':hashlib.sha256(Path(torch.__file__).read_bytes()).hexdigest(),
 'flow_matching_source_sha256':hashlib.sha256(Path(modeling_smolvla.__file__).read_bytes()).hexdigest(),
 'hip':torch.version.hip}))
'''
        env={**os.environ,'PYTHONPATH':':'.join(str(WORKSPACE/p) for p in ('sim_vendor','vendor','scripts'))+':'+str(WORKSPACE),
             'XDG_CACHE_HOME':str(HOME_ROOT/'.cache'),'HF_HOME':str(HOME_ROOT/'.cache/dcu/hf'),
             'TMPDIR':str(HOME_ROOT/'.cache/dcu/tmp'),'OMP_NUM_THREADS':'2'}
        run=subprocess.run([str(PROJECT/'venv/bin/python'),'-c',probe],cwd=WORKSPACE,env=env,
                           capture_output=True,text=True,timeout=180)
        (HOME_ROOT/'persistence_runtime_verified_20261024.log').write_text(run.stdout+run.stderr)
        assert run.returncode==0,run.stderr[-2000:]
        runtime=json.loads(next(line for line in run.stdout.splitlines() if line.startswith('HOME_RUNTIME:')).split(':',1)[1])
        assert runtime['prefix']==str(PROJECT/'venv')
        assert all(runtime[key].startswith(str(HOME_ROOT)+'/') for key in ('lerobot','peft','mujoco','transformers'))
        assert runtime['torch_package']=='2.9.0+das.opt1.dtk2604' and runtime['hip']=='6.3.26093'
        assert runtime['torch_file_sha256']=='255687725d48b0a20e742e92955413283877c96c5083269f19b7d6c80a58c2c6'
        assert runtime['flow_matching_source_sha256']=='3bdbaeecbd0dd3908d08507c13ed3517e63d2a653555322e2428066efb77b5f4'
        assert sha(PROJECT/'models/smolvla_base/model.safetensors')=='7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
        for base in (PROJECT,WORKSPACE):
            for directory,dirs,files in os.walk(base,followlinks=False):
                for name in dirs+files:
                    path=Path(directory)/name
                    if path.is_symlink():assert path.resolve().is_relative_to(HOME_ROOT),str(path)
        for name in ('eval_libero_image_fresh_20261024.py','audit_adapters_training_semantics_20261024.py'):
            assert '/root/smolvla' not in (WORKSPACE/'scripts'/name).read_text()
        manifest={}
        source=Path('/root/smolvla')
        for directory,dirs,files in os.walk(source,followlinks=False):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','.pytest_cache') and not (Path(directory)/d).is_symlink()]
            for name in files:
                if name.endswith('.pyc'):continue
                path=Path(directory)/name;relative=path.relative_to(source);copied_path=PROJECT/relative
                manifest[str(relative)]={'source_sha256':sha(path),'persistent_sha256':sha(copied_path),'bytes':path.stat().st_size}
        assert len(manifest)==5781
        (HOME_ROOT/'persistence_source_manifest_20261024.json').write_text(json.dumps(manifest,indent=2))
        state.update(status='completed',phase='completed',runtime=runtime,entrypoint=str(activation),
                     verified_original_project_files=len(manifest),base_model_sha256=sha(PROJECT/'models/smolvla_base/model.safetensors'),
                     external_project_symlinks=False,
                     system_dependencies='Unmodified image Python, DTK drivers and Torch; project packages/models/outputs and future edits in persistent home.')
    except BaseException as error:
        state.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:save()
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
