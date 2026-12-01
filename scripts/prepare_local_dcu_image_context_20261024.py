"""Prepare a self-contained offline Docker build from the verified snapshot."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'backups/local_image_20261024'
BASE='appstore.scnet.cn:5000/aihub/dcu/xdzs2026_b0127/smolvla_hdu:2.9.0-ubuntu22.04-dtk26.04-py3.11-devel'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-only',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data_tar=OUT/'task2_training_data.tar'
    if not data_tar.exists():
        source=ROOT/'outputs/dcu_wrist_train_20261024/transfer/task2_training_data.zip'
        assert sha(source)=='aaffe53651e2d442fae1739cec38d5297a6d48fe6ad7d15454c838156245a7fd'
        with zipfile.ZipFile(source) as z,tarfile.open(data_tar.with_suffix('.tar.part'),'x') as tar:
            for item in z.infolist():
                name=PurePosixPath(item.filename)
                assert not name.is_absolute() and '..' not in name.parts
                if item.is_dir():continue
                blob=z.read(item)
                info=tarfile.TarInfo(item.filename);info.size=len(blob);info.mode=0o644
                tar.addfile(info,io.BytesIO(blob))
        data_tar.with_suffix('.tar.part').rename(data_tar)
    if args.data_only:
        print(json.dumps({'data_tar':str(data_tar),'bytes':data_tar.stat().st_size}));return
    archive=OUT/'runtime_snapshot.tar.gz'
    assert sha(archive)=='a1e801328d5f6f71327e67dfd0e9c5c07ebd5d9ee05240819693e08c2dbee254'
    with tarfile.open(archive,'r:gz') as tar:
        manifest=tar.extractfile('image_snapshot_manifest.json').read()
    assert hashlib.sha256(manifest).hexdigest()=='300e748fce23bd2fd2a5c863dc4140a50e3ab74430229583293650fe52dd7ae1'
    (OUT/'image_snapshot_manifest.json').write_bytes(manifest)
    dockerfile=f'''FROM {BASE}
USER root
COPY restore_base.py /usr/local/bin/dcu-restore-base.py
RUN python3 /usr/local/bin/dcu-restore-base.py
ADD runtime_snapshot.tar.gz /public/home/xdzs2026_b0154/
ADD task2_training_data.tar /public/home/xdzs2026_b0154/dcu_workspace/data/libero/
COPY verify_image.py /usr/local/bin/dcu-verify-snapshot.py
COPY --chmod=755 enter_saved_environment.sh /usr/local/bin/dcu-saved-environment
COPY project_tools/ /opt/dcu_backup_tools/
ENV LD_LIBRARY_PATH=/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/rocm_smi/lib:${{LD_LIBRARY_PATH}}
ENV DCU_DATASET_ROOT=/public/home/xdzs2026_b0154/dcu_workspace/data/libero
WORKDIR /public/home/xdzs2026_b0154/dcu_workspace
LABEL dcu.snapshot.date="2026-10-24" dcu.snapshot.training_step="300"
ENTRYPOINT ["/usr/local/bin/dcu-saved-environment"]
CMD ["/bin/bash", "--noprofile", "--norc"]
'''
    (OUT/'Dockerfile').write_text(dockerfile,encoding='utf-8')
    (OUT/'.dockerignore').write_text('*\n!Dockerfile\n!runtime_snapshot.tar.gz\n!task2_training_data.tar\n!restore_base.py\n!verify_image.py\n!enter_saved_environment.sh\n!project_tools/\n!project_tools/**\n',encoding='utf-8')
    tools=OUT/'project_tools';tools.mkdir(exist_ok=True)
    sources=list((ROOT/'scripts').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'handoff/remote').glob('*.py'))
    sources+=[ROOT/'README.md',ROOT/'handoff/COURSE_CONFIG_REVIEW_20261024.md',
              ROOT/'handoff/PERSISTENT_HOME_AND_EVALUATION_20261024.md',ROOT/'handoff/TEST_ACCOUNT_B0154_20261024.md']
    tool_manifest={}
    for source in sources:
        relative=source.relative_to(ROOT);destination=tools/relative
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
        tool_manifest[relative.as_posix()]=sha(destination)
    course=Path('D:/实验室/DCU/校内赛环境配置-实力流程2')
    for name in ('smolvla_course_code.zip','离线镜像使用流程--蔡.md','新账号实操流程.md'):
        destination=tools/'course_reference'/name;destination.parent.mkdir(exist_ok=True)
        shutil.copy2(course/name,destination);tool_manifest[destination.relative_to(tools).as_posix()]=sha(destination)
    (tools/'manifest.json').write_text(json.dumps(tool_manifest,indent=2),encoding='utf-8')
    (OUT/'restore_base.py').write_text('''import hashlib,shutil
from pathlib import Path
src=Path('/root/smolvla/models/smolvla_base/model.safetensors')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
root=Path('/public/home/xdzs2026_b0154')
dst=root/'smolvla/models/smolvla_base/model.safetensors';dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
for name in ('hf','torch','inductor','triton','numba','matplotlib','tmp'):(root/'.cache/dcu'/name).mkdir(parents=True,exist_ok=True)
''',encoding='utf-8')
    (OUT/'enter_saved_environment.sh').write_text('''#!/usr/bin/env bash
set -e
source /public/home/xdzs2026_b0154/activate_dcu.sh
exec "$@"
''',encoding='utf-8',newline='\n')
    (OUT/'verify_image.py').write_text('''import hashlib,importlib.metadata as metadata,json,os
from pathlib import Path
root=Path('/public/home/xdzs2026_b0154')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
m=json.loads((root/'image_snapshot_manifest.json').read_text())
for name,item in m['files'].items():
 p=root/name
 if item['type']=='symlink':assert p.is_symlink() and os.readlink(p)==item['target'],name
 else:assert p.is_file() and p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],name
assert sha(Path(m['base_reuse']['destination']))==m['base_reuse']['sha256']
data=root/'dcu_workspace/data/libero';d=json.loads((data/'task2_training_manifest.json').read_text())
for name,item in d['files'].items():
 p=data/name;assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],name
import torch,lerobot,peft,mujoco,transformers
from safetensors.torch import load_file
ready=json.loads((root/'persistence_ready_20261024.json').read_text())
assert sha(Path(torch.__file__))==ready['runtime']['torch_file_sha256']
for c in m['source_job_snapshot']['checkpoints']:
 p=Path(c['path'])/'adapter_model.safetensors';assert sha(p)==c['sha256']
 tensors=load_file(str(p));assert len(tensors)==234 and all(torch.isfinite(v).all() for v in tensors.values())
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('lerobot/libero',root=data,revision=d['revision'],episodes=d['episodes'],video_backend='pyav')
assert len(ds)==9990 and {int(x) for x in ds.hf_dataset.with_format(None)['task_index']}=={2}
sample=ds[0];assert tuple(sample['observation.state'].shape)==(8,) and tuple(sample['action'].shape)==(7,)
print(json.dumps({'status':'passed','scope':'offline file hashes, imports, adapter tensors and real dataset decoding; CPU only',
 'snapshot_files':len(m['files']),'training_frames':len(ds),'checkpoint_steps':[c['step'] for c in m['source_job_snapshot']['checkpoints']],
 'torch':metadata.version('torch'),'hip':torch.version.hip,'accelerator_available':torch.cuda.is_available()}))
''',encoding='utf-8')
    print(json.dumps({'prepared':str(OUT),'snapshot_files':len(json.loads(manifest)['files']),
                      'base':BASE,'tag':'dcu-smolvla-local:backup-20261025-step300'}))


if __name__=='__main__':main()
