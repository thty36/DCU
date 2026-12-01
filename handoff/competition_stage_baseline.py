"""Verify and stage the prepared baseline in a new Linux account directory.

No network, no model process, no package installation, no existing-directory
overwrite. --verify-only also runs on Windows before transfer.
"""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import sys
import zipfile


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def extract(archive,target):
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            relative=PurePosixPath(entry.filename)
            assert not relative.is_absolute() and '..' not in relative.parts and '\\' not in entry.filename
            assert (entry.external_attr>>16)&0o170000 != 0o120000,'Archive symlink rejected'
            assert (target/entry.filename).resolve().is_relative_to(target.resolve())
        zipped.extractall(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--target',type=Path)
    parser.add_argument('--account-label',default='competition_account_not_yet_recorded')
    parser.add_argument('--base-model',type=Path,default=Path('/root/smolvla/models/smolvla_base'))
    parser.add_argument('--vlm',type=Path,default=Path('/root/smolvla/models/SmolVLM2-500M-Video-Instruct'))
    args=parser.parse_args()
    transfer=Path(__file__).resolve().parent
    manifest=json.loads((transfer/'transfer_manifest.json').read_text(encoding='utf-8'))
    for relative,record in manifest['files'].items():
        path=transfer/relative
        assert path.resolve().is_relative_to(transfer)
        assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],relative
    print(json.dumps({'transfer_files_verified':len(manifest['files']),
        'classification':manifest['classification'],'competition_account_identity_verified_by_file_check':False}),flush=True)
    if args.verify_only:return
    if sys.platform!='linux' or args.target is None or not args.target.is_absolute():
        parser.error('Staging requires Linux and a new absolute --target; use --verify-only on Windows')
    target=args.target.resolve()
    assert not target.exists(),'Choose a new target; existing work is never overwritten'
    assert args.base_model.is_dir() and args.vlm.is_dir()
    assert sha(args.base_model/'model.safetensors')==manifest['base_model_sha256']
    target.mkdir(parents=True,exist_ok=False)
    for filename in ('baseline_runtime.zip','simulation_assets.zip','simulation_wheels.zip'):
        extract(transfer/filename,target)
    runtime=json.loads((target/'runtime_manifest.json').read_text())
    for relative,record in runtime['files'].items():
        path=target/relative
        assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],relative
    for record in json.loads((target/'simulation_manifest.json').read_text())['files']:
        assert sha(target/record['path'])==record['sha256']
    wheels=json.loads((target/'simulation_wheels_manifest.json').read_text())
    for record in wheels['files']:
        assert sha(target/'sim_wheels'/record['filename'])==record['sha256']
    models=target/'models'
    models.mkdir(exist_ok=False)
    (models/'smolvla_base').symlink_to(args.base_model.resolve(),target_is_directory=True)
    config=target/'libero_config'
    config.mkdir(exist_ok=False)
    inner=target/'sim_vendor/libero/libero'
    (config/'config.yaml').write_text(json.dumps({'benchmark_root':str(inner),
        'bddl_files':str(inner/'bddl_files'),'init_states':str(inner/'init_files'),
        'assets':str(inner/'assets'),'datasets':str(target/'unused_datasets')}),encoding='utf-8')
    result={'status':'files_verified_and_staged_no_models_started','account_label':args.account_label,
        'target':str(target),'base_model_sha256':manifest['base_model_sha256'],
        'packages_installed':False,'model_started':False,'training_performed':False,
        'competition_score':None,'classification':'runnable_reference_baseline_not_final_qualified_model'}
    (target/'staging_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
