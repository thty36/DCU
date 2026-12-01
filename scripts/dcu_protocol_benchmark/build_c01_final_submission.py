"""Build the read-only 72.17 C01 release from the previously sealed champion."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import perf_counter


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
NAME = 'C01_Double70_K10_NS10to5_GraspB4_72_17_Final'
SOURCE = ROOT.parent / 'protocol_c01_main70_wrist70_seal_20261119/C01_main70_30_wrist70_30_NS10_5_B4_72_17'
SOURCE_MANIFEST = 'dabebe9fbfb4f723e8119cba054cf38ad64b0b388ac220eea7b72c00d0d1da9e'
ACCEPTANCE = ROOT.parent / 'protocol_c01_overnight_phase2_20261119/main_70_30'
EVIDENCE = {
    'protocol_c01_causal_suite_20261120.json':'0c82346fd1852c73881a80c1865e78894a4de3bf7b697a39a30a4ccd5419ad58',
    'protocol_official_leaderboard_20261118.json':'44ff3b33403e831ec243df01573473132cfbf7083dcb6779fed21fbee092f6c0',
}
CONFIG = {'K':10,'approach_NS':10,'transport_NS':5,'approach_batch':4,'transport_batch':1}
INDEX = ROOT/'status.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    scratch.replace(path)


def copy(source, dest, digest):
    if source.is_symlink() or sha(source) != digest:
        raise RuntimeError(f'File differs from the verified source: {source}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)


def verify_archive(path, expected):
    seen = set()
    with tarfile.open(path,'r|gz') as archive:
        for item in archive:
            if item.isdir() and item.name.startswith(NAME):
                continue
            relative = item.name.removeprefix(NAME+'/')
            if not item.isfile() or relative not in expected or relative in seen or relative == item.name:
                raise RuntimeError(f'Unexpected archive entry {item.name}')
            with archive.extractfile(item) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected[relative]:
                    raise RuntimeError(f'Archive bytes differ for {relative}')
            seen.add(relative)
    if seen != set(expected):
        raise RuntimeError('Compressed archive lacks checked files')


def build(state):
    source_manifest = SOURCE/'seal_manifest.json'
    if sha(source_manifest) != SOURCE_MANIFEST:
        raise RuntimeError('The prior 72.17 seal has changed')
    manifest = read(source_manifest)
    original = manifest['files_sha256']
    size = sum((SOURCE/name).stat().st_size for name in original)
    if shutil.disk_usage(ROOT).free < 2*size + 100_000_000:
        raise RuntimeError('Insufficient disk space for the final directory and compressed archive')
    stage, final = ROOT/(NAME+'.staging'), ROOT/NAME
    archive = ROOT/(NAME+'.tar.gz')
    stage.mkdir()
    for name,digest in original.items():
        if name != 'README.md':
            copy(SOURCE/name,stage/name,digest)
    for name,digest in EVIDENCE.items():
        copy(ROOT/'inputs'/name,stage/'evidence'/name,digest)
    audit = read(stage/'evidence/protocol_c01_causal_suite_20261120.json')
    board = read(stage/'evidence/protocol_official_leaderboard_20261118.json')
    if (audit['status'] != 'complete' or audit['winning_K'] != 10 or audit['ablation']['baseline_mean'] != '72.17'
            or audit['weights']['wrist_sha256'] != manifest['weights']['wrist_fault']
            or board['three_round_groups'][0]['trial'] != 'main_70_30' or board['three_round_groups'][0]['mean'] != '72.17'):
        raise RuntimeError('Archived audit or leaderboard does not describe the selected release')
    shutil.copyfile(ROOT/'submission_entry.py',stage/'submission_entry.py')
    acceptance = read(stage/'evidence/comparison.json')['trials']['main_70_30']
    main = ACCEPTANCE/'main_override.json'
    if read(main) != acceptance['main_override'] or audit['weights']['package_sha256'] != acceptance['package_sha256']:
        raise RuntimeError('The evidence and winning head provenance differ')
    copy(main,stage/'evidence/main_head_override.json',sha(main))
    (stage/'README.md').write_text(
        '# C01 final submission\n\n'
        'Official DCU evaluation, 180 cases, scores 71.5, 72.5, and 72.5, mean 72.17.\n\n'
        'Main-fault adapter uses 0.7 step3100 plus 0.3 step3200. Wrist-fault adapter uses 0.7 C01 wrist plus 0.3 prior300. '
        'Both are premerged, with bundle-relative paths and pinned hashes.\n\n'
        'K=10. Approach and grasp use NS=10 and Batch=4. Transport uses NS=5 and Batch=1. '
        'The evaluated policy and base model are carried over byte for byte.\n\n'
        '```sh\npython -B submission_entry.py --static-check\n'
        'python -B submission_entry.py --verify-only\n'
        'python -B submission_entry.py --output /path/to/new-results-directory\n```\n\n'
        'Evaluation requires the official DCU runtime and LIBERO task assets. Write evaluation output outside this directory. '
        'The evidence directory contains the acceptance outcomes, causal analysis, and official-environment leaderboard.\n',
        encoding='utf-8')
    files = {str(path.relative_to(stage)):sha(path) for path in sorted(stage.rglob('*')) if path.is_file()}
    if any(files[name] != digest for name,digest in original.items() if name != 'README.md'):
        raise RuntimeError('Previously evaluated release bytes differ')
    evaluated = ('evaluate.py','phase_action_ensemble.py','protocol_diagnosis_ablations_20261117/run_ablations.py',
                 'protocol_c01_ns1_three_20261116/diagnose_protocol.py')
    new_manifest = {**manifest,'source_seal_manifest_sha256':SOURCE_MANIFEST,'configuration':CONFIG,
                    'entrypoint':'submission_entry.py','evaluated_source_sha256':{name:original[name] for name in evaluated},
                    'technical_evidence_sha256':EVIDENCE,'files_sha256':files}
    write(stage/'seal_manifest.json',new_manifest)
    command = [sys.executable,'-B',str(stage/'submission_entry.py')]
    started = perf_counter()
    static = json.loads(subprocess.check_output([*command,'--static-check'],text=True))
    static['seconds'] = round(perf_counter()-started,3)
    state.update(status='compressing',static_check=static)
    write(INDEX,state)

    with (ROOT/'runtime_verify.log').open('x') as log:
        subprocess.run(['bash','-c','set -e; source "$1"; exec python -B "$2" --verify-only',
                        'bash',str(HOME/'activate_dcu.sh'),str(stage/'submission_entry.py')],
                       check=True,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    seal = sha(stage/'seal_manifest.json')
    if f'seal_manifest_sha256 {seal}' not in (ROOT/'runtime_verify.log').read_text():
        raise RuntimeError('Official runtime did not confirm the final inventory')
    for item in stage.rglob('*'):
        item.chmod(0o555 if item.is_dir() else 0o444)
    stage.chmod(0o555)
    temporary = archive.with_suffix('.gz.part')
    with tarfile.open(temporary,'x:gz',compresslevel=3) as target:
        target.add(stage,arcname=NAME)
    verify_archive(temporary,{**files,'seal_manifest.json':seal})
    stage.rename(final)
    temporary.rename(archive)
    archive.chmod(0o444)
    digest = sha(archive)
    checksums = ROOT/'SHA256SUMS'
    checksums.write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    checksums.chmod(0o444)
    state.update(status='complete',directory=str(final),archive=str(archive),archive_bytes=archive.stat().st_size,
                 archive_sha256=digest,manifest_sha256=seal,files=len(files)+1,entrypoint='submission_entry.py',
                 scores=manifest['scores'],mean=manifest['mean'],cases=manifest['cases'],configuration=CONFIG,
                 runtime_verify_only='pass',archive_member_hashes='pass',evidence=EVIDENCE)


def main():
    state = {'status':'building'}
    write(INDEX,state)
    try:
        build(state)
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        write(INDEX,state)


if __name__ == '__main__':
    main()
