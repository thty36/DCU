"""Run three consecutive fresh-process rounds of an already evaluated frozen candidate."""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TRAINED_WRIST = ROOT.name.startswith('protocol_wrist_grasp_three_')
CANDIDATE = 'wrist_grasp' if TRAINED_WRIST else 'c01_ns1'
CONFIRMED = (ROOT.parent / 'protocol_phase_scoring_20261117/wrist_grasp' if TRAINED_WRIST else
             ROOT.parent / 'protocol_diagnosis_confirm_20261116')
PACKAGE = ROOT.parent / 'protocol_comparison_20261115/submission'
INDEX = ROOT / 'comparison.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def runtime():
    import mujoco
    import robosuite
    import torch

    return {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'hip': torch.version.hip,
            'robosuite': robosuite.__version__, 'mujoco': mujoco.__version__, 'python': sys.version.split()[0],
            'dependencies': {name: metadata.version(name) for name in
                             ('lerobot', 'numpy', 'gymnasium', 'peft', 'transformers')}}


def run_round(directory):
    import diagnose_protocol as engine

    freeze = json.loads((ROOT / 'package_manifest.json').read_text())
    environment = runtime()
    if environment != freeze['environment']:
        raise RuntimeError('Runtime differs from frozen configuration')
    save(directory / 'execution.json', {'pid': os.getpid(), 'runtime': environment})
    engine.ROOT = directory
    engine.main()


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    if INDEX.exists():
        raise RuntimeError('Formal run already launched; preserve existing results')
    accepted = json.loads((CONFIRMED / 'diagnosis.json').read_text())
    if accepted['status'] != 'complete' or len(accepted['results']) != 60 or accepted['diagnostic_only']:
        raise RuntimeError('No completed confirmation run for this candidate')
    sources = {'diagnose_protocol.py': CONFIRMED.parent / 'diagnose_protocol.py' if TRAINED_WRIST else
               CONFIRMED / 'diagnose_protocol.py', 'confirmation.json': CONFIRMED / 'confirmation.json'}
    extra = []
    if TRAINED_WRIST:
        provenance = json.loads((CONFIRMED.parent / 'comparison.json').read_text())
        selection = provenance['results'][CANDIDATE]
        if provenance['status'] != 'complete' or not selection['passes_gate'] or selection['report_sha256'] != sha(CONFIRMED/'diagnosis.json'):
            raise RuntimeError('Wrist candidate did not pass the audited 60-case screen')
        override = json.loads((CONFIRMED/'head_override.json').read_text())
        if override != accepted['head_override'] or override['trained_sha256'] != selection['trained_sha256']:
            raise RuntimeError('Screened wrist adapter identity changed')
        sources['head_override.json'] = CONFIRMED/'head_override.json'
        for name, digest in override['files_sha256'].items():
            source = CONFIRMED/'trained_head'/name
            if sha(source) != digest:
                raise RuntimeError(f'Screened trained file changed: {name}')
            sources[f'trained_head/{name}'] = source
        extra = [key for key in sources if key not in ('diagnose_protocol.py', 'confirmation.json')]
    for name, field in [('diagnose_protocol.py', 'source_sha256'), ('confirmation.json', 'confirmation_sha256')]:
        if sha(sources[name]) != accepted[field]:
            raise RuntimeError(f'Confirmed configuration changed: {name}')
    for name, source in sources.items():
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    base_hash = sha(PACKAGE / 'manifest.json')
    if accepted['package_sha256'] != base_hash:
        raise RuntimeError('Frozen base package differs from confirmation')
    files = {name: sha(ROOT / name) for name in (*sources, Path(__file__).name)}
    manifest = ROOT / 'package_manifest.json'
    save(manifest, {'created_at': now(), 'files_sha256': files, 'base_package_sha256': base_hash,
                    'environment': runtime(), 'settings': json.loads((ROOT / 'confirmation.json').read_text()),
                    'rounds': 3, 'official_cases_per_round': 60})
    manifest_sha = sha(manifest)
    state = {'status': 'running', 'package_sha256': manifest_sha, 'base_package_sha256': base_hash,
             'started_at': now(), 'rounds': [], 'supervisor_pid': os.getpid()}
    save(INDEX, state)
    lock_fd = int(os.environ['DCU_COMPARISON_LOCK_FD'])
    try:
        for ordinal in (1, 2, 3):
            directory = ROOT / f'round_{ordinal}'
            directory.mkdir(exist_ok=False)
            shutil.copy2(ROOT / 'confirmation.json', directory / 'confirmation.json')
            for name in extra:
                dest = directory/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT/name, dest)
            state['active'] = directory.name
            save(INDEX, state)
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', __file__, '--round', directory.name],
                               check=True, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            report_path = directory / 'diagnosis.json'
            report = json.loads(report_path.read_text())
            execution = json.loads((directory / 'execution.json').read_text())
            if (report['status'] != 'complete' or len(report['results']) != 60 or report['package_sha256'] != base_hash
                    or report['confirmation_sha256'] != files['confirmation.json']
                    or report['source_sha256'] != files['diagnose_protocol.py']):
                raise RuntimeError(f'Incomplete or inconsistent round {ordinal}')
            if sha(manifest) != manifest_sha or any(sha(ROOT / name) != digest for name, digest in files.items()):
                raise RuntimeError('Frozen package changed during evaluation')
            score = report['scores'][CANDIDATE]
            state['rounds'].append({'round': ordinal, 'evaluation_pid': execution['pid'],
                **score, 'report_sha256': sha(report_path), 'cases': 60})
            save(INDEX, state)
        values = [Decimal(str(row['score'])) for row in state['rounds']]
        state.update(status='complete', active=None, finished_at=now(), minimum=float(min(values)),
                     maximum=float(max(values)), mean=f'{(sum(values)/3).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP):.2f}')
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        save(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--round' and sys.argv[2] in ('round_1', 'round_2', 'round_3'):
        run_round(ROOT / sys.argv[2])
    else:
        main()
