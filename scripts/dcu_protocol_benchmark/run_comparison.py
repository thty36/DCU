"""Freeze one comparison bundle, then run and score each candidate serially."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
WORKSPACE = HOME / 'dcu_workspace'
PACKAGE = ROOT / 'submission'
LEGACY = 'dual_legacy_eval_20261025.py'
RUNTIME_FILES = (LEGACY, 'camera_health_policy.py', 'dual_adapter_loading.py', 'action_sampling_policy.py',
                 'grasp_recovery.py', 'gripper_hysteresis.py', 'software_render_context.py', 'vision_position_compat.py')
BASE_MODEL = 'smolvla_base'
BACKBONE = 'SmolVLM2-500M-Video-Instruct'
BASE_SHA = '7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
STATE = ROOT / 'comparison.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(state):
    state['updated_at'] = now()
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
    temporary.replace(STATE)


def verify_package():
    manifest = PACKAGE / 'manifest.json'
    files = json.loads(manifest.read_text())['files_sha256']
    for name, digest in files.items():
        if sha(PACKAGE / name) != digest:
            raise RuntimeError(f'Package changed: {name}')
    return sha(manifest)


def prepare(config):
    staged = ROOT / 'submission.staging'
    scripts = staged / 'scripts'
    scripts.mkdir(parents=True, exist_ok=False)
    for name in ('protocol.py', 'run_model.py'):
        shutil.copy2(ROOT / name, scripts / name)
    for name in ('candidates.json', 'cases60.csv', 'run_comparison.py'):
        shutil.copy2(ROOT / name, staged / name)
    for name in RUNTIME_FILES:
        shutil.copy2(WORKSPACE / 'scripts' / name, scripts / name)
    # Use the frozen local base and processor backbone in the audited legacy loaders.
    legacy = scripts / LEGACY
    code = legacy.read_text()
    for model in (BASE_MODEL, BACKBONE):
        literal = json.dumps(str(HOME / 'smolvla/models' / model))
        if literal not in code:
            raise RuntimeError(f'Legacy loader missing expected reference: {model}')
        code = code.replace(literal, f'str(PROJECT_ROOT / "models" / "{model}")')
    compile(code, str(legacy), 'exec')
    legacy.write_text(code)
    for model in (BASE_MODEL, BACKBONE):
        shutil.copytree(HOME / 'smolvla/models' / model, staged / 'models' / model,
                        ignore=shutil.ignore_patterns('.cache', '.git', '__pycache__'))
    if sha(staged / 'models' / BASE_MODEL / 'model.safetensors') != BASE_SHA:
        raise RuntimeError('Base model differs from historical checkpoint')
    for head, record in config['heads'].items():
        source = HOME / record['path']
        dest = staged / 'heads' / head
        dest.mkdir(parents=True)
        for file in source.iterdir():
            if file.is_file() and file.suffix in ('.json', '.safetensors'):
                shutil.copy2(file, dest / file.name)
        if sha(dest / 'adapter_model.safetensors') != record['sha256']:
            raise RuntimeError(f'Historical adapter checksum mismatch: {head}')
        for name in ('config.json', 'adapter_config.json', 'policy_preprocessor.json', 'policy_postprocessor.json'):
            if not (dest / name).is_file():
                raise RuntimeError(f'Missing {name} for {head}')
    files = {str(path.relative_to(staged)): sha(path) for path in sorted(staged.rglob('*')) if path.is_file()}
    (staged / 'manifest.json').write_text(json.dumps({'created_at': now(), 'files_sha256': files,
        'configuration': {'K': 10, 'flow_matching_steps': 10, 'routing': 'camera/state at decision boundaries only',
                          'model_internal_fault_view': 'zero if detected', 'empty_grasp_recovery': False}}, indent=2) + '\n')
    staged.rename(PACKAGE)


def run(state):
    config = json.loads((ROOT / 'candidates.json').read_text())
    if not PACKAGE.exists():
        prepare(config)
    digest = verify_package()
    if state.get('package_sha256', digest) != digest:
        raise RuntimeError('Original comparison package has changed')
    state.update(status='evaluating', package_sha256=digest, candidates=list(config['candidates']))
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    lock_fd = int(os.environ['DCU_COMPARISON_LOCK_FD'])
    for candidate in config['candidates']:
        report_path = results / f'{candidate}.json'
        if candidate in state['results']:
            if sha(report_path) != state['results'][candidate]['report_sha256']:
                raise RuntimeError(f'Completed report changed: {candidate}')
            continue
        state.update(active=candidate, active_report=str(report_path))
        save(state)
        with (results / f'{candidate}.log').open('a') as log:
            print('MODEL_START', candidate, now(), file=log, flush=True)
            result = subprocess.run([sys.executable, '-u', str(PACKAGE / 'scripts/run_model.py'), candidate, str(report_path)],
                                    cwd=PACKAGE, stdout=log, stderr=subprocess.STDOUT, check=False,
                                    pass_fds=(lock_fd,),
                                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        if result.returncode:
            raise RuntimeError(f'{candidate} exited {result.returncode}; review its log')
        report = json.loads(report_path.read_text())
        if (report['status'] != 'complete' or len(report['cases']) != 60 or report['package_sha256'] != digest
                or report['score'] != 2 * report['C'] + 1.5 * (report['M'] + report['W'])):
            raise RuntimeError(f'Invalid result for {candidate}')
        if state.get('environment', report['environment']) != report['environment']:
            raise RuntimeError('Environment changed between candidate runs')
        if verify_package() != digest:
            raise RuntimeError('Package manifest changed during evaluation')
        state['environment'] = report['environment']
        state['results'][candidate] = {key: report[key] for key in ('C', 'M', 'W', 'score')}
        state['results'][candidate].update(report_sha256=sha(report_path), cases=60)
        save(state)
    state.update(status='complete', active=None, active_report=None, finished_at=now())
    state['ranking'] = sorted(state['results'], key=lambda name: -state['results'][name]['score'])
    save(state)


if __name__ == '__main__':
    state = json.loads(STATE.read_text()) if STATE.exists() else {'started_at': now(), 'results': {}}
    if state.get('status') == 'complete':
        raise SystemExit('This comparison is already complete')
    state.update(status='preparing', supervisor_pid=os.getpid())
    state.pop('error', None)
    save(state)
    try:
        run(state)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        save(state)
        raise
