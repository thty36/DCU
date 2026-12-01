"""Copy the image project into persistent home and prepare future home-only work.

Sources and running evaluation are never modified. Platform Python/DTK/Torch
remain image-provided; project packages, models, launchers and caches live in home.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

HOME_ROOT = Path('/public/home/xdzs2026_b0154')
SOURCE = Path('/root/smolvla')
TARGET = HOME_ROOT / 'smolvla'
BASELINE = HOME_ROOT / 'dcu_baseline_test_20261024'
WORKSPACE = HOME_ROOT / 'dcu_workspace'
STATE = HOME_ROOT / 'persistence_migration_20261024.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    assert HOME_ROOT.is_dir() and TARGET.parent == WORKSPACE.parent == HOME_ROOT
    assert not TARGET.exists() and not WORKSPACE.exists() and not STATE.exists(), 'Preserve existing work'
    assert shutil.disk_usage(HOME_ROOT).free > 5*1024**3
    state = {'status': 'running', 'phase': 'copy_image_project', 'source': str(SOURCE),
             'persistent_project': str(TARGET), 'future_workspace': str(WORKSPACE),
             'started_at': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
             'source_modified': False, 'running_evaluation_modified': False,
             'files_verified': 0, 'source_bytes_verified': 0, 'rewritten_files': []}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temp = STATE.with_suffix('.json.tmp')
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(STATE)

    save()
    try:
        shutil.copytree(SOURCE, TARGET, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.pyc'))
        # Rewrite internal links to their copied home targets. External Python
        # file links are materialized; system runtime is still supplied by image.
        for directory, dirs, files in os.walk(TARGET, followlinks=False):
            for name in dirs + files:
                copied = Path(directory) / name
                if not copied.is_symlink():
                    continue
                original = SOURCE / copied.relative_to(TARGET)
                resolved = original.resolve(strict=True)
                copied.unlink()
                if resolved.is_relative_to(SOURCE):
                    destination = TARGET / resolved.relative_to(SOURCE)
                    copied.symlink_to(os.path.relpath(destination, copied.parent), target_is_directory=resolved.is_dir())
                elif resolved.is_file():
                    shutil.copy2(resolved, copied)
                else:
                    raise RuntimeError(f'Unreviewed external directory link: {original}')
        state['phase'] = 'verify_copied_project'
        save()
        copied_manifest = {}
        for directory, dirs, files in os.walk(SOURCE, followlinks=False):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', '.pytest_cache') and not (Path(directory)/d).is_symlink()]
            for name in files:
                if name.endswith('.pyc'):
                    continue
                original = Path(directory) / name
                relative = original.relative_to(SOURCE)
                copied = TARGET / relative
                before = sha(original)
                assert sha(copied) == before, str(relative)
                copied_manifest[str(relative)] = {'bytes': original.stat().st_size, 'source_sha256': before}
                state['files_verified'] += 1
                state['source_bytes_verified'] += original.stat().st_size
                if state['files_verified'] % 500 == 0:
                    save()
        assert sha(TARGET/'models/smolvla_base/model.safetensors') == '7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
        # Relocate launchers and editable package pointers, not package code or
        # platform Torch. Preserve a manifest of every textual path adjustment.
        candidates = [p for p in TARGET.iterdir() if p.is_file() and p.suffix in ('.py', '.sh')]
        candidates += [p for p in (TARGET/'venv/bin').iterdir() if p.is_file()]
        candidates += list((TARGET/'venv/lib').rglob('*.pth')) + list((TARGET/'venv/lib').rglob('*.egg-link'))
        for path in candidates:
            try:
                text = path.read_text(encoding='utf-8')
            except (UnicodeError, OSError):
                continue
            if str(SOURCE) not in text:
                continue
            old = sha(path)
            path.write_text(text.replace(str(SOURCE), str(TARGET)), encoding='utf-8')
            state['rewritten_files'].append({'path': str(path.relative_to(HOME_ROOT)),
                                             'before_sha256': old, 'after_sha256': sha(path)})
        state['phase'] = 'prepare_home_workspace'
        save()
        def workspace_ignore(directory, names):
            ignored = {name for name in names if name in ('__pycache__', '.pytest_cache') or name.endswith('.pyc')}
            if Path(directory) == BASELINE:
                ignored.update({'models', 'results', 'adapter_audit_training_semantics_20261024'} & set(names))
            return ignored
        shutil.copytree(BASELINE, WORKSPACE, symlinks=False, ignore=workspace_ignore)
        (WORKSPACE/'models').mkdir()
        for name in ('smolvla_base', 'SmolVLM2-500M-Video-Instruct'):
            (WORKSPACE/'models'/name).symlink_to(TARGET/'models'/name, target_is_directory=True)
        (WORKSPACE/'results').mkdir()
        # The old report and all running source remain untouched in BASELINE.
        # Only copied future source is changed to persistent model paths.
        for path in (WORKSPACE/'scripts').glob('*.py'):
            text = path.read_text()
            changed = text.replace('/root/smolvla/models/', str(TARGET/'models') + '/')
            if changed != text:
                old = sha(path)
                path.write_text(changed)
                state['rewritten_files'].append({'path': str(path.relative_to(HOME_ROOT)),
                                                 'before_sha256': old, 'after_sha256': sha(path)})
        original_config = json.loads((BASELINE/'libero_config/config.yaml').read_text())
        relocated = {key: value.replace(str(BASELINE), str(WORKSPACE)) for key, value in original_config.items()}
        (WORKSPACE/'libero_config/config.yaml').write_text(json.dumps(relocated))
        original_runtime = json.loads((WORKSPACE/'runtime_manifest.json').read_text())
        (WORKSPACE/'original_runtime_manifest.json').write_text(json.dumps(original_runtime, indent=2))
        new_runtime = {'derived_from': str(BASELINE/'runtime_manifest.json'), 'purpose': 'persistent_home_paths',
                       'files': {relative: {'bytes': (WORKSPACE/relative).stat().st_size, 'sha256': sha(WORKSPACE/relative)}
                                 for relative in original_runtime['files']}}
        (WORKSPACE/'runtime_manifest.json').write_text(json.dumps(new_runtime, indent=2))
        cache = HOME_ROOT/'.cache/dcu'
        for name in ('hf', 'torch', 'inductor', 'triton', 'numba', 'matplotlib', 'tmp'):
            (cache/name).mkdir(parents=True, exist_ok=True)
        activation = f'''#!/usr/bin/env bash
source {TARGET}/env.sh
source {TARGET}/venv/bin/activate
export DCU_WORKSPACE={WORKSPACE}
export DCU_MODELS_ROOT={TARGET}/models
export PYTHONPATH="$DCU_WORKSPACE/sim_vendor:$DCU_WORKSPACE/vendor:$DCU_WORKSPACE/scripts:$DCU_WORKSPACE"
export LIBERO_CONFIG_PATH="$DCU_WORKSPACE/libero_config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME={HOME_ROOT}/.cache
export HF_HOME={cache}/hf TORCH_HOME={cache}/torch
export TORCHINDUCTOR_CACHE_DIR={cache}/inductor TRITON_CACHE_DIR={cache}/triton
export NUMBA_CACHE_DIR={cache}/numba MPLCONFIGDIR={cache}/matplotlib TMPDIR={cache}/tmp
cd "$DCU_WORKSPACE"
'''
        (HOME_ROOT/'activate_dcu.sh').write_text(activation)
        env = {**os.environ, 'PYTHONPATH': ':'.join(str(WORKSPACE/p) for p in ('sim_vendor','vendor','scripts'))+':'+str(WORKSPACE),
               'XDG_CACHE_HOME': str(HOME_ROOT/'.cache'), 'HF_HOME': str(cache/'hf'), 'TMPDIR': str(cache/'tmp')}
        probe = '''import hashlib,importlib.metadata as m,json,sys,torch
from pathlib import Path
import lerobot,peft,mujoco,transformers
from lerobot.policies.smolvla import modeling_smolvla
print('HOME_RUNTIME:'+json.dumps({'prefix':sys.prefix,'lerobot':lerobot.__file__,'peft':peft.__file__,
 'mujoco':mujoco.__file__,'transformers':transformers.__file__,'torch':torch.__file__,
 'torch_package':m.version('torch'),'torch_file_sha256':hashlib.sha256(Path(torch.__file__).read_bytes()).hexdigest(),
 'flow_matching_source_sha256':hashlib.sha256(Path(modeling_smolvla.__file__).read_bytes()).hexdigest(),
 'hip':torch.version.hip}))
'''
        run = subprocess.run([str(TARGET/'venv/bin/python'), '-c', probe], cwd=WORKSPACE, env=env,
                             capture_output=True, text=True, timeout=180)
        (HOME_ROOT/'persistence_runtime_probe.log').write_text(run.stdout + run.stderr)
        assert run.returncode == 0, run.stderr[-2000:]
        line = next(line for line in run.stdout.splitlines() if line.startswith('HOME_RUNTIME:'))
        runtime = json.loads(line.split(':', 1)[1])
        assert runtime['prefix'] == str(TARGET/'venv')
        assert all(runtime[name].startswith(str(HOME_ROOT)+'/') for name in ('lerobot','peft','mujoco','transformers'))
        assert runtime['torch_package'] == '2.9.0+das.opt1.dtk2604' and runtime['hip'] == '6.3.26093'
        assert runtime['flow_matching_source_sha256'] == '3bdbaeecbd0dd3908d08507c13ed3517e63d2a653555322e2428066efb77b5f4'
        assert runtime['torch_file_sha256'] == '255687725d48b0a20e742e92955413283877c96c5083269f19b7d6c80a58c2c6'
        for base in (TARGET, WORKSPACE):
            for directory, dirs, files in os.walk(base, followlinks=False):
                for name in dirs + files:
                    path = Path(directory)/name
                    if path.is_symlink():
                        assert path.resolve().is_relative_to(HOME_ROOT), str(path)
        for relative, item in copied_manifest.items():
            path = TARGET/relative
            item['persistent_sha256'] = sha(path)
            item['rewritten'] = item['persistent_sha256'] != item['source_sha256']
        (HOME_ROOT/'persistence_source_manifest_20261024.json').write_text(json.dumps(copied_manifest, indent=2))
        state.update(status='completed', phase='completed', runtime=runtime,
                     entrypoint=str(HOME_ROOT/'activate_dcu.sh'), external_project_symlinks=False,
                     platform_runtime_note='System Python, DTK drivers and Torch are immutable image dependencies; no system modifications made.')
    except BaseException as error:
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        save()
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
