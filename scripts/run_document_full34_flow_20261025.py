"""Run the user's original course scripts with 34 episodes and 1000 updates.

This controller records and checks each documented step. It uses the course
environment, starts from the official base, and does not load an older adapter.
"""
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback


HOME = Path('/public/home/xdzs2026_b0154')
COURSE = HOME / 'smolvla_start'
SOURCE_DATA = HOME / 'dcu_workspace/data/libero'
NAME = 'document_full34_1000_20261025_01'
RECORD = COURSE / 'document_runs' / NAME
SOURCE_SHA = {
    'env.sh': '685aba122f8938796e8812496fdc76bbe716fc90859490bf9a09cfef5f75efc0',
    'check_env.py': '7881064c4c39d696a2f83f629b0556ab479040e55c2303b5db707148a8b4585c',
    'train_experiment.sh': 'c818cec29351da17ce429ad56f0d6d5d3537a910ddf5b6385f9b1ad4e0ca5937',
    'prepare_training_subset.py': '79bf6c3e1e4c8622184be3d08b647aa4e324b6521e1f2e00db96c87e8bc13516',
    'prepare_sim.py': '95e6dfe7b1296e5d60d4bb246431a0f777283198905cbfcb2085301570b57be5',
    'eval_smoke.sh': '5356ff29c004bd32c92ee5410eb316009239b0cf98ccce4e25c7222bb4b393db',
    'show_result.py': 'cda062ca41c8db9032750b447d28a4b43b4c138a38160601e5c54590df1e388c',
    'download_assets.py': '8abcc0e4a4d7d11e8eec471a4a5dd137e0ab2497e06a2d049c96b022a1c89b53',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tail(path, size=18000):
    if not path.exists():
        return ''
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode('utf-8', errors='replace')


def main():
    import fcntl
    lock = (HOME / 'dcu_workspace/.dcu_model_task.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            parts = (p / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        names = [Path(x.decode(errors='replace')).name for x in parts]
        hits = [n for n in names if len(n) < 160 and not any(c.isspace() for c in n)
                and any(t in n for t in ('eval_libero', 'lerobot-train', 'lerobot-eval',
                    'lerobot_train', 'lerobot_eval', 'train_experiment', 'train_dcu',
                    'train_fault', 'audit_adapters'))]
        if hits:
            raise RuntimeError(f'Another model process exists: {p.name}, {hits}')
    RECORD.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'phase': 'step1_verify_code', 'pid': os.getpid(),
             'started_at': datetime.now(timezone.utc).isoformat(), 'record': str(RECORD),
             'controller_sha256': sha(Path(__file__)), 'stages': [],
             'recipe': {'base_model': 'lerobot/smolvla_base', 'steps': 1000,
                        'batch_size': 1, 'lora_r': 8, 'learning_rate': 1e-4,
                        'warmup_steps': 10, 'seed': 42, 'old_adapter_loaded': False},
             'official_evaluation': False, 'course_scripts_modified': False}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temporary = RECORD / 'state.json.tmp'
        temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temporary.replace(RECORD / 'state.json')

    def verify_sources():
        for name, expected in SOURCE_SHA.items():
            if sha(COURSE / name) != expected:
                raise RuntimeError('Course source changed: ' + name)

    def stage(phase, command, extra=None):
        verify_sources()
        entry = {'phase': phase, 'started_at': datetime.now(timezone.utc).isoformat(),
                 'command': command, 'log': str(RECORD / (phase + '.log'))}
        state['phase'] = phase
        state['stages'].append(entry)
        save()
        environment = {**os.environ, 'START_ROOT': str(COURSE), 'HF_HUB_OFFLINE': '1',
                       'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1',
                       **(extra or {})}
        # Each stage uses the original document's Bash activation and entrypoint.
        shell = 'set -e; source "$1"; shift; exec "$@"'
        argv = ['bash', '-c', shell, 'bash', str(COURSE / 'env.sh'), *command]
        with Path(entry['log']).open('x') as stream:
            child = subprocess.Popen(argv, cwd=COURSE, env=environment,
                                     stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            entry['pid'] = child.pid
            save()
            while child.poll() is None:
                time.sleep(5)
                text = tail(Path(entry['log']))
                entry['last_log_line'] = next((line for line in reversed(text.splitlines()) if line.strip()), '')[-600:]
                if phase == 'step6_train1000':
                    matches = re.findall(r'\bstep:\s*([\d,.]+)([kKmM]?)', text)
                    if matches:
                        number, unit = matches[-1]
                        state['training_logged_step'] = int(float(number.replace(',', '')) *
                                                            {'': 1, 'k': 1000, 'm': 1000000}[unit.lower()])
                save()
            entry.update(returncode=child.returncode, finished_at=datetime.now(timezone.utc).isoformat())
            save()
        if child.returncode:
            raise RuntimeError(f'{phase} failed with exit {child.returncode}; see {entry["log"]}')

    save()
    try:
        verify_sources()
        state['source_sha256'] = dict(SOURCE_SHA)
        before = {}
        for name in ('last_experiment_checkpoint.txt', 'last_inference_result.txt', 'results_view.ipynb'):
            p = COURSE / name
            if p.is_file():
                shutil.copy2(p, RECORD / ('previous_' + name))
                before[name] = {'sha256': sha(p), 'backup': str(RECORD / ('previous_' + name))}
        state['previous_course_outputs'] = before
        save()
        stage('step2_check_device', ['python', 'check_env.py'])
        versions = "import importlib.metadata as m,json,torch;print(json.dumps({'versions':{n:m.version(n) for n in ['torch','torchvision','lerobot','peft','hf-libero','mujoco']},'torch_file':torch.__file__,'hip':torch.version.hip,'device':torch.cuda.get_device_name(0)}))"
        stage('step4_environment_versions', ['python', '-c', versions])
        state['step3_network'] = 'Official model/data/simulation resources reused locally; no proxy credentials read'
        state['phase'] = 'step5_complete_official_data'
        save()
        manifest = json.loads((SOURCE_DATA / 'task2_training_manifest.json').read_text())
        episodes = manifest['episodes']
        assert len(episodes) == len(set(episodes)) == 34 and manifest['frames'] == 9990
        assert (COURSE / 'dataset_revision.txt').read_text().strip() == manifest['revision']
        destination = COURSE / 'data/libero'
        missing = []
        for name, item in manifest['files'].items():
            source = SOURCE_DATA / name
            target = destination / name
            assert source.resolve().is_relative_to(HOME) and target.resolve().is_relative_to(HOME)
            assert source.stat().st_size == item['bytes'] and sha(source) == item['sha256'], name
            if target.exists():
                assert target.stat().st_size == item['bytes'] and sha(target) == item['sha256'], name
            else:
                missing.append((source, target, item))
        if shutil.disk_usage(COURSE).free < sum(item['bytes'] for _, _, item in missing) + 512 * 1024 ** 2:
            raise RuntimeError('Insufficient free space for dataset completion and new results')
        for source, target, item in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.document-copy')
            assert not temporary.exists() and not target.exists()
            with source.open('rb') as stream, temporary.open('xb') as output:
                shutil.copyfileobj(stream, output, 4 * 1024 * 1024)
            assert temporary.stat().st_size == item['bytes'] and sha(temporary) == item['sha256']
            temporary.replace(target)
        episode_file = COURSE / 'episodes_document_full34.json'
        if episode_file.exists():
            assert json.loads(episode_file.read_text()) == episodes
        else:
            with episode_file.open('x') as stream:
                json.dump(episodes, stream)
        state['dataset'] = {'episodes': episodes, 'frames': 9990, 'task_index': 2,
                            'revision': manifest['revision'], 'verified_files': len(manifest['files']),
                            'newly_copied_files': len(missing), 'episode_file': str(episode_file)}
        state['recipe']['episodes'] = episodes
        save()
        stage('step5_validate_training_subset', ['python', 'prepare_training_subset.py', episode_file.name])
        subset_log = (RECORD / 'step5_validate_training_subset.log').read_text(errors='replace')
        assert 'frames: 9990' in subset_log and 'task_index=2' in subset_log
        stage('step6_train1000', ['bash', 'train_experiment.sh'], {
            'STEPS': '1000', 'WARMUP_STEPS': '10', 'LR': '0.0001', 'LORA_R': '8',
            'BATCH_SIZE': '1', 'EPISODES_FILE': episode_file.name, 'EXPERIMENT_NAME': NAME})
        checkpoint = Path((COURSE / 'last_experiment_checkpoint.txt').read_text().strip())
        assert checkpoint.resolve().is_relative_to(COURSE / 'runs')
        experiment = checkpoint.parent.parent.parent
        # checkpoints/last/pretrained_model is the path written by the course script.
        recipe = json.loads((experiment / 'training_recipe.json').read_text())
        assert recipe['steps'] == 1000 and recipe['episodes'] == episodes and recipe['lora_r'] == 8
        assert recipe['base_model'] == 'lerobot/smolvla_base' and recipe['batch_size'] == 1
        assert experiment.name.startswith('experiment_' + NAME + '_')
        state['checkpoint'] = str(checkpoint)
        state['training_recipe'] = recipe
        state['checkpoint_sha256'] = {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
        state['training_completed_steps'] = 1000
        save()
        stage('step7_prepare_simulation', ['python', 'prepare_sim.py'])
        stage('step8_reload_new_model_and_infer', ['bash', 'eval_smoke.sh'], {'CHECKPOINT': str(checkpoint)})
        inference = Path((COURSE / 'last_inference_result.txt').read_text().strip())
        assert inference.resolve().is_relative_to(COURSE / 'runs')
        assert (inference / 'inference_checkpoint.txt').read_text().strip() == str(checkpoint)
        info = json.loads((inference / 'eval_info.json').read_text())
        assert info['overall']['n_episodes'] == 1 and len(info['per_task']) == 1
        task = info['per_task'][0]
        assert task['task_group'] == 'libero_10' and task['task_id'] == 9
        state['inference_directory'] = str(inference)
        state['inference_result'] = info
        save()
        stage('step9_decode_and_notebook', ['python', 'show_result.py'])
        notebook = json.loads((COURSE / 'results_view.ipynb').read_text())
        video = Path(info['overall']['video_paths'][0])
        if not video.is_absolute():
            video = COURSE / video
        assert video.resolve().is_relative_to(HOME) and video.is_file()
        encoded = base64.b64encode(video.read_bytes()).decode('ascii')
        cell = next(cell for cell in notebook['cells'] if cell['cell_type'] == 'code')
        cell['execution_count'] = 1
        cell['outputs'] = [{'output_type': 'display_data', 'metadata': {},
                            'data': {'text/html': '<video controls width="480"><source type="video/mp4" src="data:video/mp4;base64,' + encoded + '"></video>',
                                     'text/plain': 'This experiment: newly trained checkpoint playback'}}]
        with (RECORD / 'results_view.ipynb').open('x', encoding='utf-8') as stream:
            json.dump(notebook, stream, ensure_ascii=False, indent=2)
        shutil.copy2(inference / 'eval_info.json', RECORD / 'eval_info.json')
        with (RECORD / 'checkpoint_path.txt').open('x') as stream:
            stream.write(str(checkpoint) + '\n')
        verify_sources()
        assert all(sha(checkpoint / name) == digest for name, digest in state['checkpoint_sha256'].items())
        state.update(status='completed', phase='completed',
                     success=task['metrics']['successes'][0], episodes=1,
                     video_path=str(video), video_bytes=video.stat().st_size,
                     video_sha256=sha(video), video_full_decode_passed=True,
                     notebook=str(RECORD / 'results_view.ipynb'),
                     evaluation_sha256=sha(inference / 'eval_info.json'))
    except BaseException as error:
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        save()
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
