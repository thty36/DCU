"""Approved bounded two-branch experiment; shared device lock, isolated children."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import zipfile

HOME = Path('/public/home/xdzs2026_b0154')
COURSE = HOME / 'smolvla_start'
WORKSPACE = HOME / 'dcu_workspace'
ROOT = COURSE / 'document_runs/dual_strategy_20261025_01'
SCRIPTS = Path(__file__).resolve().parent
NEW_SOURCE = COURSE / 'runs/experiment_document_resume2000_20261025_01/checkpoints/002000'
NEW_SHA = '03eb4e991f003c19560b9186801bec68d141d5c675375107bfb10fa29c43deed'
OLD_CLEAN = WORKSPACE / 'payload/clean'
OLD_FAULT = WORKSPACE / 'payload/fault'
OLD_SHA = 'ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e'
OLD300 = WORKSPACE / 'runs/fault_continuation_20261024/checkpoints/000300/pretrained_model'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def tail(path, size=2200):
    if not path.exists():
        return ''
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode(errors='replace')


def main():
    lock = (WORKSPACE / '.dcu_model_task.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ablation = read(ROOT / 'ablation_state.json')
    assert ablation['status'] == 'completed' and ablation['paired_environment_hashes_verified']
    assert not (ROOT / 'state.json').exists(), 'Preserve existing controller state'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            names = [Path(x.decode(errors='replace')).name for x in (proc / 'cmdline').read_bytes().split(b'\0')]
        except OSError:
            continue
        assert not any(len(n) < 160 and not any(c.isspace() for c in n) and
                       any(t in n for t in ('lerobot-train', 'lerobot-eval', 'train_dcu', 'train_fault',
                                           'eval_libero', 'resume_document_peft', 'dual_native_eval')) for n in names), proc.name
    protected = {}
    for directory in (NEW_SOURCE, OLD_CLEAN, OLD_FAULT, OLD300):
        for path in directory.rglob('*'):
            if path.is_file():
                protected[str(path)] = sha(path)
    for name in ('last_experiment_checkpoint.txt', 'last_inference_result.txt'):
        path = COURSE / name
        if path.exists():
            protected[str(path)] = sha(path)
    assert sha(NEW_SOURCE / 'pretrained_model/adapter_model.safetensors') == NEW_SHA
    assert sha(OLD_FAULT / 'adapter_model.safetensors') == OLD_SHA
    state = {'status': 'running', 'phase': 'preflight', 'pid': os.getpid(),
             'started_at': datetime.now(timezone.utc).isoformat(), 'root': str(ROOT),
             'selected_action_steps': ablation['selected_action_steps'],
             'new_initial_step': 2000, 'new_target_step': 5000, 'old_additional_steps': 300,
             'stages': [], 'protected_files_sha256': protected, 'official_submission': False,
             'parallel_policy': 'Start old batch8 only after new batch4 reaches50 audited updates and has20GiB free.',
             'automatic_promotion': False}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temporary = ROOT / 'state.json.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(ROOT / 'state.json')

    active = []

    def start(phase, command, extra=None):
        log = ROOT / (phase + '.log')
        row = {'phase': phase, 'command': command, 'log': str(log),
               'started_at': datetime.now(timezone.utc).isoformat()}
        env = {**os.environ, 'START_ROOT': str(COURSE), 'HF_HUB_OFFLINE': '1',
               'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1',
               'DCU_DUAL_ROOT': str(ROOT), 'DCU_MODEL_LOCK_FD': str(lock.fileno()),
               'DCU_DATASET_ROOT': str(WORKSPACE / 'data/libero'), **(extra or {})}
        with log.open('x') as stream:
            child = subprocess.Popen(['bash', '-c', 'set -e; source "$1"; shift; exec "$@"',
                                      'bash', str(COURSE / 'env.sh'), *command], cwd=COURSE,
                                     env=env, stdout=stream, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),))
        row['pid'] = child.pid
        state['stages'].append(row)
        active.append((child, row))
        save()
        return child, row

    def update_row(child, row):
        if child.poll() is not None and 'returncode' not in row:
            row.update(returncode=child.returncode, finished_at=datetime.now(timezone.utc).isoformat())
        row['log_tail'] = tail(Path(row['log']), 650)

    def wait(pair):
        child, row = pair
        state['phase'] = row['phase']
        while child.poll() is None:
            time.sleep(5)
            for p, r in active:
                update_row(p, r)
            save()
        update_row(child, row)
        save()
        assert child.returncode == 0, row['phase'] + ': ' + tail(Path(row['log']))

    def native_train(source, initial, target):
        output = ROOT / f'new_training/step{target}'
        assert not output.exists()
        source_sha = sha(source / 'pretrained_model/adapter_model.safetensors')
        return start(f'new_train_{initial}_{target}', [
            'python', '-u', str(SCRIPTS / 'dual_native_resume_20261025.py'),
            '--config_path=' + str(source / 'pretrained_model/train_config.json'),
            '--resume=true', '--batch_size=4', '--steps=' + str(target),
            '--output_dir=' + str(output), '--job_name=dual_new_' + str(target),
            '--save_freq=500', '--log_freq=25'], {
                'DCU_NATIVE_RESUME_SOURCE': str(source), 'DCU_NATIVE_START': str(initial),
                'DCU_NATIVE_TARGET': str(target), 'DCU_NATIVE_SOURCE_SHA': source_sha,
                'DCU_NATIVE_OUTPUT': str(output)})

    def native_eval(model, label, initial_id):
        output = ROOT / f'evaluations/{label}_init{initial_id}'
        interval = state['selected_action_steps']
        pair = start(f'{label}_init{initial_id}', ['python', '-u', str(SCRIPTS / 'dual_native_eval_20261025.py'),
            '--policy.path=' + str(model), '--policy.device=cuda', '--policy.use_amp=false',
            '--policy.compile_model=false', '--policy.n_action_steps=' + str(interval),
            '--env.type=libero', '--env.task=libero_10', '--env.task_ids=[9]',
            '--env.episode_length=500', '--env.init_states=true', '--eval.batch_size=1',
            '--eval.n_episodes=1', '--eval.use_async_envs=false', '--seed=42', '--output_dir=' + str(output)], {
                'DCU_NATIVE_EVAL_SOURCE': str(model), 'DCU_NATIVE_EVAL_SHA': sha(model / 'adapter_model.safetensors'),
                'DCU_NATIVE_EVAL_OUT': str(output), 'DCU_NATIVE_INIT_ID': str(initial_id),
                'DCU_NATIVE_ACTION_STEPS': str(interval)})
        wait(pair)
        info = read(output / 'eval_info.json')
        audit = read(output / 'load_and_environment_audit.json')
        return {'source': str(model), 'initial_state_id': initial_id,
                'success': bool(info['per_task'][0]['metrics']['successes'][0]),
                'report': str(output / 'eval_info.json'), 'environment': audit['initial_resets'][0],
                'videos': info['overall']['video_paths']}

    def old_eval(fault, label, ids):
        directory = ROOT / ('evaluations/' + label)
        directory.mkdir(parents=True)
        report = directory / 'result.json'
        command = ['python', '-u', str(SCRIPTS / 'dual_legacy_eval_20261025.py'),
                   '--policy.path', str(OLD_CLEAN), '--fault-adapter-path', str(fault),
                   '--num-inference-steps', '10', '--n-action-steps', '10',
                   '--fault-num-inference-steps', '1', '--fault-n-action-steps', '10',
                   '--fault-input-mode', 'zero', '--empty-grasp-recovery', '--scenario', 'all',
                   '--scenario-order', 'clean', 'image', 'image2', '--episodes', str(len(ids)),
                   '--initial-state-ids', *[str(i) for i in ids], '--max-steps', '500', '--seed', '42',
                   '--out', str(report), '--record-dir', str(directory / 'videos')]
        wait(start(label, command))
        data = read(report)
        assert data['complete'] and data['metadata']['init_state_ids'] == ids
        return {'report': str(report), 'counts': {s: sum(v) for s, v in data['per_episode'].items()},
                'episodes_per_scenario': len(ids), 'initial_states': ids}

    save()
    try:
        archive = WORKSPACE / 'task2_training_data.zip'
        assert sha(archive) == 'aaffe53651e2d442fae1739cec38d5297a6d48fe6ad7d15454c838156245a7fd'
        with zipfile.ZipFile(archive) as package:
            manifest = json.loads(package.read('task2_training_manifest.json'))
        assert len(manifest['episodes']) == 34 and manifest['frames'] == 9990
        assert read(NEW_SOURCE / 'pretrained_model/train_config.json')['dataset']['episodes'] == manifest['episodes']
        for base in (WORKSPACE / 'data/libero', COURSE / 'data/libero'):
            for name, info in manifest['files'].items():
                path = base / name
                assert path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], path
        state['verified_dataset_files'] = 2 * len(manifest['files'])
        state['phase'] = 'new_batch4_preflight'
        first = native_train(NEW_SOURCE, 2000, 3000)
        audit_path = ROOT / 'audits/native_2000_3000/resume_audit.json'
        old_pair = None
        while first[0].poll() is None:
            time.sleep(5)
            update_row(*first)
            if audit_path.exists():
                audit = read(audit_path)
                state['new_preflight'] = {k: audit.get(k) for k in ('status', 'updates_completed',
                    'batch4_preflight_passed', 'max_memory_allocated', 'max_memory_reserved', 'current_free_memory')}
                if audit.get('updates_completed', 0) >= 50:
                    state['parallel_memory_gate_passed'] = audit['current_free_memory'] >= 20 * 1024 ** 3
                    if state['parallel_memory_gate_passed']:
                        old_pair = start('old_train_300', ['python', '-u', str(SCRIPTS / 'dual_old_train_20261025.py')])
                        state.update(phase='parallel_training', parallel_started_at=datetime.now(timezone.utc).isoformat(),
                                     parallel_new_updates_at_launch=audit['updates_completed'])
                    break
            save()
        save()
        if old_pair is not None:
            while first[0].poll() is None or old_pair[0].poll() is None:
                time.sleep(5)
                for p, r in (first, old_pair):
                    update_row(p, r)
                if audit_path.exists():
                    a = read(audit_path)
                    state['new_updates_current_segment'] = a['updates_completed']
                old_state_path = ROOT / 'old_training/state.json'
                if old_state_path.exists():
                    old_state = read(old_state_path)
                    state['old_training'] = old_state.get('training')
                    if (old_state.get('training', {}).get('completed_steps', 0) > 0 and
                            first[0].poll() is None and old_pair[0].poll() is None):
                        state['concurrent_training_observed'] = True
                if first[0].poll() not in (None, 0) or old_pair[0].poll() not in (None, 0):
                    raise RuntimeError('A training child failed; checkpoints and logs preserved')
                save()
        wait(first)
        if old_pair is None:
            state['parallel_fallback'] = 'Insufficient20GiB free during preflight or first stage completed before launch; old runs serially.'
            old_pair = start('old_train_300', ['python', '-u', str(SCRIPTS / 'dual_old_train_20261025.py')])
        wait(old_pair)
        state['old_candidate'] = str(ROOT / 'old_training/checkpoints/000300/pretrained_model')
        state['new_candidates'] = [str(ROOT / 'new_training/step3000/checkpoints/003000/pretrained_model')]
        state['new_intermediate_evaluations'] = [native_eval(Path(state['new_candidates'][-1]), 'new3000_screen', 0)]
        for initial, target in ((3000, 4000), (4000, 5000)):
            source = Path(state['new_candidates'][-1]).parent
            wait(native_train(source, initial, target))
            candidate = ROOT / f'new_training/step{target}/checkpoints/{target:06d}/pretrained_model'
            state['new_candidates'].append(str(candidate))
            state['new_intermediate_evaluations'].append(native_eval(candidate, f'new{target}_screen', 0))
            save()
        state['training_complete'] = True
        # Finish the earlier interrupted evaluation in a copied report, never the original.
        prior_source = WORKSPACE / 'runs/fault_continuation_20261024/results/final_full60.json'
        assert sha(prior_source) == '9fb6eda1de04b5b4b414fc866cb66d9b1c04b70f82127b3ad48c8f981d74ac47'
        prior_dir = ROOT / 'prior300_completion'
        prior_dir.mkdir()
        prior_report = prior_dir / 'full60.json'
        shutil.copy2(prior_source, prior_report)
        wait(start('complete_prior300', ['python', '-u', str(SCRIPTS / 'eval_libero_image_fresh_20261024.py'),
            '--policy.path', str(OLD_CLEAN), '--fault-adapter-path', str(OLD300),
            '--num-inference-steps', '10', '--n-action-steps', '10', '--fault-num-inference-steps', '1',
            '--fault-n-action-steps', '10', '--fault-input-mode', 'zero', '--empty-grasp-recovery',
            '--scenario', 'all', '--scenario-order', 'clean', 'image', 'image2', '--episodes', '20',
            '--max-steps', '500', '--seed', '42', '--out', str(prior_report),
            '--record-dir', str(prior_dir / 'videos'), '--resume']))
        prior = read(prior_report)
        assert prior['complete'] and all(len(v) == 20 for v in prior['per_episode'].values())
        state['prior300_completed'] = {'report': str(prior_report),
            'counts': {s: sum(v) for s, v in prior['per_episode'].items()}, 'source48_episodes_preserved': True}
        state['old_pilot_baseline'] = old_eval(OLD_FAULT, 'old_stable_pilot', [0, 10])
        state['old_pilot_candidate'] = old_eval(Path(state['old_candidate']), 'old_candidate_pilot', [0, 10])
        base, candidate = state['old_pilot_baseline']['counts'], state['old_pilot_candidate']['counts']
        gate = candidate['image2'] > base['image2'] and candidate['clean'] >= base['clean'] and candidate['image'] >= base['image']
        state['old_holdout_gate_passed'] = gate
        if gate:
            state['old_holdout_baseline'] = old_eval(OLD_FAULT, 'old_stable_holdout', [1, 11])
            state['old_holdout_candidate'] = old_eval(Path(state['old_candidate']), 'old_candidate_holdout', [1, 11])
        state['new_holdout'] = []
        final_new = Path(state['new_candidates'][-1])
        for initial_id in (2, 3):
            baseline = native_eval(NEW_SOURCE / 'pretrained_model', 'new2000_holdout', initial_id)
            candidate = native_eval(final_new, 'new5000_holdout', initial_id)
            assert baseline['environment'] == candidate['environment'], 'Holdout environments differ'
            state['new_holdout'].append({'baseline': baseline, 'candidate': candidate})
            save()
        wait(start('finalize_artifacts', ['python', str(SCRIPTS / 'finalize_dual_results_20261025.py')]))
        assert all(sha(Path(p)) == digest for p, digest in protected.items())
        state.update(status='completed', phase='completed', protected_files_unchanged=True,
                     final_new=str(final_new), performance_claim='Small internal pilots; no automatic promotion or official submission')
    except BaseException as error:
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        # These are exclusively our own children. Stop them before releasing the device lock.
        for child, row in active:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            update_row(child, row)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
