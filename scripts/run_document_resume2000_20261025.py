"""Continue the documented course model from step 1000 to 2000, then infer."""
import base64
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

from run_document_full34_flow_20261025 import sha, tail, SOURCE_SHA

HOME = Path('/public/home/xdzs2026_b0154')
COURSE = HOME / 'smolvla_start'
SOURCE = COURSE / 'runs/experiment_document_full34_1000_20261025_01_20261025_123417_21689/checkpoints/001000'
NAME = 'document_resume2000_20261025_01'
OUTPUT = COURSE / 'runs' / ('experiment_' + NAME)
RECORD = COURSE / 'document_runs' / NAME


def main():
    lock = (HOME / 'dcu_workspace/.dcu_model_task.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            names = [Path(x.decode(errors='replace')).name for x in (p / 'cmdline').read_bytes().split(b'\0')]
        except OSError:
            continue
        hits = [n for n in names if len(n) < 160 and not any(c.isspace() for c in n)
                and any(t in n for t in ('eval_libero', 'lerobot-train', 'lerobot-eval', 'lerobot_train', 'lerobot_eval', 'train_experiment', 'train_dcu', 'train_fault', 'resume_document_peft'))]
        assert not hits, f'Another model task: {p.name}, {hits}'
    assert not OUTPUT.exists(), 'Preserve existing output'
    RECORD.mkdir(parents=True, exist_ok=False)
    source_files = {str(p.relative_to(SOURCE)): sha(p) for p in SOURCE.rglob('*') if p.is_file()}
    assert source_files['pretrained_model/adapter_model.safetensors'] == '0bbc1548c2c53dd9122a5e32568af9b8e43112c2ae0cc480c9d1f040f97a939b'
    state = {'status': 'running', 'phase': 'preflight', 'pid': os.getpid(), 'stages': [],
             'started_at': datetime.now(timezone.utc).isoformat(), 'record': str(RECORD),
             'source_checkpoint': str(SOURCE), 'source_files_sha256': source_files,
             'controller_sha256': sha(Path(__file__)), 'additional_steps': 1000,
             'initial_step': 1000, 'target_step': 2000, 'official_evaluation': False}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temporary = RECORD / 'state.json.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(RECORD / 'state.json')

    def stage(phase, command, extra=None):
        for name, expected in SOURCE_SHA.items():
            assert sha(COURSE / name) == expected, name
        row = {'phase': phase, 'command': command, 'started_at': datetime.now(timezone.utc).isoformat(), 'log': str(RECORD / (phase + '.log'))}
        state['phase'] = phase
        state['stages'].append(row)
        save()
        env = {**os.environ, 'START_ROOT': str(COURSE), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1', **(extra or {})}
        with Path(row['log']).open('x') as stream:
            child = subprocess.Popen(['bash', '-c', 'set -e; source "$1"; shift; exec "$@"', 'bash', str(COURSE / 'env.sh'), *command], cwd=COURSE, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            row['pid'] = child.pid
            save()
            while child.poll() is None:
                time.sleep(5)
                text = tail(Path(row['log']))
                row['last_log_line'] = next((x for x in reversed(text.splitlines()) if x.strip()), '')[-500:]
                if phase == 'resume_train2000':
                    matches = re.findall(r'\bstep:\s*([\d,.]+)([kKmM]?)', text)
                    if matches:
                        number, unit = matches[-1]
                        state['training_logged_step'] = int(float(number.replace(',', '')) * {'': 1, 'k': 1000, 'm': 1000000}[unit.lower()])
                save()
            row.update(returncode=child.returncode, finished_at=datetime.now(timezone.utc).isoformat())
            save()
        assert child.returncode == 0, f'{phase} exited {child.returncode}; see {row["log"]}'

    save()
    try:
        for name in ('last_experiment_checkpoint.txt', 'last_inference_result.txt', 'results_view.ipynb'):
            if (COURSE / name).is_file():
                shutil.copy2(COURSE / name, RECORD / ('previous_' + name))
        stage('validate_subset', ['python', 'prepare_training_subset.py', 'episodes_document_full34.json'])
        wrapper = Path(__file__).with_name('resume_document_peft_20261025.py')
        state['resume_wrapper_sha256'] = sha(wrapper)
        save()
        stage('resume_train2000', ['python', str(wrapper),
              '--config_path=' + str(SOURCE / 'pretrained_model/train_config.json'),
              '--resume=true', '--steps=2000', '--output_dir=' + str(OUTPUT),
              '--job_name=' + NAME, '--save_freq=500', '--log_freq=10'],
              {'DCU_RESUME_AUDIT_ROOT': str(RECORD / 'resume_audit')})
        audit = json.loads((RECORD / 'resume_audit/resume_audit.json').read_text())
        assert audit['status'] == 'all_states_restored_before_first_update'
        checkpoint = OUTPUT / 'checkpoints/002000/pretrained_model'
        assert json.loads((checkpoint.parent / 'training_state/training_step.json').read_text()) == {'step': 2000}
        assert json.loads((OUTPUT / 'checkpoints/001500/training_state/training_step.json').read_text()) == {'step': 1500}
        cfg = json.loads((checkpoint / 'train_config.json').read_text())
        assert cfg['resume'] and cfg['steps'] == 2000 and cfg['batch_size'] == 1
        assert cfg['dataset']['episodes'] == json.loads((COURSE / 'episodes_document_full34.json').read_text())
        state.update(training_completed_steps=2000, checkpoint=str(checkpoint), resume_audit=audit,
                     checkpoint_sha256={p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()})
        (RECORD / 'checkpoint_path.txt').write_text(str(checkpoint) + '\n')
        (COURSE / 'last_experiment_checkpoint.txt').write_text(str(checkpoint) + '\n')
        save()
        stage('prepare_simulation', ['python', 'prepare_sim.py'])
        stage('infer_new_checkpoint', ['bash', 'eval_smoke.sh'], {'CHECKPOINT': str(checkpoint)})
        inference = Path((COURSE / 'last_inference_result.txt').read_text().strip())
        assert inference.resolve().is_relative_to(COURSE / 'runs')
        assert (inference / 'inference_checkpoint.txt').read_text().strip() == str(checkpoint)
        info = json.loads((inference / 'eval_info.json').read_text())
        assert info['overall']['n_episodes'] == 1
        state.update(inference_directory=str(inference), inference_result=info)
        save()
        stage('decode_and_notebook', ['python', 'show_result.py'])
        shutil.copy2(COURSE / 'results_view.ipynb', RECORD / 'results_view.ipynb')
        shutil.copy2(inference / 'eval_info.json', RECORD / 'eval_info.json')
        assert all(sha(SOURCE / name) == expected for name, expected in source_files.items())
        assert all(sha(checkpoint / name) == expected for name, expected in state['checkpoint_sha256'].items())
        state.update(status='completed', phase='completed', source_checkpoint_unchanged=True,
                     successes=sum(info['per_task'][0]['metrics']['successes']), episodes=1,
                     video_full_decode_passed=True, notebook=str(RECORD / 'results_view.ipynb'))
    except BaseException as error:
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        save()
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
