"""Run the approved 50/10 action-interval pilot before either model is changed."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

HOME = Path('/public/home/xdzs2026_b0154')
COURSE = HOME / 'smolvla_start'
ROOT = COURSE / 'document_runs/dual_strategy_20261025_01'
SOURCE = COURSE / 'runs/experiment_document_resume2000_20261025_01/checkpoints/002000/pretrained_model'
SOURCE_SHA = '03eb4e991f003c19560b9186801bec68d141d5c675375107bfb10fa29c43deed'


def main():
    lock = (HOME / 'dcu_workspace/.dcu_model_task.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            names = [Path(p.decode(errors='replace')).name for p in (proc / 'cmdline').read_bytes().split(b'\0')]
        except OSError:
            continue
        assert not any(len(n) < 160 and not any(c.isspace() for c in n) and
                       any(t in n for t in ('lerobot-train', 'lerobot-eval', 'train_dcu', 'train_fault',
                                           'eval_libero', 'resume_document_peft')) for n in names), proc.name
    ROOT.mkdir(exist_ok=False)
    state = {'status': 'running', 'phase': 'paired_action_interval_pilot',
             'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(),
             'source': str(SOURCE), 'source_sha256': SOURCE_SHA,
             'initial_states': [0, 1], 'intervals': [50, 10], 'episodes': []}

    def save():
        tmp = ROOT / 'ablation_state.json.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(ROOT / 'ablation_state.json')

    save()
    try:
        assert hashlib.sha256((SOURCE / 'adapter_model.safetensors').read_bytes()).hexdigest() == SOURCE_SHA
        for interval in (50, 10):
            for initial_id in (0, 1):
                output = ROOT / f'ablation/action{interval}_init{initial_id}'
                log = ROOT / f'ablation_action{interval}_init{initial_id}.log'
                wrapper = Path(__file__).with_name('dual_native_eval_20261025.py')
                command = ['python', '-u', str(wrapper), '--policy.path=' + str(SOURCE),
                           '--policy.device=cuda', '--policy.use_amp=false', '--policy.compile_model=false',
                           '--policy.n_action_steps=' + str(interval), '--env.type=libero',
                           '--env.task=libero_10', '--env.task_ids=[9]', '--env.episode_length=500',
                           '--env.init_states=true', '--eval.batch_size=1', '--eval.n_episodes=1',
                           '--eval.use_async_envs=false', '--seed=42', '--output_dir=' + str(output)]
                env = {**os.environ, 'START_ROOT': str(COURSE), 'HF_HUB_OFFLINE': '1',
                       'TRANSFORMERS_OFFLINE': '1', 'DCU_DUAL_ROOT': str(ROOT),
                       'DCU_NATIVE_EVAL_SOURCE': str(SOURCE), 'DCU_NATIVE_EVAL_SHA': SOURCE_SHA,
                       'DCU_NATIVE_EVAL_OUT': str(output), 'DCU_NATIVE_INIT_ID': str(initial_id),
                       'DCU_NATIVE_ACTION_STEPS': str(interval), 'PYTHONUNBUFFERED': '1'}
                row = {'interval': interval, 'initial_state_id': initial_id, 'output': str(output), 'log': str(log)}
                state['episodes'].append(row)
                with log.open('x') as stream:
                    child = subprocess.Popen(['bash', '-c', 'set -e; source "$1"; shift; exec "$@"',
                                              'bash', str(COURSE / 'env.sh'), *command], cwd=COURSE,
                                             env=env, stdout=stream, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),))
                    row['pid'] = child.pid
                    save()
                    while child.poll() is None:
                        time.sleep(5)
                    row['returncode'] = child.returncode
                    save()
                assert child.returncode == 0, log
                info = json.loads((output / 'eval_info.json').read_text())
                audit = json.loads((output / 'load_and_environment_audit.json').read_text())
                assert audit['completed'] and audit['loaded_tensors'] == 74
                row.update(success=bool(info['per_task'][0]['metrics']['successes'][0]),
                           seconds=info['overall']['eval_s'], environment=audit['initial_resets'][0])
                save()
        for initial_id in (0, 1):
            a, b = [r for r in state['episodes'] if r['initial_state_id'] == initial_id]
            assert a['environment'] == b['environment'], 'Unpaired simulator initial conditions'
        counts = {str(k): sum(r['success'] for r in state['episodes'] if r['interval'] == k) for k in (50, 10)}
        # Predeclared tie-break: more frequent visual feedback; not evidence of superiority.
        selected = 10 if counts['10'] >= counts['50'] else 50
        state.update(status='completed', phase='completed', counts=counts, selected_action_steps=selected,
                     paired_environment_hashes_verified=True,
                     selection_rule='higher successes over init0/1; ties use10; pilot only')
    except BaseException as error:
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
