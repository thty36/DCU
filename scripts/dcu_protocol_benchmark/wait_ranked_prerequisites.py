"""Start the ranked-model comparison after both earlier task chains terminate."""
import fcntl
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
DEPENDENCIES = (ROOT.parent / 'protocol_phase_ensemble_20261118',
                ROOT.parent / 'protocol_grasp_rank4_followup_20261118')
TERMINAL = {'complete', 'skipped', 'failed', 'dependency_failed'}


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    print('Waiting for ensemble and conditional rank-four tasks to finish', flush=True)
    while True:
        states = {path.name: read(path / 'comparison.json') for path in DEPENDENCIES}
        save(ROOT / 'queue.json', {'status': 'waiting_prerequisites', 'dependencies': {
            name: {'status': value.get('status', 'queued'), 'active': value.get('active')}
            for name, value in states.items()}, 'models_with_verified_existing_runs': 3,
            'ready_new_models': 3, 'step2700_archive_ready': (ROOT / 'inputs/step2700_original.zip').is_file()})
        if all(value.get('status') in TERMINAL for value in states.values()):
            break
        time.sleep(30)
    save(ROOT / 'prerequisites.json', states)
    with (HOME / 'dcu_workspace/.dcu_model_task.lock').open('rb') as lock:
        save(ROOT / 'queue.json', {'status': 'waiting_evaluation_lock', 'dependencies': {
            name: value['status'] for name, value in states.items()}})
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.set_inheritable(lock.fileno(), True)
        save(ROOT / 'queue.json', {'status': 'started', 'dependencies': {
            name: value['status'] for name, value in states.items()}})
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1',
               'DCU_EVALUATION_LOCK_FD': str(lock.fileno())}
        os.execvpe('bash', ['bash', '-c', 'set -e; source "$1"; cd "$2"; exec python -B -u run_ranked_seven.py',
                           'bash', str(HOME / 'activate_dcu.sh'), str(ROOT)], env)


if __name__ == '__main__':
    main()
