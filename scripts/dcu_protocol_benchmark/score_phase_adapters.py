"""Independently score each phase-trained head in the same C01 baseline."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / 'protocol_phase_training_20261117'
NAMES = {'transport': 'default', 'wrist_grasp': 'wrist'}
STATE = ROOT / 'comparison.json'


def child(name):
    import diagnose_protocol as engine
    engine.ROOT = ROOT / name
    engine.main()


def main():
    from hashlib import file_digest

    def sha(path):
        with path.open('rb') as stream:
            return file_digest(stream, 'sha256').hexdigest()

    def save(path, data):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        tmp.replace(path)

    trained = json.loads((TRAIN / 'training.json').read_text())
    assert trained['status'] == 'complete' and not trained['uses_evaluation_data']
    state = {'status': 'running', 'results': {}, 'active': None, 'evaluator_sha256': sha(ROOT / 'diagnose_protocol.py')}
    assert not STATE.exists()
    save(STATE, state)
    try:
        for name, role in NAMES.items():
            record = trained['heads'][name]
            source = Path(record['checkpoint'])
            assert source.is_relative_to(TRAIN) and record['completed_updates'] == record['planned_updates']
            assert sha(source / 'adapter_model.safetensors') == record['output_sha256']
            directory = ROOT / name
            dest = directory / 'trained_head'
            shutil.copytree(source, dest)
            files = {path.name: sha(path) for path in dest.iterdir() if path.is_file()}
            save(directory / 'head_override.json', {'role': role, 'trained_sha256': record['output_sha256'],
                                                      'files_sha256': files})
            save(directory / 'confirmation.json', {name: {'NS': 10}})
            state['active'] = name
            save(STATE, state)
            lock_fd = int(os.environ['DCU_COMPARISON_LOCK_FD'])
            with (directory / 'evaluation.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', str(Path(__file__)), name],
                               stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(lock_fd,))
            report_path = directory / 'diagnosis.json'
            report = json.loads(report_path.read_text())
            assert report['status'] == 'complete' and len(report['results']) == 60
            score = report['scores'][name]
            state['results'][name] = {**score, 'report_sha256': sha(report_path), 'trained_sha256': record['output_sha256'],
                                      'passes_gate': score['C'] >= 15 and score['score'] > 58}
            save(STATE, state)
        state.update(status='complete', active=None)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        save(STATE,state)


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in NAMES:
        child(sys.argv[1])
    else:
        main()
