"""Resume the interrupted 70/30 acceptance using its already completed case records."""
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / 'protocol_c01_wrist_soup_three_20261118'
ORIGINAL_SHA = '8c451f090909e01d346e2c2045b4226a220287af97f8a43b97ef2b122ce82177'
INDEX = ROOT / 'comparison.json'
sys.path.insert(0, str(ORIGINAL))
import run_wrist_soup_acceptance as formal


ENGINE = formal.ENGINE
SOUP = formal.soup
READ = formal.READ
WRITE = formal.WRITE
BASELINE = SOUP.BASELINE


def run_worker(stage):
    with patch.multiple(formal, ROOT=ROOT, INDEX=INDEX):
        if stage == 'round_2_tail':
            source = READ(INDEX)
            seen = set(source['resumption']['completed_case_ids'])
            full_plan = SOUP.BASE.plan

            def remaining(cases, variants):
                return [row for row in full_plan(cases, variants) if row['case']['case_id'] not in seen]

            with patch.object(SOUP.BASE, 'plan', remaining), patch.object(ENGINE, 'scores', return_value={}):
                formal.run_worker(stage)
        else:
            formal.run_worker(stage)


def run_stage(stage, weights, override, state, lock_fd):
    directory = ROOT / stage
    target = directory / BASELINE
    target.mkdir(parents=True)
    shutil.copytree(weights, target / 'trained_head', copy_function=os.link)
    WRITE(target / 'head_override.json', override)
    state['active'] = stage
    WRITE(INDEX, state)
    print(f'Starting {stage}', flush=True)
    with (directory / 'evaluation.log').open('x') as log, (directory / 'device_processes.log').open('x') as device:
        worker = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--stage', stage], stdout=log,
                                  stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        while True:
            formal.sample_device(device)
            try:
                code = worker.wait(timeout=90)
                break
            except subprocess.TimeoutExpired:
                pass
        if code:
            raise subprocess.CalledProcessError(code, worker.args)
    return directory


def combine_round_two(prefix, tail, prefix_dir, tail_dir):
    directory = ROOT / 'round_2'
    target = directory / BASELINE
    target.mkdir(parents=True)
    rows = prefix['results'] + tail['results']
    for field in ('package_sha256', 'source_sha256', 'confirmation_sha256', 'head_override', 'loaded'):
        if prefix[field] != tail[field]:
            raise RuntimeError(f'Round 2 segments differ in {field}')
    if len(rows) != 60 or [row['case'] for row in rows] != [row['case'] for row in prefix['plan']]:
        raise RuntimeError('Round 2 segments do not cover the full manifest in order')
    prefix_execution = READ(prefix_dir / 'execution.json')
    tail_execution = READ(tail_dir / 'execution.json')
    if prefix_execution['runtime'] != tail_execution['runtime']:
        raise RuntimeError('Round 2 segments ran in different environments')
    processes = [prefix_execution['pid'], tail_execution['pid']]
    if len(set(processes)) != 2:
        raise RuntimeError('Expected separate original and resumed processes')
    report = {**prefix, 'results': rows, 'status': 'complete', 'active': None, 'scores': ENGINE.scores(rows),
              'segments': [{'cases': len(prefix['results']), 'pid': processes[0], 'directory': str(prefix_dir)},
                           {'cases': len(tail['results']), 'pid': processes[1], 'directory': str(tail_dir)}]}
    WRITE(target / 'diagnosis.json', report)
    WRITE(directory / 'execution.json', {**tail_execution, 'evaluation_pids': processes,
                                           'started_at': prefix_execution['started_at'],
                                           'resumed_at': tail_execution['started_at']})
    for filename in ('device_processes.log', 'evaluation.log'):
        (directory / filename).write_text(''.join((item / filename).read_text() for item in (prefix_dir, tail_dir)))
    return directory


def audit_round(directory, ordinal, reference, override, state):
    result = SOUP.audit(directory, reference, override, reference['loaded'], wrist_only=False)
    if result['wrist_episodes_using_merge'] != 20:
        raise RuntimeError('All official wrist cases must have activated the merged head')
    execution = READ(directory / 'execution.json')
    state['rounds'].append({'round': ordinal, 'evaluation_pid': execution['pid'],
                            'evaluation_pids': execution.get('evaluation_pids', [execution['pid']]), **result,
                            'telemetry': formal.summarize_timing(Path(result['report']))})
    WRITE(INDEX, state)


def main():
    if INDEX.exists():
        raise RuntimeError('The continuation was already started in this directory')
    original = READ(ORIGINAL / 'comparison.json')
    if (ENGINE.sha(Path(formal.__file__)) != ORIGINAL_SHA or original['source_sha256'] != ORIGINAL_SHA
            or original['status'] != 'running' or original['active'] != 'round_2' or len(original['rounds']) != 1):
        raise RuntimeError('The original acceptance no longer matches the interrupted state')
    if (Path('/proc') / str(original['supervisor_pid'])).exists():
        raise RuntimeError('The original supervisor still has a process; do not launch duplicates')
    first = original['rounds'][0]
    if first['score'] != 69 or ENGINE.sha(Path(first['report'])) != first['report_sha256']:
        raise RuntimeError('Verified round 1 report differs')
    prefix_dir = ORIGINAL / 'round_2'
    prefix_path = prefix_dir / BASELINE / 'diagnosis.json'
    prefix_hash = ENGINE.sha(prefix_path)
    prefix = READ(prefix_path)
    if prefix['status'] != 'running' or len(prefix['results']) != 44:
        raise RuntimeError('Original round 2 unexpectedly changed')
    manifest, _, reference = SOUP.acceptance.validate_source()
    if SOUP.acceptance.runtime() != original['environment'] or manifest['ensemble'] != original['ensemble']:
        raise RuntimeError('Runtime or ensemble settings differ from the completed prefix')
    override = original['wrist_override']
    weights = formal.SCREENING / 'trained_head'
    if {file.name: ENGINE.sha(file) for file in weights.iterdir()} != override['files_sha256']:
        raise RuntimeError('Frozen wrist interpolation weights changed')
    state = {**original, 'original_supervisor_pid': original['supervisor_pid'], 'supervisor_pid': os.getpid(),
             'active': None, 'resumed_at': SOUP.acceptance.utc_now(), 'resume_source_sha256': ENGINE.sha(Path(__file__)),
             'resumption': {'prefix_report': str(prefix_path), 'prefix_sha256': prefix_hash,
                            'completed_case_ids': [row['case']['case_id'] for row in prefix['results']],
                            'remaining_new_cases': 76}}
    WRITE(INDEX, state)
    try:
        lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
        tail_dir = run_stage('round_2_tail', weights, override, state, lock_fd)
        if ENGINE.sha(prefix_path) != prefix_hash:
            raise RuntimeError('Original round 2 updated during resumption; preserve both reports for review')
        tail_path = tail_dir / BASELINE / 'diagnosis.json'
        tail = READ(tail_path)
        if tail['status'] != 'complete':
            raise RuntimeError('Incomplete round 2 continuation')
        merged = combine_round_two(prefix, tail, prefix_dir, tail_dir)
        audit_round(merged, 2, reference, override, state)
        state['rounds'][-1]['telemetry_by_segment'] = [formal.summarize_timing(path) for path in (prefix_path, tail_path)]
        WRITE(INDEX, state)
        third = run_stage('round_3', weights, override, state, lock_fd)
        audit_round(third, 3, reference, override, state)
        scores = [Decimal(str(round_['score'])) for round_ in state['rounds']]
        state.update(status='complete', active=None, completed_cases=180, finished_at=SOUP.acceptance.utc_now(),
                     minimum=float(min(scores)), maximum=float(max(scores)),
                     mean=str((sum(scores) / 3).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)))
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        WRITE(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--stage':
        run_worker(sys.argv[2])
    else:
        main()
