"""Run three fresh official rounds of the frozen 70/30 wrist interpolation."""
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent
SCREENING = ROOT.parent / 'protocol_c01_wrist_soup_retry_20261118'
INDEX = ROOT / 'comparison.json'
SCREEN_SCRIPT_SHA = '5f6b2c2df000d9eeba34cb612b4c8454cd157b2572da5f74e6967f48eddd55b3'
SCREEN_RESULT_SHA = 'ccfdb58a92fdfefeeaee7bde074d134e4b4febd0c377b9052cf010c9de10ed0b'
sys.path.insert(0, str(SCREENING))
import run_wrist_soup as soup


ENGINE = soup.ENGINE
ENSEMBLE = soup.ENSEMBLE
READ = soup.acceptance.read
WRITE = ENGINE.write_json
ORIGINAL_TRACE = ENSEMBLE.baseline_trace
MEMORY_KEYS = ('allocated_bytes.all.current', 'reserved_bytes.all.current', 'inactive_split_bytes.all.current',
               'inactive_split_bytes.all.peak', 'num_alloc_retries', 'num_ooms')


class TimedEnsemble(ENSEMBLE.BaselineEnsemble):
    def reset(self):
        super().reset()
        self.decision_starts = []

    def predict_action_chunk(self, batch):
        self.decision_starts.append((perf_counter_ns(), 1 if self.ensemble_finished_approach else 4))
        return super().predict_action_chunk(batch)


@contextmanager
def timed_trace(raw, trace, policy):
    native_step = ENGINE.protocol.native_step
    delays = []

    def step(env, action):
        if len(delays) < len(policy.decision_starts):
            start, batch = policy.decision_starts[len(delays)]
            delays.append({'step': policy.control_step, 'batch': batch, 'ready_ms': (perf_counter_ns() - start) / 1e6})
        return native_step(env, action)

    with patch.object(ENGINE.protocol, 'native_step', step), ORIGINAL_TRACE(raw, trace, policy):
        yield
    stats = torch.cuda.memory_stats()
    trace.summary['timing'] = {'decisions': delays, 'memory': {key: stats.get(key) for key in MEMORY_KEYS}}


def run_worker(stage):
    directory = ROOT / stage
    WRITE(directory / 'execution.json', {'pid': os.getpid(), 'runtime': soup.acceptance.runtime(),
                                         'started_at': soup.acceptance.utc_now()})
    with patch.multiple(soup, ROOT=ROOT, INDEX=INDEX), patch.multiple(
            ENSEMBLE, BaselineEnsemble=TimedEnsemble, baseline_trace=timed_trace):
        soup.run_worker(stage)


def summarize_timing(path):
    report = READ(path)
    values = {1: [], 4: []}
    memory = {key: [] for key in MEMORY_KEYS}
    for row in report['results']:
        timing = row['diagnostic']['timing']
        if [item['step'] for item in timing['decisions']] != list(range(0, row['steps'], 10)):
            raise RuntimeError('Timing telemetry does not align with the executed decision steps')
        for item in timing['decisions']:
            values[item['batch']].append(item['ready_ms'])
        for key, value in timing['memory'].items():
            if value is not None:
                memory[key].append(value)
    result = {}
    for batch, samples in values.items():
        if samples:
            samples.sort()
            result[f'B{batch}'] = {'count': len(samples), 'median_ms': round(median(samples), 2),
                                   'p95_ms': round(samples[(95 * len(samples) + 99) // 100 - 1], 2),
                                   'max_ms': round(samples[-1], 2)}
    return {'decision_to_first_action': result, 'max_allocator_counters': {
        key: max(items) for key, items in memory.items() if items}}


def sample_device(log):
    program = shutil.which('hy-smi') or shutil.which('rocm-smi')
    if not program:
        return
    log.write(soup.acceptance.utc_now() + '\n')
    log.flush()
    try:
        subprocess.run([program, '--showpids'], stdout=log, stderr=subprocess.STDOUT, check=False, timeout=8)
    except subprocess.TimeoutExpired:
        log.write('Device process sampling timed out\n')
    log.flush()


def main():
    if INDEX.exists():
        raise RuntimeError('Three-round acceptance already launched in this directory')
    state = {'status': 'validating', 'rounds': [], 'active': None, 'planned_cases': 180,
             'supervisor_pid': os.getpid(), 'started_at': soup.acceptance.utc_now()}
    WRITE(INDEX, state)
    try:
        if ENGINE.sha(SCREENING / 'run_wrist_soup.py') != SCREEN_SCRIPT_SHA:
            raise RuntimeError('Screened wrist interpolation implementation changed')
        screened = READ(SCREENING / 'comparison.json')
        prior = screened['results']['official60']
        report = Path(prior['report'])
        if (screened['status'] != 'complete' or prior['score'] != 66 or prior['report_sha256'] != SCREEN_RESULT_SHA
                or ENGINE.sha(report) != SCREEN_RESULT_SHA):
            raise RuntimeError('Missing verified 66-point official screen')
        manifest, _, reference = soup.acceptance.validate_source()
        environment = soup.acceptance.runtime()
        if environment != screened['environment']:
            raise RuntimeError('DCU runtime differs from the screening run')
        override = screened['wrist_override']
        if override['weights'] != {'c01_wrist': .7, 'prior300': .3}:
            raise RuntimeError('Unexpected interpolation proportions')
        weights = SCREENING / 'trained_head'
        if {path.name: ENGINE.sha(path) for path in weights.iterdir()} != override['files_sha256']:
            raise RuntimeError('Frozen interpolation artifact differs from the screen')
        state.update(status='running', environment=environment, wrist_override=override,
                     protocol='BW1000-TASK2-EVAL-v1', NS=[10, 5], K=10, ensemble=manifest['ensemble'],
                     reference_screen_sha256=SCREEN_RESULT_SHA,
                     source_sha256=ENGINE.sha(Path(__file__)), screening_source_sha256=SCREEN_SCRIPT_SHA)
        lock_fd = int(os.environ['DCU_EVALUATION_LOCK_FD'])
        for ordinal in (1, 2, 3):
            stage = f'round_{ordinal}'
            directory = ROOT / stage
            target = directory / soup.BASELINE
            target.mkdir(parents=True)
            shutil.copytree(weights, target / 'trained_head', copy_function=os.link)
            WRITE(target / 'head_override.json', override)
            state['active'] = stage
            WRITE(INDEX, state)
            print(f'Starting {stage}', flush=True)
            with (directory / 'evaluation.log').open('x') as log, (directory / 'device_processes.log').open('x') as device:
                worker = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--round', stage],
                                          stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
                while True:
                    sample_device(device)
                    try:
                        code = worker.wait(timeout=90)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                if code:
                    raise subprocess.CalledProcessError(code, worker.args)
            result = soup.audit(directory, reference, override, reference['loaded'], wrist_only=False)
            if result['wrist_episodes_using_merge'] != 20:
                raise RuntimeError('Official wrist cases did not all activate the merged head')
            execution = READ(directory / 'execution.json')
            state['rounds'].append({'round': ordinal, 'evaluation_pid': execution['pid'], **result,
                                    'telemetry': summarize_timing(Path(result['report']))})
            WRITE(INDEX, state)
        if len({round_['evaluation_pid'] for round_ in state['rounds']}) != 3:
            raise RuntimeError('Expected one fresh process per round')
        scores = [Decimal(str(round_['score'])) for round_ in state['rounds']]
        state.update(status='complete', active=None, completed_cases=180, finished_at=soup.acceptance.utc_now(),
                     minimum=float(min(scores)), maximum=float(max(scores)),
                     mean=str((sum(scores) / 3).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)))
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        WRITE(INDEX, state)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--round':
        run_worker(sys.argv[2])
    else:
        main()
