"""Stage, audit and run a fresh 60-episode diagnostic in the specified test account.

Only isolated package targets are installed. The supplied DTK Torch and model
checkpoints are preserved. The report is an internal test, not a submission.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

PYTHON = '/root/smolvla/venv/bin/python'
SCENARIOS = ('clean', 'image', 'image2')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


ENV_PROBE = r'''
import hashlib,importlib.metadata as m,json,platform,torch
from pathlib import Path
from lerobot.policies.smolvla import modeling_smolvla
versions={}
for name in ('torch','lerobot','transformers','peft','mujoco','robosuite','hf-libero'):
 try:versions[name]=m.version(name)
 except m.PackageNotFoundError:versions[name]=None
p=Path(torch.__file__)
result={'python':platform.python_version(),'versions':versions,'torch_runtime':torch.__version__,
 'torch_file':str(p),'torch_file_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
 'hip':torch.version.hip,'cuda_available':torch.cuda.is_available(),'device_count':torch.cuda.device_count(),
 'flow_matching_source_sha256':hashlib.sha256(Path(modeling_smolvla.__file__).read_bytes()).hexdigest()}
if torch.cuda.is_available():
 d=torch.cuda.get_device_properties(0)
 result['device']={k:str(getattr(d,k,None)) for k in ('name','gcnArchName','uuid','pci_bus_id','total_memory')}
 result['free_total_memory_bytes']=list(torch.cuda.mem_get_info())
print('DCU_ENV:'+json.dumps(result),flush=True)
'''


def model_processes():
    rows = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parts = (entry / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        # Report only relevant script names; never output arbitrary cmdline tokens.
        scripts = [Path(p.decode(errors='replace')).name for p in parts if p.endswith(b'.py')]
        selected = [name for name in scripts if any(token in name for token in
                    ('eval_libero', 'audit_adapters', 'lerobot_train', 'train_fault', 'train_camera', 'vllm'))]
        if selected:
            rows.append({'pid': int(entry.name), 'scripts': selected})
    return rows


def validate_report(root, runtime, environment):
    data = json.loads((root / 'results' / 'baseline_fresh_full60.json').read_text())
    assert data['complete'] is True
    meta = data['metadata']
    expected = {'episodes_per_scenario': 20, 'max_steps': 500, 'policy_seed': 42,
                'suite': 'libero_10', 'task_id': 9, 'control_mode': 'relative',
                'init_state_ids': list(range(20)), 'full_protocol': True,
                'num_inference_steps': 10, 'n_action_steps': 10, 'chunk_size': 10,
                'scenario_order': list(SCENARIOS), 'environment_lifecycle': 'fresh_native_per_episode',
                'flow_matching_source_sha256': environment['flow_matching_source_sha256'],
                'evaluation_script_sha256': runtime['files']['scripts/eval_libero_image_fresh_20261024.py']['sha256']}
    for key, value in expected.items():
        assert meta[key] == value, key
    assert set(data['per_episode']) == set(data['episode_details']) == set(SCENARIOS)
    counts, fixtures = {}, set()
    for name in SCENARIOS:
        outcomes, rows = data['per_episode'][name], data['episode_details'][name]
        assert len(outcomes) == len(rows) == 20 and all(type(v) is bool for v in outcomes)
        assert [r['success'] for r in rows] == outcomes
        assert [r['init_state_id'] for r in rows] == list(range(20))
        modes = ['normal'] * 20 if name == 'clean' else ['zero'] * 10 + ['freeze'] * 10
        assert [r['fault_mode'] for r in rows] == modes
        assert all(type(r['steps']) is int and 1 <= r['steps'] <= 500 for r in rows)
        by_mode = {mode: {'successes': sum(r['success'] for r in rows if r['fault_mode'] == mode),
                          'episodes': modes.count(mode)} for mode in set(modes)}
        assert data['by_fault_mode'][name] == by_mode
        for row in rows:
            audit = row['native_environment_audit']
            assert audit['property_sampler_count'] == 3
            assert set(audit['camera_sha256']) == {'image', 'image2'}
            fixtures.add(audit['model_body_pos_sha256'])
        counts[name] = sum(outcomes)
        assert math.isclose(data['summary'][name], counts[name] / 20, rel_tol=0, abs_tol=1e-9)
    local = json.loads((root / 'evidence' / 'controlled_local_full60.json').read_text())
    expected_fixtures = {row['native_environment_audit']['model_body_pos_sha256']
                         for rows in local['episode_details'].values() for row in rows}
    assert len(fixtures) == 1 and fixtures == expected_fixtures
    score = 2 * counts['clean'] + 1.5 * (counts['image'] + counts['image2'])
    assert math.isclose(data['score'], score, rel_tol=0, abs_tol=1e-9)
    selection = meta['adapter_selection']
    for key, value in {'type': 'camera_health_adapter_selection', 'clean_inference_steps': 10,
                       'fault_inference_steps': 1, 'clean_action_steps': 10, 'fault_action_steps': 10,
                       'fault_input_mode': 'zero', 'startup': 'clean'}.items():
        assert selection[key] == value, key
    load = selection['load_audit']
    for name in ('clean', 'fault'):
        path = root / 'payload' / name
        digest = runtime['files'][f'payload/{name}/adapter_model.safetensors']['sha256']
        assert load[name + '_path'] == str(path) and load[name + '_sha256'] == digest
        assert (meta['adapter_sha256'] if name == 'clean' else selection['fault_adapter_sha256']) == digest
    assert meta['policy_path'] == load['clean_path']
    for name, count in (('clean_before_load', 74), ('clean_after_load', 74), ('fault_after_load', 234)):
        assert load[name]['max_error'] == 0 and load[name]['tensors_verified'] == count
    for filename, digest in load['processor_state_sha256'].items():
        assert all(sha(root / 'payload' / name / filename) == digest for name in ('clean', 'fault'))
    assert meta['render_context_bridge']['physics_modified'] is False
    assert meta['vision_compatibility']['weights_modified'] is False
    return {'status': 'complete_protocol_weights_sources_and_fixtures_verified', 'counts': counts,
            'score': score, 'by_fault_mode': data['by_fault_mode'], 'fixture_model_hashes': sorted(fixtures),
            'raw_report_sha256': sha(root / 'results' / 'baseline_fresh_full60.json'),
            'normal20_target_met': counts['clean'] == 20, 'competition_score': None,
            'scope': 'user_provided_test_account_internal_diagnostic',
            'comparison_limit': 'Same source, weights, task and fixture positions; runtime, rendering and accelerator arithmetic can differ.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transfer-dir', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    transfer, root = args.transfer_dir.resolve(), args.workspace.resolve()
    home = Path('/public/home/xdzs2026_b0154')
    assert transfer.is_relative_to(home) and root.is_relative_to(home) and root != home
    lock = (transfer / 'test_account_run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = transfer / 'test_account_run.json'
    assert not state_path.exists() and not root.exists(), 'Preserve prior runs; choose a fresh workspace'
    state = {'status': 'starting', 'phase': 'preflight', 'account_role': 'user_provided_test_account',
             'workspace': str(root), 'controller_pid': os.getpid(),
             'controller_source_sha256': sha(Path(__file__)), 'started_at': datetime.now(timezone.utc).isoformat(),
             'stages': [], 'competition_score': None}

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temp = state_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(state_path)

    env = {**os.environ, 'PYTHONPATH': ':'.join(str(root / p) for p in ('sim_vendor', 'vendor', 'scripts')) + ':' + str(root),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
           'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'LIBGL_ALWAYS_SOFTWARE': '1',
           'EGL_PLATFORM': 'surfaceless', 'LIBERO_CONFIG_PATH': str(root / 'libero_config')}

    def run(phase, argv, timeout=600):
        state.update(status='running', phase=phase, argv=argv)
        save()
        logpath = transfer / (phase + '.log')
        with logpath.open('x') as log:
            process = subprocess.Popen(argv, cwd=root if root.exists() else transfer,
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            state['child_pid'] = process.pid
            save()
            begin = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - begin > timeout:
                    process.terminate()
                    try:
                        process.wait(30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TimeoutError(phase)
                if phase == 'full60' and (root / 'results' / 'baseline_fresh_full60.json').exists():
                    try:
                        partial = json.loads((root / 'results' / 'baseline_fresh_full60.json').read_text())
                        state['progress'] = {k: {'successes': sum(v), 'episodes': len(v)}
                                             for k, v in partial['per_episode'].items()}
                    except (OSError, ValueError):
                        pass
                save()
                time.sleep(10)
            code = process.returncode
        state['stages'].append({'phase': phase, 'returncode': code, 'log': str(logpath)})
        save()
        if code != 0:
            raise RuntimeError(f'{phase} exited {code}; inspect {logpath}')
        return logpath

    def probe(phase):
        logfile = run(phase, [PYTHON, '-c', ENV_PROBE], 180)
        line = next(line for line in logfile.read_text().splitlines() if line.startswith('DCU_ENV:'))
        result = json.loads(line.split(':', 1)[1])
        assert result['cuda_available'] and result['hip'] == '6.3.26093'
        assert result['versions']['lerobot'] == '0.4.4'
        assert result['versions']['transformers'] == '4.57.6'
        assert result['device_count'] == 1 and result['device']['name'] == 'BW'
        state[phase] = result
        save()
        return result

    def ensure_idle():
        active = model_processes()
        state['concurrency_check'] = active
        save()
        assert not active, 'Another model process is active; preserve it and refuse concurrent VLM'

    save()
    try:
        ensure_idle()
        before = probe('environment_before')
        assert before['free_total_memory_bytes'][0] > 56 * 1024**3
        run('stage_files', [PYTHON, str(transfer / 'competition_stage_baseline.py'), '--target', str(root),
                            '--account-label', 'user_provided_test_account_xdzs2026_b0154'])
        runtime = json.loads((root / 'runtime_manifest.json').read_text())

        def verify_runtime():
            for relative, record in runtime['files'].items():
                assert sha(root / relative) == record['sha256'], relative

        verify_runtime()
        (root / 'results').mkdir(exist_ok=False)
        run('install_peft', [PYTHON, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target',
                             str(root / 'vendor'), str(root / 'payload/wheels/peft-0.21.2-py3-none-any.whl')])
        wheels = sorted((root / 'sim_wheels').glob('*.whl'))
        assert len(wheels) == 16
        run('install_simulation', [PYTHON, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target',
                                   str(root / 'sim_vendor'), *map(str, wheels)])
        after = probe('environment_after')
        for key in ('torch_runtime', 'torch_file', 'torch_file_sha256', 'hip', 'flow_matching_source_sha256', 'device'):
            assert before[key] == after[key], key
        assert before['versions']['torch'] == after['versions']['torch']
        assert after['versions']['peft'] == '0.21.2'
        assert not (root / 'vendor/torch').exists() and not (root / 'sim_vendor/torch').exists()
        verify_runtime()
        run('simulation_smoke', [PYTHON, '-u', str(transfer / 'test_account_simulation_smoke_20261024.py'),
                                  '--workspace', str(root)])
        smoke = json.loads((root / 'results/simulation_smoke.json').read_text())
        assert smoke['status'] == 'simulation_reset_step_render_passed'
        ensure_idle()
        run('adapter_audit', [PYTHON, '-u', str(root / 'scripts/audit_adapters_training_semantics_20261024.py'),
                              '--workspace', str(root)], 1800)
        audit = json.loads((root / 'adapter_audit_training_semantics_20261024/report.json').read_text())
        assert audit['status'] == 'load_forward_backward_optimizer_passed'
        assert [a['name'] for a in audit['adapters']] == ['clean', 'fault']
        for item, count in zip(audit['adapters'], (74, 234)):
            assert item['status'] == 'passed' and item['adapter_load_max_error'] == 0
            training = item['training_smoke']
            assert training['finite_gradient_tensors'] == training['trainable_tensors'] == count
            assert training['scratch_update_only'] and training['checkpoint_file_unchanged']
        verify_runtime()
        ensure_idle()
        run('full60', [PYTHON, '-u', str(root / 'scripts/eval_libero_image_fresh_20261024.py'),
                       '--policy.path', str(root / 'payload/clean'), '--fault-adapter-path', str(root / 'payload/fault'),
                       '--num-inference-steps', '10', '--n-action-steps', '10',
                       '--fault-num-inference-steps', '1', '--fault-n-action-steps', '10',
                       '--fault-input-mode', 'zero', '--empty-grasp-recovery',
                       '--scenario', 'all', '--scenario-order', *SCENARIOS, '--episodes', '20',
                       '--max-steps', '500', '--seed', '42', '--out', str(root / 'results/baseline_fresh_full60.json'),
                       '--record-dir', str(root / 'results/videos')], 10800)
        verify_runtime()
        validated = validate_report(root, runtime, after)
        with (root / 'results/validated_full60.json').open('x') as stream:
            json.dump(validated, stream, indent=2)
        state.update(status='completed', phase='completed', validation=validated,
                     runtime_files_unchanged=True, supplied_torch_preserved=True)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        save()
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
