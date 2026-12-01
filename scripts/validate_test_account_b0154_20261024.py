"""Independently check the downloaded complete test-account report and evidence."""
import hashlib
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/dcu_test_b0154_20261024'
REMOTE = '/public/home/xdzs2026_b0154/dcu_baseline_test_20261024'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snapshot = json.loads((OUT / 'latest_snapshot.json').read_text())
    state = snapshot['files']['test_account_run.json']
    assert state['status'] == state['phase'] == 'completed'
    assert state['runtime_files_unchanged'] is True and state['supplied_torch_preserved'] is True
    assert state['workspace'] == REMOTE and state['account_role'] == 'user_provided_test_account'
    assert all(stage['returncode'] == 0 for stage in state['stages'])
    assert [stage['phase'] for stage in state['stages']] == [
        'environment_before', 'stage_files', 'install_peft', 'install_simulation',
        'environment_after', 'simulation_smoke', 'adapter_audit', 'full60']
    helpers = json.loads((OUT / 'deployment_helpers_manifest.json').read_text())
    assert state['controller_source_sha256'] == helpers['test_account_deploy_and_evaluate_20261024.py']['sha256']
    for name, item in helpers.items():
        assert digest(ROOT / 'handoff/remote' / name) == item['sha256']
    transfer = ROOT / 'handoff/COMPETITION_TRANSFER_20261024'
    transfer_manifest = json.loads((transfer / 'transfer_manifest.json').read_text())
    for name in ('baseline_runtime.zip', 'simulation_assets.zip', 'simulation_wheels.zip'):
        record = json.loads((OUT / ('kernel_upload_' + name + '.json')).read_text())
        assert record['complete'] is True and record['confirmed_bytes'] == record['total_bytes']
        assert record['sha256'] == transfer_manifest['files'][name]['sha256']
    with zipfile.ZipFile(transfer / 'baseline_runtime.zip') as archive:
        runtime = json.loads(archive.read('runtime_manifest.json'))['files']
    before, after = state['environment_before'], state['environment_after']
    for key in ('torch_runtime', 'torch_file', 'torch_file_sha256', 'hip', 'device', 'flow_matching_source_sha256'):
        assert before[key] == after[key], key
    assert after['hip'] == '6.3.26093' and after['device']['name'] == 'BW'
    assert after['versions']['torch'] == before['versions']['torch'] == '2.9.0+das.opt1.dtk2604'
    assert after['versions']['lerobot'] == '0.4.4' and after['versions']['transformers'] == '4.57.6'
    assert after['versions']['peft'] == '0.21.2'
    audit = snapshot['files']['adapter_audit_training_semantics_20261024/report.json']
    assert audit['status'] == 'load_forward_backward_optimizer_passed'
    assert audit['source_sha256'] == runtime['scripts/audit_adapters_training_semantics_20261024.py']['sha256']
    assert audit['checkpoint_files_modified'] is False
    for entry, count in zip(audit['adapters'], (74, 234)):
        assert entry['adapter_tensor_count'] == count and entry['adapter_load_max_error'] == 0
        training = entry['training_smoke']
        assert training['trainable_tensors'] == training['finite_gradient_tensors'] == count
        assert training['scratch_update_only'] and training['checkpoint_file_unchanged']
    raw = OUT / 'artifacts/results/baseline_fresh_full60.json'
    data = json.loads(raw.read_text())
    assert digest(raw) == state['validation']['raw_report_sha256']
    assert data['complete'] is True
    meta = data['metadata']
    for key, value in {'policy_path': REMOTE + '/payload/clean', 'episodes_per_scenario': 20,
                       'max_steps': 500, 'policy_seed': 42, 'task_id': 9, 'suite': 'libero_10',
                       'control_mode': 'relative', 'init_state_ids': list(range(20)),
                       'scenario_order': ['clean', 'image', 'image2'], 'full_protocol': True,
                       'environment_lifecycle': 'fresh_native_per_episode', 'n_action_steps': 10,
                       'num_inference_steps': 10, 'chunk_size': 10, 'gpu': 'BW', 'hip': '6.3.26093',
                       'evaluation_script_sha256': runtime['scripts/eval_libero_image_fresh_20261024.py']['sha256'],
                       'flow_matching_source_sha256': after['flow_matching_source_sha256']}.items():
        assert meta[key] == value, key
    selection = meta['adapter_selection']
    for key, value in {'type': 'camera_health_adapter_selection', 'clean_inference_steps': 10,
                       'fault_inference_steps': 1, 'clean_action_steps': 10, 'fault_action_steps': 10,
                       'fault_input_mode': 'zero', 'startup': 'clean'}.items():
        assert selection[key] == value, key
    load = selection['load_audit']
    for name, count in (('clean', 74), ('fault', 234)):
        expected = runtime[f'payload/{name}/adapter_model.safetensors']['sha256']
        assert load[name + '_path'] == REMOTE + '/payload/' + name
        assert load[name + '_sha256'] == expected
        assert load[name + '_after_load']['tensors_verified'] == count
        assert load[name + '_after_load']['max_error'] == 0
    assert load['clean_before_load']['max_error'] == 0 and load['clean_before_load']['tensors_verified'] == 74
    assert meta['adapter_sha256'] == load['clean_sha256']
    assert selection['fault_adapter_sha256'] == load['fault_sha256']
    for filename, expected in load['processor_state_sha256'].items():
        assert all(runtime[f'payload/{name}/{filename}']['sha256'] == expected for name in ('clean', 'fault'))
    assert meta['vision_compatibility']['weights_modified'] is False
    assert meta['render_context_bridge']['physics_modified'] is False
    assert set(data['per_episode']) == set(data['episode_details']) == {'clean', 'image', 'image2'}
    counts, failed = {}, {}
    for name in ('clean', 'image', 'image2'):
        rows, values = data['episode_details'][name], data['per_episode'][name]
        assert len(rows) == len(values) == 20 and all(type(v) is bool for v in values)
        assert [r['success'] for r in rows] == values
        assert [r['init_state_id'] for r in rows] == list(range(20))
        modes = ['normal'] * 20 if name == 'clean' else ['zero'] * 10 + ['freeze'] * 10
        assert [r['fault_mode'] for r in rows] == modes
        assert all(type(r['steps']) is int and 1 <= r['steps'] <= 500 for r in rows)
        assert all(r['native_environment_audit']['property_sampler_count'] == 3 for r in rows)
        assert all(r['native_environment_audit']['model_body_pos_sha256'] ==
                   '68a3c8b51bc529dd40b4f0c6db717af3fe9d2aa5162c22e29bde78d0d3423d5f' for r in rows)
        by_mode = {mode: {'successes': sum(r['success'] for r in rows if r['fault_mode'] == mode),
                          'episodes': modes.count(mode)} for mode in set(modes)}
        assert data['by_fault_mode'][name] == by_mode
        counts[name] = sum(values)
        failed[name] = [r['init_state_id'] for r in rows if not r['success']]
        assert math.isclose(data['summary'][name], counts[name] / 20, rel_tol=0, abs_tol=1e-9)
    score = 2 * counts['clean'] + 1.5 * (counts['image'] + counts['image2'])
    assert math.isclose(data['score'], score, rel_tol=0, abs_tol=1e-9)
    assert state['validation']['counts'] == counts
    assert math.isclose(state['validation']['score'], score, rel_tol=0, abs_tol=1e-9)
    local = json.loads((ROOT / 'outputs/reset_controlled_eval_20261024/zero_ns1_full60.json').read_text())
    result = {'status': 'independently_verified_complete_test_account_round', 'counts': counts,
              'internal_score': score, 'failed_init_ids': failed, 'by_fault_mode': data['by_fault_mode'],
              'normal20_target_met': counts['clean'] == 20, 'account_role': 'user_provided_test_account',
              'competition_score': None, 'raw_report_sha256': digest(raw), 'raw_report': str(raw),
              'local_controlled_baseline_counts': {k: sum(v) for k, v in local['per_episode'].items()},
              'comparison_limit': 'Runtime, rendering and accelerator arithmetic differ; this is not a leaderboard result.',
              'snapshot': snapshot['local_snapshot_directory']}
    destination = OUT / 'independently_validated_round.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
