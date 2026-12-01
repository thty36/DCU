"""Read existing SmolVLA artifacts without importing Torch or starting a job.

Run with the actual persistent account home, for example:
python inspect_smolvla_account.py --home /public/home/<actual-account>
An explicitly supplied --course-root may point at the image's /root/smolvla.
The only optional write is a new --out JSON file; existing files are preserved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


BASELINE_SHA = {
    'clean': 'e18f396659329908e9b82aae3269ce9eec3d1d3fd92e55875ac62d2b9d36d227',
    'fault': 'ffe350536614620343390975a5dd696cd2c3b3b9794db82b9ca6611428deca6e',
}
SCENARIOS = ('clean', 'image', 'image2')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def allowed(path, roots):
    resolved = path.resolve()
    return any(resolved.is_relative_to(root) for root in roots)


def checkpoint_info(path, roots, expected_sha=None):
    result = {'path': str(path), 'exists': path.is_dir()}
    if not allowed(path, roots):
        return {**result, 'inspection_skipped': 'Path resolves outside explicitly selected roots'}
    if not path.is_dir():
        return result
    for name in ('config.json', 'adapter_config.json', 'policy_preprocessor.json', 'policy_postprocessor.json'):
        p = path / name
        if not p.is_file() or not allowed(p, roots):
            result[name] = {'present': False}
            continue
        try:
            data = read_json(p)
            result[name] = {'present': True, 'sha256': sha256(p)}
            if name == 'config.json':
                result['policy'] = {k: data.get(k) for k in (
                    'type', 'chunk_size', 'n_action_steps', 'num_steps',
                    'input_features', 'output_features', 'use_peft')}
            elif name == 'adapter_config.json':
                result['adapter'] = {k: data.get(k) for k in (
                    'r', 'lora_alpha', 'target_modules', 'base_model_name_or_path')}
        except (OSError, ValueError, TypeError) as error:
            result[name] = {'error': str(error)}
    weights = path / 'adapter_model.safetensors'
    if weights.is_file() and allowed(weights, roots):
        result['adapter_bytes'] = weights.stat().st_size
        result['adapter_sha256'] = sha256(weights)
        if expected_sha is not None:
            result['matches_expected_sha256'] = result['adapter_sha256'] == expected_sha
    result['processor_state_files'] = {
        p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)}
        for p in sorted(path.glob('policy_*processor*.safetensors'))
        if p.is_file() and allowed(p, roots)
    }
    return result


def evaluation_info(path):
    """Summarize counts; this does not audit physics, inputs or source hashes."""
    result = {'path': str(path), 'exists': path.is_file()}
    if not path.is_file():
        return result
    data = read_json(path)
    rows = data.get('per_episode', {})
    result.update(
        sha256=sha256(path), complete_flag=data.get('complete') is True,
        progress={k: {'episodes': len(v), 'successes': sum(v)}
                  for k, v in rows.items()
                  if isinstance(v, list) and all(type(x) is bool for x in v)},
        scope='Counts and protocol metadata only; not an independent runtime audit',
    )
    full = data.get('complete') is True and set(rows) == set(SCENARIOS) and all(
        isinstance(rows[s], list) and len(rows[s]) == 20
        and all(type(x) is bool for x in rows[s]) for s in SCENARIOS)
    meta = data.get('metadata', {})
    expected = {'episodes_per_scenario': 20, 'max_steps': 500, 'policy_seed': 42,
                'suite': 'libero_10', 'task_id': 9,
                'environment_lifecycle': 'fresh_native_per_episode',
                'init_state_ids': list(range(20)), 'full_protocol': True}
    result['protocol_metadata_checks'] = {k: meta.get(k) == v for k, v in expected.items()}
    result['complete_60_boolean_results'] = full
    result['reported_by_fault_mode'] = data.get('by_fault_mode')
    result['policy_path'] = meta.get('policy_path')
    result['adapter_selection'] = meta.get('adapter_selection')
    result['internal_score_from_counts'] = None
    if full and all(result['protocol_metadata_checks'].values()):
        counts = {s: sum(rows[s]) for s in SCENARIOS}
        result['internal_score_from_counts'] = 2 * counts['clean'] + 1.5 * (counts['image'] + counts['image2'])
    return result


def inspect_account(home, course_root=None):
    if not home.is_absolute() or not home.is_dir():
        raise ValueError('--home must be an existing absolute account directory')
    roots = [home.resolve()]
    if course_root is not None:
        if not course_root.is_absolute() or not course_root.is_dir():
            raise ValueError('--course-root must be an existing absolute directory')
        roots.append(course_root.resolve())
    result = {
        'collected_at_utc': datetime.now(timezone.utc).isoformat(),
        'account_home': str(home), 'python_executable': sys.executable,
        'mode': 'read_only_no_network_no_torch_no_model_job',
        'course_roots': [], 'workspaces': [], 'errors': [],
    }
    for root in [home / 'smolvla_start', home / 'smolvla_work', home / 'smolvla', course_root]:
        if root is None or not root.is_dir() or not allowed(root, roots):
            continue
        entry = {'path': str(root), 'pointers': {}, 'episode_lists': {}}
        for name in ('episodes_smoke.json', 'episodes_all.json', 'episodes_available.json'):
            p = root / name
            if p.is_file() and allowed(p, roots):
                episodes = read_json(p)
                entry['episode_lists'][name] = {'count': len(episodes), 'episodes': episodes}
        for name in ('last_checkpoint.txt', 'last_experiment_checkpoint.txt', 'last_inference_result.txt'):
            p = root / name
            if not p.is_file() or not allowed(p, roots):
                continue
            value = p.read_text(encoding='utf-8-sig').strip()
            target = Path(value)
            if not target.is_absolute():
                target = root / target
            record = {'value': value, 'target_exists': target.exists()}
            if 'checkpoint' in name:
                record['checkpoint'] = checkpoint_info(target, roots)
            elif allowed(target, roots):
                summary = target / 'eval_info.json'
                used = target / 'inference_checkpoint.txt'
                if summary.is_file() and allowed(summary, roots):
                    info = read_json(summary)
                    record['evaluation'] = {
                        'path': str(summary), 'overall': info.get('overall'),
                        'per_task': info.get('per_task'),
                    }
                if used.is_file() and allowed(used, roots):
                    record['inference_checkpoint'] = used.read_text(encoding='utf-8-sig').strip()
            entry['pointers'][name] = record
        a = entry['pointers'].get('last_checkpoint.txt', {}).get('value')
        b = entry['pointers'].get('last_experiment_checkpoint.txt', {}).get('value')
        entry['checkpoint_pointer_mismatch'] = a is not None and b is not None and a != b
        script = root / 'train_experiment.sh'
        if script.is_file() and allowed(script, roots):
            text = script.read_text(encoding='utf-8-sig')
            entry['course_training_script'] = {
                'sha256': sha256(script),
                'starts_from_official_base': '--policy.path=lerobot/smolvla_base' in text,
                'defaults_to_smoke_episodes': '${EPISODES_FILE:-episodes_smoke.json}' in text,
            }
        result['course_roots'].append(entry)
        recipes = [p for p in (root / 'runs').glob('experiment_*/training_recipe.json')
                   if p.is_file() and allowed(p, roots)]
        entry['recent_training_recipes'] = []
        for p in sorted(recipes, key=lambda x: x.stat().st_mtime, reverse=True)[:5]:
            recipe = read_json(p)
            entry['recent_training_recipes'].append({
                'path': str(p),
                **{k: recipe.get(k) for k in ('base_model', 'task_index', 'episodes',
                   'steps', 'lr', 'lora_r', 'batch_size', 'checkpoint', 'training_visual_augmentation')},
            })
    for name in ('dcu_workspace', 'dcu_baseline_test_20261024'):
        workspace = home / name
        if not workspace.is_dir() or not allowed(workspace, roots):
            continue
        entry = {'path': str(workspace), 'checkpoints': {}, 'reports': []}
        for label, expected_sha in BASELINE_SHA.items():
            entry['checkpoints'][label] = checkpoint_info(workspace / 'payload' / label, roots, expected_sha)
        manifest = workspace / 'data/libero/task2_training_manifest.json'
        if manifest.is_file() and allowed(manifest, roots):
            data = read_json(manifest)
            entry['training_manifest'] = {k: data.get(k) for k in ('episodes', 'frames', 'task_index', 'revision')}
            entry['training_manifest']['note'] = 'Manifest declaration; source data files not rehashed here'
        state = workspace / 'fault_continuation_20261024_state.json'
        if state.is_file() and allowed(state, roots):
            data = read_json(state)
            entry['continuation_state'] = {k: data.get(k) for k in (
                'status', 'phase', 'updated_at', 'pid', 'evaluation_pid', 'training', 'results', 'candidate')}
            for item in data.get('checkpoints', []):
                path = Path(item['path'])
                entry['checkpoints']['continuation_' + str(item['step'])] = checkpoint_info(path, roots, item.get('sha256'))
        for relative in ('results/baseline_fresh_full60.json',
                         'runs/fault_continuation_20261024/results/final_full60.json'):
            p = workspace / relative
            if allowed(p, roots):
                try:
                    entry['reports'].append(evaluation_info(p))
                except (OSError, ValueError, TypeError) as error:
                    result['errors'].append({'path': str(p), 'error': str(error)})
        result['workspaces'].append(entry)
    result['possible_model_processes'] = []
    proc = Path('/proc')
    if proc.is_dir():
        for directory in proc.iterdir():
            if not directory.name.isdigit():
                continue
            try:
                args = (directory / 'cmdline').read_bytes().split(b'\0')
                names = [Path(x.decode(errors='replace')).name for x in args]
                matches = [n for n in names if len(n) < 160 and not any(c.isspace() for c in n)
                           and any(marker in n for marker in (
                    'eval_libero', 'lerobot-train', 'lerobot-eval', 'lerobot_train',
                    'lerobot_eval', 'train_dcu', 'train_fault', 'audit_adapters'))]
                if matches:
                    result['possible_model_processes'].append({'pid': int(directory.name), 'entrypoints': matches})
            except OSError:
                continue
    result['process_check_limit'] = 'Entrypoint-name heuristic only; this does not certify an idle DCU'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', required=True, type=Path)
    parser.add_argument('--course-root', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = inspect_account(args.home, args.course_root)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        with args.out.open('x', encoding='utf-8') as stream:
            stream.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
