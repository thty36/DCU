"""Create isolated variants from the exact audited server sources."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/dual_training_20261025'


def main():
    runtime = json.loads((OUTPUT / 'runtime.json').read_text(encoding='utf-8'))
    old = runtime['remote_sources']['train_dcu_fault_continuation_20261024.py']
    evaluation = runtime['remote_sources']['eval_libero_image_fresh_20261024.py']
    assert hashlib.sha256(evaluation.encode()).hexdigest() == '744adf9313151cdd7be8ae24dce0002adf3dce64eec4ad5b58fd962805274624'
    changes = {
        "RUN = WORKSPACE / 'runs/fault_continuation_20261024'": "RUN = HOME_ROOT / 'smolvla_start/document_runs/dual_strategy_20261025_01/old_training'",
        "STATE = WORKSPACE / 'fault_continuation_20261024_state.json'": "STATE = RUN / 'state.json'",
        "lock = (WORKSPACE / '.dcu_model_task.lock').open('a')": "lock = os.fdopen(os.dup(int(os.environ['DCU_MODEL_LOCK_FD'])), 'a')",
        "'final_learning_rate': 2e-6": "'final_learning_rate': 1e-6",
    }
    for before, after in changes.items():
        assert old.count(before) == 1, before
        old = old.replace(before, after)
    assert old.count('1e-5') == 4
    old = old.replace('1e-5', '5e-6')
    before = 'else 2e-6 + .5 * (5e-6 - 2e-6)'
    assert old.count(before) == 1
    old = old.replace(before, 'else 1e-6 + .5 * (5e-6 - 1e-6)')
    # The unrelated 2e-6 preprocessing tolerance is deliberately preserved.
    assert "assert error <= (2e-6 if key" in old
    begin = old.index("        state['phase'] = 'evaluating_full60'")
    end = old.index('    except BaseException as exc:', begin)
    old = old[:begin] + "        state.update(status='completed', phase='completed', candidate=str(final), automatically_promoted=False)\n        save()\n" + old[end:]
    changes = {
        '    p.add_argument("--episodes", type=int, default=20)': '    p.add_argument("--initial-state-ids", nargs="+", type=int, default=None)\n    p.add_argument("--episodes", type=int, default=20)',
        '    return args\n': '    if args.initial_state_ids is not None and (len(args.initial_state_ids) != args.episodes or len(set(args.initial_state_ids)) != args.episodes or any(i < 0 or i >= 20 for i in args.initial_state_ids)):\n        p.error("Explicit initial states must be unique, within0..19, and match episode count")\n    return args\n',
        'list(range(len(outcomes)))': 'expected["init_state_ids"][:len(outcomes)]',
        '"init_state_ids": list(range(args.episodes)),': '"init_state_ids": args.initial_state_ids or list(range(args.episodes)),',
        '                env.init_state_id = ep  # competition: first N official init states': '                actual_id = args.initial_state_ids[ep] if args.initial_state_ids is not None else ep\n                env.init_state_id = actual_id  # explicit internal pilot subset',
        'mode = None if camera_key is None else ("zero" if ep < args.episodes // 2 else "freeze")': 'mode = None if camera_key is None else ("zero" if (actual_id < 10 if args.initial_state_ids is not None else ep < args.episodes // 2) else "freeze")',
        'episode_details[name].append({"init_state_id": ep,': 'episode_details[name].append({"init_state_id": actual_id,',
        '"fault_schedule": "first half zero; second half first-frame freeze",': '"fault_schedule": "explicit IDs0..9 zero/10..19 freeze" if args.initial_state_ids is not None else "first half zero; second half first-frame freeze",',
        'and args.control_mode == "relative"),': 'and args.control_mode == "relative" and args.initial_state_ids is None),',
    }
    for before, after in changes.items():
        assert evaluation.count(before) == 1, before
        evaluation = evaluation.replace(before, after)
    for name, source in [('dual_old_train_20261025.py', old), ('dual_legacy_eval_20261025.py', evaluation)]:
        ast.parse(source, feature_version=(3, 11))
        (ROOT / 'scripts' / name).write_text(source, encoding='utf-8')
    for name in ('dual_native_eval_20261025.py', 'dual_native_resume_20261025.py'):
        ast.parse((ROOT / 'scripts' / name).read_text(encoding='utf-8'), feature_version=(3, 11))
    (OUTPUT / 'derived_sources.json').write_text(json.dumps({
        'old_training_base_sha256': hashlib.sha256(runtime['remote_sources']['train_dcu_fault_continuation_20261024.py'].encode()).hexdigest(),
        'legacy_evaluation_base_sha256': hashlib.sha256(runtime['remote_sources']['eval_libero_image_fresh_20261024.py'].encode()).hexdigest(),
        'old_training_changes': ['independent output', 'inherit controller lock', 'learning rates5e-6/1e-6', 'return after training'],
        'legacy_evaluation_changes': ['explicit official init IDs and corresponding fault mode', 'subset metadata and resume consistency'],
    }, indent=2), encoding='utf-8')
    print('Isolated variants passed syntax checks; original runtime and fixture tolerance preserved')


if __name__ == '__main__':
    main()
