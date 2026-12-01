"""CPU-only replay of completed failed episodes; goal predicates are post-hoc."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--scenario', choices=('clean', 'image', 'image2'), required=True)
    parser.add_argument('--init-ids', type=int, nargs='+', required=True)
    parser.add_argument('--output-name', required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    assert args.output_name.replace('_', '').isalnum()
    assert os.environ.get('HIP_VISIBLE_DEVICES') == '' and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    output = root / 'results' / args.output_name
    output.mkdir(exist_ok=False)
    import numpy as np
    import torch
    from software_render_context import install_software_egl_context
    bridge = install_software_egl_context()
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep

    assert not torch.cuda.is_available(), 'CPU diagnostic must not use the DCU'
    original = json.loads((root / 'results/baseline_fresh_full60.json').read_text())
    suite = benchmark.get_benchmark_dict()['libero_10']()
    step_processor = LiberoProcessorStep()
    report = {'status': 'running', 'scope': 'post-hoc recorded-action replay; no policy or training',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'render_bridge': bridge, 'policy_loaded': False, 'gpu_visible': False,
              'original_report_complete_at_start': original['complete'], 'episodes': []}

    def save():
        tmp = output / 'report.json.tmp'
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(output / 'report.json')

    save()
    for init_id in args.init_ids:
        assert 0 <= init_id < 20
        row = next(r for r in original['episode_details'][args.scenario] if r['init_state_id'] == init_id)
        assert row['success'] is False, 'Replay only completed failures in this diagnostic'
        path = root / 'results/videos' / f'{args.scenario}_{init_id:02d}.json'
        trace = json.loads(path.read_text())
        assert len(trace) == row['steps'] and [r['step'] for r in trace] == list(range(len(trace)))
        np.random.seed(42)
        torch.manual_seed(42)
        env = LiberoEnv(task_suite=suite, task_id=9, task_suite_name='libero_10', episode_length=500,
                        obs_type='pixels_agent_pos', init_states=True, control_mode='relative')
        started = time.monotonic()
        try:
            env.init_state_id = init_id
            np.random.seed(42)
            obs, _ = env.reset(seed=42)
            audit = {'property_sampler_count': len(env._env.env.object_property_initializers),
                     'model_body_pos_sha256': hashlib.sha256(env._env.sim.model.body_pos.tobytes()).hexdigest(),
                     'sim_state_sha256': hashlib.sha256(env._env.get_sim_state().tobytes()).hexdigest(),
                     'camera_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in obs['pixels'].items()}}
            initial_match = audit == row['native_environment_audit']
            steps, max_state_error = [], 0.0
            for recorded in trace:
                batch = preprocess_observation(obs)
                batch['task'] = [env.task_description]
                def batchify(node):
                    if isinstance(node, dict):
                        return {key: batchify(value) for key, value in node.items()}
                    if hasattr(node, 'ndim'):
                        return node.unsqueeze(0) if node.ndim <= 2 else node
                    return node
                if batch.get('observation.robot_state') is not None:
                    batch['observation.robot_state'] = batchify(batch['observation.robot_state'])
                batch = step_processor.observation(batch)
                state = batch['observation.state'][0].numpy()
                error = float(np.abs(state.astype(float) - np.asarray(recorded['state'])).max())
                max_state_error = max(max_state_error, error)
                action = np.asarray(recorded['action'], dtype=np.float32)
                assert action.shape == (7,) and np.isfinite(action).all()
                # The failed episode has no successful terminal autoreset. Check
                # goals before stepping too, so any terminal reset is explicit.
                simulator = env._env.env
                before = {' '.join(g): bool(simulator._eval_predicate(g))
                          for g in simulator.parsed_problem['goal_state']}
                obs, _, terminated, truncated, info = env.step(action)
                simulator = env._env.env
                after = {' '.join(g): bool(simulator._eval_predicate(g))
                         for g in simulator.parsed_problem['goal_state']}
                steps.append({'step': recorded['step'], 'state_max_abs_error': error,
                              'goals_before': before, 'goals_after': after,
                              'success': bool(info.get('is_success', False)),
                              'terminated': bool(terminated), 'truncated': bool(truncated)})
                if terminated or truncated:
                    break
            reproduced = initial_match and max_state_error == 0 and len(steps) == len(trace) and not any(r['success'] for r in steps)
            goal_names = list(steps[0]['goals_after'])
            goals = {name: {'first_true': next((r['step'] for r in steps if r['goals_after'][name]), None),
                            'last_true': next((r['step'] for r in reversed(steps) if r['goals_after'][name]), None),
                            'final': steps[-1]['goals_after'][name]} for name in goal_names}
            inside = next((name for name in goal_names if name.startswith('in ')), None)
            closed = next((name for name in goal_names if name.startswith('close ')), None)
            classification = 'unverified_replay'
            if reproduced and inside and closed:
                if goals[inside]['first_true'] is None:
                    classification = 'never_inside'
                elif not goals[inside]['final']:
                    classification = 'inside_then_lost'
                elif not goals[closed]['final']:
                    classification = 'inside_but_open'
                else:
                    classification = 'inconsistent_goal_and_success'
            entry = {'scenario': args.scenario, 'init_state_id': init_id,
                     'trace_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'initial_arrays_hashes_match': initial_match, 'initial_audit': audit,
                     'max_recorded_state_error': max_state_error, 'replayed_steps': len(steps),
                     'failure_reproduced_with_bit_exact_recorded_states': reproduced,
                     'goals': goals, 'classification': classification, 'seconds': time.monotonic() - started}
            with (output / f'{args.scenario}_{init_id:02d}_steps.json').open('x') as stream:
                json.dump(steps, stream, indent=2)
            report['episodes'].append(entry)
            save()
            print('REPLAY_DIAGNOSIS:' + json.dumps(entry), flush=True)
        finally:
            env.close()
    report['status'] = 'completed'
    save()


if __name__ == '__main__':
    main()
