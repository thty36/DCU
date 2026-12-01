"""Report saved results with paired-environment and historical-prefix checks."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01')
WORKSPACE = Path('/public/home/xdzs2026_b0154/dcu_workspace')


def read(path):
    return json.loads(path.read_text())


def paired_old(first, second):
    a, b = read(Path(first['report'])), read(Path(second['report']))
    checks = []
    for scenario in ('clean', 'image', 'image2'):
        assert len(a['episode_details'][scenario]) == len(b['episode_details'][scenario])
        for x, y in zip(a['episode_details'][scenario], b['episode_details'][scenario], strict=True):
            assert x['init_state_id'] == y['init_state_id'] and x['fault_mode'] == y['fault_mode']
            checks.append(x['native_environment_audit'] == y['native_environment_audit'])
    return {'all_initial_environments_matched': all(checks), 'episodes_compared': len(checks)}


def main():
    state = read(ROOT / 'state.json')
    assert state['status'] == 'completed' and state['protected_files_unchanged']
    original_prior = read(WORKSPACE / 'runs/fault_continuation_20261024/results/final_full60.json')
    completed_prior = read(Path(state['prior300_completed']['report']))
    assert not original_prior['complete'] and completed_prior['complete']
    for scenario, values in original_prior['per_episode'].items():
        assert completed_prior['per_episode'][scenario][:len(values)] == values
        assert completed_prior['episode_details'][scenario][:len(values)] == original_prior['episode_details'][scenario]
    old = {'baseline': state['old_pilot_baseline'], 'candidate': state['old_pilot_candidate'],
           'pilot_pairing': paired_old(state['old_pilot_baseline'], state['old_pilot_candidate']),
           'holdout_gate_passed': state['old_holdout_gate_passed'], 'automatically_promoted': False}
    old['selected_checkpoint'] = state['old_candidate']
    old['runtime_correction'] = state.get('old_training_runtime_correction')
    old['initial_course_trial_checkpoint'] = state.get('initial_course_old_candidate')
    if state['old_holdout_gate_passed']:
        old.update(holdout_baseline=state['old_holdout_baseline'], holdout_candidate=state['old_holdout_candidate'],
                   holdout_pairing=paired_old(state['old_holdout_baseline'], state['old_holdout_candidate']))
    holdout = state['new_holdout']
    assert all(x['baseline']['environment'] == x['candidate']['environment'] for x in holdout)
    new = {'source_step': 2000, 'target_step': 5000, 'rank': 8, 'batch_size': 4,
           'actual_learning_rate': 1e-5, 'nominal_cumulative_sample_slots': 14000,
           'intermediate_single_episode_results': state['new_intermediate_evaluations'],
           'holdout_initial_states': [x['baseline']['initial_state_id'] for x in holdout],
           'holdout_baseline_successes': sum(x['baseline']['success'] for x in holdout),
           'holdout_candidate_successes': sum(x['candidate']['success'] for x in holdout),
           'holdout_episodes_each': len(holdout), 'all_initial_environments_matched': True,
           'checkpoint': state['final_new'], 'automatically_promoted': False}
    validations = read(ROOT / 'artifact_validation.json')
    assert validations['status'] == 'passed' and validations['all_videos_full_decode_passed']
    summary = {'status': 'completed', 'concurrent_training_observed': state['concurrent_training_observed'],
               'old_additional_steps': 300, 'old_batch_size': 8, 'old_rank': 64,
               'old_peak_memory_allocated': state['old_training']['latest']['max_memory_allocated'],
               'old': old, 'new': new, 'prior300_completed': state['prior300_completed'],
               'historical48_episode_prefix_unchanged': True,
               'protected_files_unchanged': True, 'validated_videos': len(validations['videos']),
               'official_submission': False, 'interpretation': 'Small internal paired comparisons; no full success-rate claim or automatic promotion.'}
    (ROOT / 'experiment_summary.json').write_text(json.dumps(summary, indent=2))
    rows = ['# 双分支训练结果', '', '本轮已完成；每条录像和分项都保留原始报告。', '',
            '| 分支 | 训练量 | 评测范围 |', '| --- | --- | --- |',
            '| 老模型故障头 | 新增300步，rank64，batch8 | 初始状态0、10，正常/主故障/腕故障分别配对检查 |',
            '| 新模型 | 2000→5000步，rank8，batch4 | 各阶段正常单局；另在初始状态2、3配对复核 |', '',
            '新模型保留状态结果：原2000步{}/{}，本轮5000步{}/{}。'.format(
                new['holdout_baseline_successes'], len(holdout), new['holdout_candidate_successes'], len(holdout)),
            '', '老分支初检：稳定模型{}；本轮候选{}。'.format(old['baseline']['counts'], old['candidate']['counts']),
            '', '老分支初检仿真初态逐项一致：{}。'.format(old['pilot_pairing']['all_initial_environments_matched']),
            '', '较早300步候选的48/60报告已复制并补完，原48局逐条保留；该历史候选与本轮新300步权重不同。',
            '', '原稳定模型和课程指针保留。样本规模较小，结果用于内部筛选。', '',
            '新权重：`' + state['final_new'] + '`', '', '老分支新权重：`' + state['old_candidate'] + '`', '',
            '运行 `results_view.ipynb` 中对应单元格可查看进度和已保存的录像。']
    (ROOT / 'README_results.md').write_text('\n'.join(rows) + '\n')
    print(json.dumps({'status': summary['status'], 'old_pilot': old['candidate']['counts'],
                      'old_pairing': old['pilot_pairing'], 'new_holdout': [new['holdout_baseline_successes'],
                          new['holdout_candidate_successes'], len(holdout)], 'videos': summary['validated_videos']}), flush=True)


if __name__ == '__main__':
    main()
