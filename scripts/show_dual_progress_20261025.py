"""Notebook display for the current experiment; reads saved files only."""
import json
from pathlib import Path
from IPython.display import Markdown, Video, display

ROOT = Path('/public/home/xdzs2026_b0154/smolvla_start/document_runs/dual_strategy_20261025_01')


def show_status():
    summary_path = ROOT / 'experiment_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        display(Markdown('## 双分支训练与评测结果'))
        print('训练完成：旧故障头新增300步，新模型从2000步续训至5000步。')
        print('旧分支初检：稳定模型', summary['old']['baseline']['counts'], '；本轮候选', summary['old']['candidate']['counts'])
        new = summary['new']
        print('新模型保留状态对照：2000步', new['holdout_baseline_successes'], '/', new['holdout_episodes_each'],
              '；5000步', new['holdout_candidate_successes'], '/', new['holdout_episodes_each'])
        print('历史300步候选补测：', summary['prior300_completed']['counts'])
        print('以上为不同范围的内部评测，原稳定策略保留。')
        print('本轮新模型路径：', new['checkpoint'])
        return
    path = ROOT / 'state.json'
    if not path.exists():
        path = ROOT / 'ablation_state.json'
    state = json.loads(path.read_text())
    display(Markdown('## 双分支实验进度'))
    print('状态:', state['status'], '| 阶段:', state['phase'])
    print('最近更新时间:', state.get('updated_at', state.get('started_at')))
    print('已观察到两个训练进程同时更新:', state.get('concurrent_training_observed', False))
    audits = sorted(ROOT.glob('audits/native_*/resume_audit.json'), key=lambda p: p.stat().st_mtime)
    if audits:
        audit = json.loads(audits[-1].read_text())
        print('新模型当前累计更新步数:', audit['initial_step'] + audit['updates_completed'])
    old = state.get('old_training') or {}
    print('老模型故障头新增更新数:', old.get('completed_steps', 0), '/300')
    for key in ('old_candidate', 'final_new', 'error'):
        if key in state:
            label = '历史已处理错误' if key == 'error' and state['status'] != 'failed' else key
            print(label + ':', state[key])
    if 'new_holdout' in state:
        print('新模型保留初始状态对照:', [(x['baseline']['initial_state_id'], x['baseline']['success'], x['candidate']['success']) for x in state['new_holdout']])
    for row in state.get('stages', [])[-3:]:
        print('\n', row['phase'], 'PID=', row['pid'], '返回码=', row.get('returncode', '运行中'))
        print(row.get('log_tail', ''))


def show_videos(limit=10):
    records = []
    for report in sorted(ROOT.glob('ablation/*/eval_info.json')) + sorted(ROOT.glob('evaluations/*/eval_info.json')):
        info = json.loads(report.read_text())
        audit = json.loads((report.parent / 'load_and_environment_audit.json').read_text())
        records.append({'label': report.parent.name, 'success': bool(info['per_task'][0]['metrics']['successes'][0]),
                        'source': audit['source'], 'initial_state_id': audit['initial_state_id'],
                        'n_action_steps': audit['n_action_steps'], 'video': info['overall']['video_paths'][0],
                        'report': str(report)})
    for report in sorted(ROOT.glob('evaluations/*/result.json')):
        info = json.loads(report.read_text())
        for scenario, details in info.get('episode_details', {}).items():
            for index, detail in enumerate(details):
                video = report.parent / f'videos/{scenario}_{index:02d}.mp4'
                if video.exists():
                    records.append({'label': report.parent.name + '/' + scenario + '_init' + str(detail['init_state_id']),
                                    'success': detail['success'], 'initial_state_id': detail['init_state_id'],
                                    'source': info['metadata']['adapter_selection']['load_audit'],
                                    'report': str(report), 'video': str(video)})
    def priority(row):
        for index, prefix in enumerate(('old_candidate_pilot', 'new5000', 'old_candidate_holdout', 'old_stable', 'new2000', 'new4000', 'new3000')):
            if row['label'].startswith(prefix):
                return index, row['label']
        return 9, row['label']
    records.sort(key=priority)
    display(Markdown('## 已完成的真实推理录像'))
    print('录像来自不同阶段的内部对照；单局结果不代表完整成功率。')
    for row in records[:limit]:
        display(Markdown('### ' + row['label'] + ' — ' + ('成功' if row['success'] else '失败')))
        for key, value in row.items():
            if key != 'label':
                print(key + ':', value)
        display(Video(row['video'], embed=True, width=640))
    print('可用展示记录:', len(records), '；show_videos(limit=50)可查看更多。')
