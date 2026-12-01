"""Publish our test-account snapshot to the user-authorized agent handoff area."""
from datetime import datetime
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/dcu_test_b0154_20261024'
AGENTS = Path(r'D:\agent对话\DCU')
DESTINATION = AGENTS / '07_交接/20261024_b0154测试账号部署'


def main():
    snapshot = json.loads((OUT / 'latest_snapshot.json').read_text())
    run = snapshot['files']['test_account_run.json']
    validated = json.loads((OUT / 'independently_validated_round.json').read_text())
    ready = json.loads((OUT / 'artifacts/persistent_home/persistence_ready_20261024.json').read_text())
    postcheck = json.loads((OUT / 'artifacts/persistent_home/post_migration_check_20261024.json').read_text())
    assert run['status'] == ready['status'] == postcheck['status'] == 'completed'
    assert postcheck['home_models_and_training_compute_verified'] and postcheck['home_simulation_verified']
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / 'handoff/TEST_ACCOUNT_B0154_20261024.md',
                   ROOT / 'handoff/PERSISTENT_HOME_AND_EVALUATION_20261024.md',
                   ROOT / 'handoff/B0154_DIAGNOSIS_20261024.md',
                   ROOT / 'handoff/remote/migrate_persistent_home_20261024.py',
                   ROOT / 'handoff/remote/finalize_persistent_home_20261024.py',
                   ROOT / 'handoff/remote/verify_persistent_runtime_20261024.py',
                   ROOT / 'handoff/remote/test_account_deploy_and_evaluate_20261024.py',
                   ROOT / 'handoff/remote/test_account_simulation_smoke_20261024.py',
                   OUT / 'independently_validated_round.json',
                   OUT / 'artifacts/persistent_home/persistence_ready_20261024.json',
                   OUT / 'artifacts/persistent_home/post_migration_check_20261024.json',
                   OUT / 'artifacts/persistent_home/activate_dcu.sh',
                   OUT / 'deployment_helpers_manifest.json'):
        shutil.copy2(source, DESTINATION / source.name)
    shutil.copy2(OUT / 'latest_snapshot.json', DESTINATION / 'latest_snapshot.json')
    summary = {k: run.get(k) for k in ('status', 'phase', 'workspace', 'controller_pid', 'child_pid',
                                      'validation', 'error', 'updated_at')}
    summary['progress'] = {name: {'episodes': 20, 'successes': count}
                           for name, count in validated['counts'].items()}
    summary['progress_source'] = 'Independently verified full report; raw controller heartbeat preserved in snapshot'
    summary['internal_score'] = validated['internal_score']
    summary['competition_score'] = None
    summary['persistent_home'] = '/public/home/xdzs2026_b0154'
    summary['persistent_workspace'] = ready['workspace']
    summary['activation'] = ready['entrypoint']
    summary['post_migration_check'] = postcheck['status']
    text = ('# b0154 测试账号当前进展\n\n'
            f'本地采集时间：{snapshot["downloaded_at"]}。这是用户指定的测试账号，未进行比赛提交。\n\n'
            '完整60局已结束并独立核验：正常16/20、主相机故障17/20、腕部5/20，内部加权65.0分。正常100%尚未达到。已传输全部约627MB文件并通过完整SHA校验。本机Docker保持关闭。\n\n'
            '用户明确：只要在账号home下即可，无需重新搭建。现有home环境和工作区已经验证完成，后续所有代码、依赖安装、缓存及结果均放在 `/public/home/xdzs2026_b0154/` 下。不要重复迁移或重启已完成作业；开始新模型任务前仍须确认同机没有其他VLM。\n\n'
            '```json\n' + json.dumps(summary, ensure_ascii=False, indent=2) + '\n```\n\n'
            '先读 `PERSISTENT_HOME_AND_EVALUATION_20261024.md`、`TEST_ACCOUNT_B0154_20261024.md` 和 `B0154_DIAGNOSIS_20261024.md`。完整状态和分阶段日志见 `latest_snapshot.json`，本地原始快照目录：'
            f'`{snapshot["local_snapshot_directory"]}`。控制器progress最后一条心跳略滞后，三组各20局以完整原报告及独立复核为准。\n\n'
            '统一评测：已找到赛题协议和LIBERO/LeRobot通用入口，当前已下载数据及镜像中未找到赛方专用runner。现有项目脚本是内部统一复测，不能称官方成绩。\n\n'
            '后续：优先诊断和改善腕部相机故障下单主视角的抓取、定位与放置，同时补正常视觉放置及关门失败，保留完整60局对照；跨平台固定输入数值差异尚待归因。完整训练集仍未上传，正式长程训练尚未开始。比赛账号迁移仍需后续完成。\n')
    (DESTINATION / '00_接手说明.md').write_text(text, encoding='utf-8')
    (ROOT / 'handoff/TEST_ACCOUNT_B0154_LIVE_20261024.md').write_text(text, encoding='utf-8')
    state_path = AGENTS / 'state.json'
    state = json.loads(state_path.read_text(encoding='utf-8-sig'))
    assert state.get('execution_owner') == 'gpt', 'Do not overwrite another execution owner'
    previous = state.get('active_remote_job')
    if previous and previous.get('workspace') != run['workspace']:
        history = state.setdefault('previous_remote_jobs', [])
        if not any(row.get('workspace') == previous.get('workspace') for row in history):
            previous['archive_note'] = 'Historical snapshot only; current old-account status has not been recollected'
            history.append(previous)
    state.update(updated_at=now, updated_by='gpt', current_remote_account_role='user_provided_test_account',
                 current_user_priority='直接沿用b0154账号home下现有环境；完整60局已结束，继续故障优化和正常100%目标',
                 latest_work_organization=str(DESTINATION / '00_接手说明.md'))
    state['active_remote_job'] = {**summary, 'snapshot_time': snapshot['downloaded_at'],
                                  'local_snapshot': snapshot['local_snapshot_directory'],
                                  'account_role': 'user_provided_test_account',
                                  'environment_lifecycle': 'fresh_native_per_episode',
                                  'is_live_monitor': False,
                                  'state_file': '/public/home/xdzs2026_b0154/dcu_transfer_test_20261024/test_account_run.json'}
    state['notes'] = ('b0154测试账号完整60局已独立核验：16/17/5，内部65.0分。home环境模型计算及仿真验证通过，直接沿用，无需重新搭建或重复迁移。'
                      '旧账号作业仅有历史快照，禁止据此认定仍在运行或重复启动。比赛账号迁移仍未完成；正常100%仍未达到。每台机器一个VLM，Docker关闭。')
    temp = state_path.with_suffix('.json.b0154.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(state_path)
    pointer = AGENTS / '接手先读.md'
    prior = pointer.read_text(encoding='utf-8-sig')
    start, end = '<!-- b0154-test-20261024 -->', '<!-- /b0154-test-20261024 -->'
    prefix = (start + '\n## 当前：b0154测试账号部署与一轮评测\n\n'
              f'先读 [{DESTINATION.name}/00_接手说明.md](07_交接/{DESTINATION.name}/00_接手说明.md)。'
              f'最后快照 {snapshot["downloaded_at"]}，状态 {run["status"]} / {run["phase"]}。'
              'GPT执行主控，勿重复启动；这是测试账号，非比赛提交。\n' + end + '\n\n')
    if start in prior and end in prior:
        prior = prior[:prior.index(start)] + prior[prior.index(end) + len(end):].lstrip('\n')
    pointer.write_text(prefix + prior, encoding='utf-8')
    print(json.dumps({'published': str(DESTINATION), 'status': run['status'], 'phase': run['phase']}, ensure_ascii=True))


if __name__ == '__main__':
    main()
